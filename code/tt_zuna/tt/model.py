"""ZUNA1.1 in TTNN on one p150a: the encoder, the decoder (one velocity) and the 50-step Euler sampler.

Layout and the choices that keep it equal to the reference (code/tt_zuna/reference.py):

  sequence    activations are [1, 1, S, 1024]. The encoder's register tokens come first (rows 0..L-1, all the same
              learned vector) and the signal tokens after them (rows L..2L-1), instead of upstream's interleaving.
              Nothing in the model depends on a token's row: attention is full and unmasked and RoPE takes each
              token's {x, y, z, t} from tok_idx, so any order gives the same per-token outputs; the registers' rows
              are then one slice.
  RoPE        q/k rows permuted per head to the half-split form (code/tt_zuna/rope.py); rotate_half as a matmul with a
              +/-1 matrix (exact), the products in fp32 with fp32 cos/sin tables, as upstream computes them.
  precision   residual stream, every RMS/AdaRMS norm and its scale vector, the RoPE products and the Euler state z
              in fp32; matmul and SDPA inputs bf16 with fp32 accumulation (profile in profiles.py), as upstream
              casts them.
  AdaRMSNorm  rms_norm(x) * s_t, s_t = Linear(c_t) for the norm: a function of the step's t only, so the 50 x 65
              vectors are one host table computed once per model (`step_table`), uploaded once.
  cross K/V   rms_norm(encoder_proj(latent)) is computed once per sample; each step scales it by its s_t and
              projects K and V.
"""

from __future__ import annotations

import torch

from .. import rope
from ..reference import Zuna, t_schedule
from .profiles import PROFILES

D = 1024
H = 8
HD = 64
NORMS_PER_DEC_LAYER = ("cross_attention_x_norm", "cross_attention_y_norm", "attention_norm", "ffn_norm")


def step_table_at(model: Zuna, t: float) -> torch.Tensor:
    """[16 * 4 + 1, 1024] fp32: every AdaRMSNorm scale of the decoder at time t (the final norm last)."""
    dec = model.decoder
    with torch.no_grad():
        c = dec.t_embedder(torch.tensor([[[t]]], dtype=torch.float32))
        v = [getattr(layer, n).scale(c).reshape(-1) for layer in dec.layers for n in NORMS_PER_DEC_LAYER]
        v.append(dec.norm.scale(c).reshape(-1))
    return torch.stack(v).float()


def step_table(model: Zuna, steps: int = 50) -> torch.Tensor:
    """[steps, 65, 1024]: step_table_at for each sampler step's t."""
    return torch.stack([step_table_at(model, t) for t in t_schedule(steps)])


class TtZuna:
    def __init__(self, device, model: Zuna, profile: str = "accurate", steps: int = 50):
        import ttnn

        self.ttnn, self.device, self.steps = ttnn, device, steps
        self.p = p = PROFILES[profile]
        self.profile = profile
        f32 = model.float()

        def kcfg(fid):
            return ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=getattr(ttnn.MathFidelity, fid),
                                                          math_approx_mode=False, fp32_dest_acc_en=True,
                                                          packer_l1_acc=True)

        self.mm_k = kcfg(p.matmul_fidelity)
        self.norm_k = kcfg("HiFi4")
        self.sdpa_k = ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                             math_approx_mode=False, fp32_dest_acc_en=True,
                                                             packer_l1_acc=False)
        grid = device.compute_with_storage_grid_size()
        self.sdpa_cfg = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=grid, q_chunk_size=p.q_chunk,
                                               k_chunk_size=p.k_chunk, exp_approx_mode=False)
        wdt = getattr(ttnn, p.weights)
        perm = rope.head_perm()

        def lin(w, dtype=wdt):  # torch Linear weight [out, in] -> device [in, out]
            return ttnn.from_torch(w.detach().float().t().contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT,
                                   device=device)

        def row(v, dtype=ttnn.float32):  # vector -> [1, 1, 1, n]
            return ttnn.from_torch(v.detach().float().reshape(1, 1, 1, -1), dtype=dtype, layout=ttnn.TILE_LAYOUT,
                                   device=device)

        def attn(a, fused_kv: bool):
            q = rope.permute_qk_rows(a.wq.weight, H)
            k = rope.permute_qk_rows(a.wk.weight, H)
            w = {"o": lin(a.wo.weight), "qn": row(a.q_norm.norm.weight[perm]),
                 "kn": row(a.k_norm.norm.weight[perm])}
            if fused_kv:
                w["qkv"] = lin(torch.cat([q, k, a.wv.weight], 0))
            else:
                w["q"] = lin(q)
                w["kv"] = lin(torch.cat([k, a.wv.weight], 0))
            return w

        def ffn(m):
            return {"w1": lin(m.w1.weight), "w3": lin(m.w3.weight), "w2": lin(m.w2.weight)}

        e = f32.encoder
        self.enc = []
        for layer in e.layers:
            self.enc.append({"attn": attn(layer.attention, True), "ffn": ffn(layer.feed_forward),
                             "an": row(layer.attention_norm.norm.weight), "anp": row(layer.attention_norm_post.norm.weight),
                             "fn": row(layer.ffn_norm.norm.weight), "fnp": row(layer.ffn_norm_post.norm.weight)})
        self.enc_tok_w, self.enc_tok_b = lin(e.tok_embeddings.weight, ttnn.bfloat16), row(e.tok_embeddings.bias)
        self.enc_reg = e.registers.detach().float().clone()  # [1, 32], embedded on the device with the tokens
        self.enc_norm = row(e.norm.norm.weight)
        self.enc_out = lin(e.output.weight, ttnn.bfloat16)

        d = f32.decoder
        self.dec = []
        def gain(a) -> float:  # largest q-norm * k-norm weight product: how sharp the attention logits can get
            return float((a.q_norm.norm.weight.detach().abs() * a.k_norm.norm.weight.detach().abs()).max())

        # per layer: True = the precise attention path (fp32 q, k, v, scores, softmax), False = the SDPA op
        self.dec_precise = [(gain(layer.cross_attention) > p.precise_gain,
                             gain(layer.attention) > p.precise_gain) for layer in d.layers]
        for layer in d.layers:
            self.dec.append({"xattn": attn(layer.cross_attention, False), "attn": attn(layer.attention, True),
                             "ffn": ffn(layer.feed_forward), "xnp": row(layer.cross_attention_norm_post.norm.weight),
                             "anp": row(layer.attention_norm_post.norm.weight),
                             "fnp": row(layer.ffn_norm_post.norm.weight)})
        self.dec_tok_w, self.dec_tok_b = lin(d.tok_embeddings.weight, ttnn.bfloat16), row(d.tok_embeddings.bias)
        self.dec_proj_w, self.dec_proj_b = lin(d.encoder_proj.weight, ttnn.bfloat16), row(d.encoder_proj.bias)
        self.dec_out = lin(d.output.weight, ttnn.bfloat16)
        tab = step_table(f32, steps)  # [steps, 65, 1024]
        self.table_host = tab
        self.mods = [[row(tab[s, j]) for j in range(tab.shape[1])] for s in range(steps)]
        self.model = f32
        self.rot = ttnn.from_torch(rope.rotate_half(torch.eye(HD)), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                   device=device)
        self.dt = 1.0 / steps

    # ---- host <-> device ----------------------------------------------------------------------------------------------
    def upload_mods(self, table: torch.Tensor) -> list:
        """[65, 1024] host scale vectors -> 65 device rows [1, 1, 1, 1024] fp32."""
        return [self.up(v.reshape(1, 1, 1, -1)) for v in table]

    def up(self, t: torch.Tensor, dtype=None):
        t = t.float()
        while t.dim() < 4:
            t = t[None]
        return self.ttnn.from_torch(t, dtype=dtype or self.ttnn.float32, layout=self.ttnn.TILE_LAYOUT,
                                    device=self.device)

    def host(self, t) -> torch.Tensor:
        return self.ttnn.to_torch(t).float()

    def rope_tables(self, tok_idx: torch.Tensor):
        cos, sin = rope.cos_sin(tok_idx)
        return self.up(cos), self.up(sin)

    # ---- pieces ---------------------------------------------------------------------------------------------------------
    def lin(self, x, w, bias=None, dtype=None, activation=None):
        ttnn = self.ttnn
        if x.dtype != ttnn.bfloat16:
            x = ttnn.typecast(x, ttnn.bfloat16)
        return ttnn.linear(x, w, bias=bias, compute_kernel_config=self.mm_k, dtype=dtype or ttnn.bfloat16,
                           activation=activation)

    def rms(self, x, weight=None, scale=None):
        """fp32 rms_norm(x) (* weight) (* scale vector): RMSNorm or AdaRMSNorm."""
        ttnn = self.ttnn
        if x.dtype != ttnn.float32:
            x = ttnn.typecast(x, ttnn.float32)
        y = ttnn.rms_norm(x, epsilon=1e-5, compute_kernel_config=self.norm_k)
        if weight is not None:
            y = ttnn.multiply(y, weight)
        if scale is not None:
            y = ttnn.multiply(y, scale)
        return y

    def heads_norm_rope(self, t, nw, cos, sin):
        """[1, H, S, 64] bf16 -> per-head RMS norm (fp32, weight), RoPE in fp32, -> bf16."""
        ttnn = self.ttnn
        t = ttnn.multiply(ttnn.rms_norm(ttnn.typecast(t, ttnn.float32), epsilon=1e-5, compute_kernel_config=self.norm_k),
                          nw)
        t = ttnn.typecast(t, ttnn.bfloat16)  # upstream: q_norm(...).type_as(bf16 q)
        rot = ttnn.matmul(t, self.rot, compute_kernel_config=self.norm_k, dtype=ttnn.float32)
        out = ttnn.add(ttnn.multiply(ttnn.typecast(t, ttnn.float32), cos), ttnn.multiply(rot, sin))
        return ttnn.typecast(out, ttnn.bfloat16)

    def split(self, t, n_heads_kv: int):
        return self.ttnn.experimental.nlp_create_qkv_heads(t, num_heads=H, num_kv_heads=n_heads_kv,
                                                           transpose_k_heads=False)

    def sdpa(self, q, k, v):
        ttnn = self.ttnn
        o = ttnn.transformer.scaled_dot_product_attention(q, k, v, is_causal=False, program_config=self.sdpa_cfg,
                                                          compute_kernel_config=self.sdpa_k)
        return ttnn.transformer.concatenate_heads(o)

    def attention_fp32_scores(self, q, k, v):
        """Attention with the scores and the softmax in fp32 (the SDPA op loses precision here): q k^T / 8 as an fp32
        matmul output, fp32 softmax, then the product with v. With bf16 q, k, v (the `fp32_scores` path) the
        probabilities are cast to bf16 for that product; with fp32 q, k, v (the `precise` path) everything stays fp32
        and the heads are merged by a permute. Needed where the q/k norm gains reach ~66 and the logits reach
        thousands (decoder layers 0-4, 7, 10)."""
        ttnn = self.ttnn
        q = ttnn.multiply(q, HD ** -0.5)  # a power of two: exact in bf16
        s = ttnn.matmul(q, k, transpose_b=True, compute_kernel_config=self.norm_k, dtype=ttnn.float32)
        p = ttnn.softmax(s, dim=-1, numeric_stable=True, compute_kernel_config=self.norm_k)
        if v.dtype == ttnn.float32:
            o = ttnn.matmul(p, v, compute_kernel_config=self.norm_k, dtype=ttnn.float32)
            S = o.shape[-2]
            return ttnn.reshape(ttnn.permute(o, (0, 2, 1, 3)), [1, 1, S, H * HD])
        o = ttnn.matmul(ttnn.typecast(p, ttnn.bfloat16), v, compute_kernel_config=self.norm_k, dtype=ttnn.bfloat16)
        return ttnn.transformer.concatenate_heads(o)

    def heads32(self, t, n: int, first: int = 0):
        """fp32 [1, 1, S, >= (first + n) * 64] -> heads [1, n, S, 64] fp32 from column block `first` on."""
        ttnn = self.ttnn
        S = t.shape[-2]
        if t.shape[-1] != n * HD or first:
            t = ttnn.slice(t, [0, 0, 0, first * HD], [1, 1, S, (first + n) * HD])
        return ttnn.permute(ttnn.reshape(t, [1, S, n, HD]), (0, 2, 1, 3))

    def norm_rope32(self, t, nw, cos, sin):
        """[1, H, S, 64] fp32 -> per-head RMS norm (weight) and RoPE, all fp32 (no bf16 rounding of q, k)."""
        ttnn = self.ttnn
        t = ttnn.multiply(ttnn.rms_norm(t, epsilon=1e-5, compute_kernel_config=self.norm_k), nw)
        rot = ttnn.matmul(t, self.rot, compute_kernel_config=self.norm_k, dtype=ttnn.float32)
        return ttnn.add(ttnn.multiply(t, cos), ttnn.multiply(rot, sin))

    def attention_precise(self, xq, xkv, wq, wkv, qn, kn, wo, cos, sin):
        """Attention with q, k, v kept in fp32 from the projections on (bf16 weights, fp32 outputs). xkv None:
        self-attention with the fused [q; k; v] weight wq."""
        ttnn = self.ttnn
        if xkv is None:
            qkv = self.lin(xq, wq, dtype=ttnn.float32)
            q, k, v = (self.heads32(qkv, H, j * H) for j in range(3))
        else:
            q = self.heads32(self.lin(xq, wq, dtype=ttnn.float32), H)
            kv = self.lin(xkv, wkv, dtype=ttnn.float32)
            k, v = self.heads32(kv, H, 0), self.heads32(kv, H, H)
        q = self.norm_rope32(q, qn, cos, sin)
        k = self.norm_rope32(k, kn, cos, sin)
        return self.lin(self.attention_fp32_scores(q, k, v), wo)

    def self_attention(self, w, xn, cos, sin, fp32_scores: bool = False, precise: bool = False):
        if precise:
            return self.attention_precise(xn, None, w["qkv"], None, w["qn"], w["kn"], w["o"], cos, sin)
        q, k, v = self.split(self.lin(xn, w["qkv"]), H)
        q = self.heads_norm_rope(q, w["qn"], cos, sin)
        k = self.heads_norm_rope(k, w["kn"], cos, sin)
        o = self.attention_fp32_scores(q, k, v) if fp32_scores else self.sdpa(q, k, v)
        return self.lin(o, w["o"])

    def cross_attention(self, w, xn, yn, cos, sin, fp32_scores: bool = False, precise: bool = False):
        ttnn = self.ttnn
        if precise:
            return self.attention_precise(xn, yn, w["q"], w["kv"], w["qn"], w["kn"], w["o"], cos, sin)
        q = self.split(self.lin(xn, w["q"]), 0)[0]
        kv = self.lin(yn, w["kv"])
        S = kv.shape[-2]
        k = ttnn.slice(kv, [0, 0, 0, 0], [1, 1, S, H * HD])
        v = ttnn.slice(kv, [0, 0, 0, H * HD], [1, 1, S, 2 * H * HD])
        k = self.split(k, 0)[0]
        v = self.split(v, 0)[0]
        q = self.heads_norm_rope(q, w["qn"], cos, sin)
        k = self.heads_norm_rope(k, w["kn"], cos, sin)
        o = self.attention_fp32_scores(q, k, v) if fp32_scores else self.sdpa(q, k, v)
        return self.lin(o, w["o"])

    def ffn(self, w, xn):
        ttnn = self.ttnn
        g = self.lin(xn, w["w1"], activation="silu")
        u = self.lin(xn, w["w3"])
        return self.lin(ttnn.multiply(g, u), w["w2"])

    # ---- encoder ---------------------------------------------------------------------------------------------------------
    def encoder_input(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens [1, L, 32] -> [1, 1, 2L, 32]: L register rows, then the tokens."""
        L = tokens.shape[1]
        return torch.cat([self.enc_reg.expand(L, -1), tokens[0].float()], 0)[None, None]

    def encode(self, tokens: torch.Tensor, tok_idx: torch.Tensor, hook=None):
        """Host tokens [1, L, 32] (masked), tok_idx [L, 4] -> device latents [1, 1, L, 32] fp32."""
        ttnn = self.ttnn
        L = tokens.shape[1]
        cos, sin = self.rope_tables(torch.cat([tok_idx, tok_idx], 0))
        x = self.lin(self.up(self.encoder_input(tokens), ttnn.bfloat16), self.enc_tok_w, self.enc_tok_b,
                     dtype=ttnn.float32)
        for i, w in enumerate(self.enc):
            a = self.self_attention(w["attn"], self.rms(x, w["an"]), cos, sin)
            x = ttnn.add(x, self.rms(a, w["anp"]))
            f = self.ffn(w["ffn"], self.rms(x, w["fn"]))
            x = ttnn.add(x, self.rms(f, w["fnp"]))
            if hook is not None:
                hook(i, x)
        regs = ttnn.slice(x, [0, 0, 0, 0], [1, 1, L, D])
        return self.lin(self.rms(regs, self.enc_norm), self.enc_out, dtype=ttnn.float32)

    # ---- decoder -------------------------------------------------------------------------------------------------------
    def context(self, latents, tok_idx: torch.Tensor):
        """Per sample, once: rms_norm(encoder_proj(latents)) (fp32) and the decoder RoPE tables."""
        y = self.lin(latents, self.dec_proj_w, self.dec_proj_b, dtype=self.ttnn.float32)
        cos, sin = self.rope_tables(tok_idx)
        return {"yn": self.rms(y), "cos": cos, "sin": sin}

    def velocity(self, z, step: int, ctx: dict, hook=None, mods=None):
        """Device z [1, 1, L, 32] fp32 at the step's t -> velocity [1, 1, L, 32] fp32. `mods`: the 65 scale vectors
        to use instead of step `step`'s (a trace reads them from fixed buffers)."""
        ttnn = self.ttnn
        m = self.mods[step] if mods is None else mods
        cos, sin = ctx["cos"], ctx["sin"]
        x = self.lin(z, self.dec_tok_w, self.dec_tok_b, dtype=ttnn.float32)
        for i, w in enumerate(self.dec):
            sx, sy, sa, sf = m[4 * i: 4 * i + 4]
            px, ps = self.dec_precise[i]
            a = self.cross_attention(w["xattn"], self.rms(x, scale=sx), ttnn.multiply(ctx["yn"], sy), cos, sin,
                                    precise=px)
            x = ttnn.add(x, self.rms(a, w["xnp"]))
            a = self.self_attention(w["attn"], self.rms(x, scale=sa), cos, sin, precise=ps)
            x = ttnn.add(x, self.rms(a, w["anp"]))
            f = self.ffn(w["ffn"], self.rms(x, scale=sf))
            x = ttnn.add(x, self.rms(f, w["fnp"]))
            if hook is not None:
                hook(i, x)
        return self.lin(self.rms(x, scale=m[-1]), self.dec_out, dtype=ttnn.float32)

    def euler(self, z, step: int, ctx: dict, mods=None):
        v = self.velocity(z, step, ctx, mods=mods)
        return self.ttnn.subtract(z, self.ttnn.multiply(v, self.dt))

    def sample(self, tokens: torch.Tensor, tok_idx: torch.Tensor, noise: torch.Tensor, keep=()):
        """End to end, eager: (z after the last step, {step: z}, latents) on the host."""
        lat = self.encode(tokens, tok_idx)
        ctx = self.context(lat, tok_idx)
        z = self.up(noise)
        kept = {}
        for s in range(self.steps):
            z = self.euler(z, s, ctx)
            if s + 1 in keep:
                kept[s + 1] = self.host(z)[0]
        return self.host(z)[0], kept, self.host(lat)[0]

"""ZUNA1.1 inference path in plain torch: the fp32 (and bf16) CPU reference of this port.

A re-implementation of the inference path of Zyphra/zuna at c7b01952 (src/zuna/inference/AY2l/lingua):
`EncoderTransformer`, `DecoderTransformer`, `EncoderDecoder.sample` and the lingua `Attention`, `FeedForward`,
`RMSNorm`, `RotaryEmbedding`, for the configuration of the released checkpoint (`config.json`): dim 1024, 16 encoder
and 16 decoder layers, 8 heads of 64, 4D RoPE over {x, y, z, t_coarse}, encoder_latent_downsample_factor 1 (one
register token in front of every token), no APE, no conv stem, no quantizer, all sliding windows (65536) longer than
any sequence (full bidirectional attention within one sample).

The module and parameter names are upstream's, so the checkpoint (`model.` prefix removed) loads with strict=True.
Every dtype cast of upstream's forward is kept (norms and the residual stream in fp32, linears in the weight dtype),
so `model.to(torch.bfloat16)` runs the upstream mixed-precision path. Three places where upstream's own code cannot
run with bf16 weights (a float32 tensor fed to a bf16 linear) cast the input to the weight dtype instead; in fp32
they are no-ops (see `_lin`).

Attention: upstream calls flex_attention with a block mask that is all-true for one sample; this module calls
`F.scaled_dot_product_attention` without a mask, which upstream itself uses on MPS. Same function.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class ZunaConfig:
    dim: int = 1024
    n_layers: int = 16
    head_dim: int = 64
    n_heads: int = 8
    t_dim: int = 64
    input_dim: int = 32
    encoder_output_dim: int = 32
    max_seqlen: int = 256
    rope_dim: int = 4
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    qk_norm_eps: float = 1e-5
    multiple_of: int = 256
    global_sigma: float = 0.1  # stft_global_sigma: std of the initial noise of the sampler
    num_fine_time_pts: int = 32

    @property
    def ffn_hidden(self) -> int:
        h = int(2 * (4 * self.dim) / 3)
        return self.multiple_of * ((h + self.multiple_of - 1) // self.multiple_of)

    @classmethod
    def from_json(cls, path) -> "ZunaConfig":
        m = json.loads(Path(path).read_text())["model"]
        # the released config.json fixes these; the reference implements exactly this configuration
        expect = {"dim": 1024, "n_layers": 16, "head_dim": 64, "input_dim": 32, "encoder_input_dim": 32,
                  "encoder_output_dim": 32, "encoder_latent_downsample_factor": 1, "max_seqlen": 256,
                  "rope_dim": 4, "ape_dim": 0, "tok_idx_type": "{x,y,z,tc}", "num_fine_time_pts": 32,
                  "dont_noise_chan_xyz": False, "zero_spatial": False, "register_tok_idx": "mean_all",
                  "stft_global_sigma": 0.1}
        bad = {k: (m.get(k), v) for k, v in expect.items() if m.get(k) != v}
        if bad:
            raise ValueError(f"config.json differs from the implemented configuration: {bad}")
        return cls(rope_theta=float(m["rope_theta"]))


def _lin(mod: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """mod(x) with x cast to the weight dtype. Used only where upstream feeds a float32 tensor to the linear (the
    timestep conditioner's projection and the AdaRMSNorm linears): a no-op in fp32, the bf16 reading of upstream
    otherwise."""
    return mod(x.to(mod.weight.dtype))


# ---- RoPE (lingua precompute_freqs_cis / apply_rotary_emb, 4D variant of lingua Attention.forward) -------------------
def precompute_freqs_cis(dim: int, end: int, theta: float) -> torch.Tensor:
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    cos, sin = freqs.cos(), freqs.sin()
    return torch.stack((cos, -sin, sin, cos), dim=-1).view(*freqs.size(), 2, 2)


def freqs_4d(freq_cis: torch.Tensor, tok_idx: torch.Tensor) -> torch.Tensor:
    """tok_idx [S, 4] integer {x, y, z, tc} -> [S, head_dim/2, 2, 2]: the four axes' tables side by side."""
    return torch.cat([freq_cis[tok_idx[:, i]] for i in range(tok_idx.shape[1])], dim=1)


def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor, fq: torch.Tensor, fk: torch.Tensor):
    """Interleaved-pair rotation (lingua). xq/xk [B, S, H, Dh]; fq/fk [S, Dh/2, 2, 2]."""
    xq_ = xq.reshape(*xq.shape[:-1], -1, 1, 2)
    xk_ = xk.reshape(*xk.shape[:-1], -1, 1, 2)
    fq = fq.view(1, fq.shape[0], 1, fq.shape[1], 2, 2).float()
    fk = fk.view(1, fk.shape[0], 1, fk.shape[1], 2, 2).float()
    xq_out = (xq_ * fq).sum(5).flatten(3)
    xk_out = (xk_ * fk).sum(5).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)


# ---- norms -----------------------------------------------------------------------------------------------------------
class RMSNorm(nn.Module):
    """lingua RMSNorm: normalise in fp32 with the fp32 weight, cast back to the input dtype."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.norm = nn.RMSNorm(dim, eps=eps, elementwise_affine=True)

    def forward(self, x):
        return F.rms_norm(x.float(), self.norm.normalized_shape, self.norm.weight.float(), self.eps).type_as(x)


class AdaRMSNorm(nn.Module):
    """xattn.AdaRMSNorm: rmsnorm(x) * Linear(c), in fp32."""

    def __init__(self, emb_dim: int, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Linear(emb_dim, dim, bias=True)

    def scale(self, c):
        return _lin(self.weight, c).float()

    def forward(self, x, c):
        xf = x.float()
        out = xf * torch.rsqrt((xf * xf).mean(-1, keepdim=True) + self.eps)
        return (out * self.scale(c)).type_as(x)


# ---- attention / mlp -------------------------------------------------------------------------------------------------
class Attention(nn.Module):
    """lingua Attention and xattn CrossAttention (same weights layout): q/k RMS norm per head, 4D RoPE, SDPA."""

    def __init__(self, c: ZunaConfig):
        super().__init__()
        self.h, self.hd = c.n_heads, c.head_dim
        inner = c.n_heads * c.head_dim
        self.q_norm = RMSNorm(c.head_dim, c.qk_norm_eps)
        self.k_norm = RMSNorm(c.head_dim, c.qk_norm_eps)
        self.wq = nn.Linear(c.dim, inner, bias=False)
        self.wk = nn.Linear(c.dim, inner, bias=False)
        self.wv = nn.Linear(c.dim, inner, bias=False)
        self.wo = nn.Linear(inner, c.dim, bias=False)

    def forward(self, xq, xkv, fq, fk, hook=None):
        xq = xq.to(self.wq.weight.dtype)
        xkv = xkv.to(self.wk.weight.dtype)
        b, sq, _ = xq.shape
        skv = xkv.shape[1]
        q = self.wq(xq).view(b, sq, self.h, self.hd)
        k = self.wk(xkv).view(b, skv, self.h, self.hd)
        v = self.wv(xkv).view(b, skv, self.h, self.hd)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rotary_emb(q, k, fq, fk)
        if hook is not None:
            hook("q", q), hook("k", k), hook("v", v)
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        o = o.transpose(1, 2).contiguous()
        if hook is not None:
            hook("sdpa", o)
        return self.wo(o.reshape(b, sq, self.h * self.hd))


class FeedForward(nn.Module):
    def __init__(self, c: ZunaConfig):
        super().__init__()
        self.w1 = nn.Linear(c.dim, c.ffn_hidden, bias=False)
        self.w3 = nn.Linear(c.dim, c.ffn_hidden, bias=False)
        self.w2 = nn.Linear(c.ffn_hidden, c.dim, bias=False)

    def forward(self, x):
        x = x.to(self.w1.weight.dtype)
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    """lingua TransformerBlock (encoder): pre-norm and sandwich post-norm, residual in fp32."""

    def __init__(self, c: ZunaConfig):
        super().__init__()
        self.attention = Attention(c)
        self.feed_forward = FeedForward(c)
        self.attention_norm = RMSNorm(c.dim, c.norm_eps)
        self.attention_norm_post = RMSNorm(c.dim, c.norm_eps)
        self.ffn_norm = RMSNorm(c.dim, c.norm_eps)
        self.ffn_norm_post = RMSNorm(c.dim, c.norm_eps)

    def forward(self, x, f, hook=None):
        xn = self.attention_norm(x.float()).to(self.attention.wq.weight.dtype)
        a = self.attention(xn, xn, f, f, hook)
        h = x.float() + self.attention_norm_post(a.float()).float()
        m = self.feed_forward(self.ffn_norm(h.float()).to(self.feed_forward.w1.weight.dtype))
        return h.float() + self.ffn_norm_post(m.float()).float()


class DecoderBlock(nn.Module):
    """xattn.DecoderBlock: cross-attention to the encoder latents, self-attention, SwiGLU; AdaRMSNorm pre-norms
    conditioned on the timestep embedding, RMSNorm sandwich post-norms, residual in fp32."""

    def __init__(self, c: ZunaConfig):
        super().__init__()
        self.cross_attention = Attention(c)
        self.cross_attention_x_norm = AdaRMSNorm(c.t_dim, c.dim, c.norm_eps)
        self.cross_attention_y_norm = AdaRMSNorm(c.t_dim, c.dim, c.norm_eps)
        self.attention = Attention(c)
        self.feed_forward = FeedForward(c)
        self.attention_norm = AdaRMSNorm(c.t_dim, c.dim, c.norm_eps)
        self.ffn_norm = AdaRMSNorm(c.t_dim, c.dim, c.norm_eps)
        self.cross_attention_norm_post = RMSNorm(c.dim, c.norm_eps)
        self.attention_norm_post = RMSNorm(c.dim, c.norm_eps)
        self.ffn_norm_post = RMSNorm(c.dim, c.norm_eps)

    def forward(self, x, y, c, f, fy, hook=None):
        ca = self.cross_attention
        a = ca(self.cross_attention_x_norm(x.float(), c).to(ca.wq.weight.dtype),
               self.cross_attention_y_norm(y.float(), c).to(ca.wk.weight.dtype), f, fy)
        x = x.float() + self.cross_attention_norm_post(a.float()).float()
        sa = self.attention
        xn = self.attention_norm(x.float(), c).to(sa.wq.weight.dtype)
        h = x.float() + self.attention_norm_post(sa(xn, xn, f, f, hook).float()).float()
        m = self.feed_forward(self.ffn_norm(h.float(), c).to(self.feed_forward.w1.weight.dtype))
        return h.float() + self.ffn_norm_post(m.float()).float()


class FourierConditioner(nn.Module):
    """xattn.FourierConditioner: t in [0, 1] -> proj([cos(2 pi t w), sin(2 pi t w)])."""

    def __init__(self, output_dim: int):
        super().__init__()
        self.register_buffer("weight", torch.zeros(output_dim // 2, 1))
        self.proj = nn.Linear(output_dim, output_dim)

    def forward(self, x):
        f = (2 * torch.pi * x.float() @ self.weight.float().T).type_as(x)
        return _lin(self.proj, torch.cat([f.cos(), f.sin()], dim=-1))


# ---- encoder / decoder -----------------------------------------------------------------------------------------------
class Encoder(nn.Module):
    def __init__(self, c: ZunaConfig):
        super().__init__()
        self.c = c
        self.tok_embeddings = nn.Linear(c.input_dim, c.dim)
        self.layers = nn.ModuleList(TransformerBlock(c) for _ in range(c.n_layers))
        self.norm = RMSNorm(c.dim, c.norm_eps)
        self.registers = nn.Parameter(torch.zeros(1, c.input_dim))
        self.output = nn.Linear(c.dim, c.encoder_output_dim, bias=False)
        self.register_buffer("freqs_cis", precompute_freqs_cis(c.head_dim // c.rope_dim, c.max_seqlen, c.rope_theta),
                             persistent=False)

    @staticmethod
    def interleave(x: torch.Tensor, reg: torch.Tensor) -> torch.Tensor:
        """[B, L, n] -> [B, 2L, n]: the register in front of every token (downsample factor 1)."""
        b, L, n = x.shape
        regs = reg.expand(b, L, -1).unsqueeze(2)
        return torch.cat([regs, x.reshape(b, L, 1, n)], dim=2).reshape(b, 2 * L, n)

    @staticmethod
    def interleave_tok_idx(tok_idx: torch.Tensor) -> torch.Tensor:
        """[L, 4] -> [2L, 4]; register_tok_idx 'mean_all' over a group of one token = that token's index."""
        return torch.stack([tok_idx, tok_idx], dim=1).reshape(-1, tok_idx.shape[-1])

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.tok_embeddings(self.interleave(tokens, self.registers))

    def forward(self, tokens: torch.Tensor, tok_idx: torch.Tensor, hook=None) -> torch.Tensor:
        """tokens [1, L, 32] (dropped tokens all-zero), tok_idx [L, 4] -> latents [1, L, 32]."""
        f = freqs_4d(self.freqs_cis, self.interleave_tok_idx(tok_idx))
        h = self.embed(tokens)
        for i, layer in enumerate(self.layers):
            h = layer(h, f)
            if hook is not None:
                hook(i, h)
        h = h[:, 0::2]  # registers
        return self.output(self.norm(h).to(self.output.weight.dtype))


class Decoder(nn.Module):
    def __init__(self, c: ZunaConfig):
        super().__init__()
        self.c = c
        self.tok_embeddings = nn.Linear(c.input_dim, c.dim)
        self.t_embedder = FourierConditioner(c.t_dim)
        self.encoder_proj = nn.Linear(c.encoder_output_dim, c.dim)
        self.layers = nn.ModuleList(DecoderBlock(c) for _ in range(c.n_layers))
        self.norm = AdaRMSNorm(c.t_dim, c.dim, c.norm_eps)
        self.output = nn.Linear(c.dim, c.input_dim, bias=False)
        self.register_buffer("freqs_cis", precompute_freqs_cis(c.head_dim // c.rope_dim, c.max_seqlen, c.rope_theta),
                             persistent=False)

    def forward(self, z: torch.Tensor, latents: torch.Tensor, t: torch.Tensor, tok_idx: torch.Tensor, hook=None):
        """z [1, L, 32] noisy signal, latents [1, L, 32], t [1, 1, 1] -> velocity [1, L, 32]."""
        z = z.to(self.tok_embeddings.weight.dtype)
        y = self.encoder_proj(latents.to(self.encoder_proj.weight.dtype))
        h = self.tok_embeddings(z)
        c = self.t_embedder(t)
        f = freqs_4d(self.freqs_cis, tok_idx)
        for i, layer in enumerate(self.layers):
            h = layer(h, y, c, f, f)
            if hook is not None:
                hook(i, h)
        return self.output(self.norm(h, c).to(self.output.weight.dtype))


class Zuna(nn.Module):
    """EncoderDecoder: the encoder latents condition a rectified-flow decoder sampled with Euler steps."""

    def __init__(self, c: ZunaConfig = ZunaConfig()):
        super().__init__()
        self.c = c
        self.encoder = Encoder(c)
        self.decoder = Decoder(c)

    @torch.no_grad()
    def sample(self, tokens: torch.Tensor, tok_idx: torch.Tensor, noise: torch.Tensor, steps: int = 50,
               keep=(), latents: torch.Tensor | None = None):
        """EncoderDecoder.sample with cfg 1.0 and the initial noise passed in (upstream draws
        `global_sigma * randn_like(encoder_input)`; `noise` here is that tensor, already scaled).

        Returns (z after the last step, {step: z after that step} for the steps in `keep`, latents)."""
        lat = self.encoder(tokens, tok_idx) if latents is None else latents
        dt_time = torch.tensor([1.0 / steps]).view(-1)
        dt = dt_time.unsqueeze(-1).unsqueeze(-1)
        z = noise.to(tokens.dtype)
        kept = {}
        for n, i in enumerate(range(steps, 0, -1), start=1):
            t_model = (dt_time * i).unsqueeze(1).unsqueeze(1)
            vc = self.decoder(z, lat, t_model, tok_idx)
            z = z - dt * vc
            if n in keep:
                kept[n] = z.clone()
        return z, kept, lat


def load(weights_path, config_path=None, dtype=torch.float32) -> Zuna:
    """The upstream checkpoint (safetensors, `model.` prefix) into `Zuna`, strict."""
    from safetensors.torch import load_file

    c = ZunaConfig.from_json(config_path) if config_path else ZunaConfig()
    model = Zuna(c)
    sd = {k.removeprefix("model."): v for k, v in load_file(str(weights_path), device="cpu").items()}
    model.load_state_dict(sd, strict=True)
    return model.to(dtype).eval()


def t_schedule(steps: int = 50) -> list[float]:
    """The t of each sampler step, as float32 (step 1 is t = 1)."""
    dt = torch.tensor([1.0 / steps])
    return [float(dt * i) for i in range(steps, 0, -1)]


def param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters()) + model.decoder.t_embedder.weight.numel()


__all__ = ["ZunaConfig", "Zuna", "load", "t_schedule", "precompute_freqs_cis", "freqs_4d", "apply_rotary_emb",
           "param_count"]

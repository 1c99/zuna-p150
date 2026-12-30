"""Debug probe (development windows only): one decoder layer op by op, device vs fp32 reference, starting from the
reference input of that layer. Args: subject t layer."""
import os
import sys

import torch
import torch.nn.functional as F

from tt_zuna import rope, samples
from tt_zuna._vendor.tt_med_common import metrics
from tt_zuna._vendor.tt_med_common.device import open_p150
from tt_zuna.reference import apply_rotary_emb, freqs_4d, load

s, t, li = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
assert s in samples.DEV_SUBJECTS
W = os.path.expanduser("~/data/zuna-p150/raw/zuna11/")
model = load(W + "model-00001-of-00001.safetensors", W + "config.json")
w = samples.window(s, layout="idealised")
lat = torch.load(f"eval/cache/dev/{w.key}.fp32.pt")["latent"]
z = 0.5 * w.tokens + 0.5 * w.noise if t == 0.5 else w.noise
d = model.decoder
hs = {}
with torch.no_grad():
    d(z, lat, torch.tensor([[[t]]]), w.tok_idx, hook=lambda i, h: hs.__setitem__(i, h.clone()))
    h = d.tok_embeddings(z) if li == 0 else hs[li - 1]
    c = d.t_embedder(torch.tensor([[[t]]]))
    y = d.encoder_proj(lat)
    L = d.layers[li]
    f = freqs_4d(d.freqs_cis, w.tok_idx)
    p = rope.head_perm()
    ref = {}

    def attn(A, xq, xkv, tag):
        q = A.q_norm(A.wq(xq).view(1, -1, 8, 64))
        k = A.k_norm(A.wk(xkv).view(1, -1, 8, 64))
        v = A.wv(xkv).view(1, -1, 8, 64)
        q, k = apply_rotary_emb(q, k, f, f)
        qh, kh, vh = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        sc = qh @ kh.transpose(-1, -2) / 8
        pr = sc.softmax(-1)
        ref[tag + "q"], ref[tag + "k"], ref[tag + "v"] = qh[..., p], kh[..., p], vh
        ref[tag + "scores"], ref[tag + "probs"] = sc, pr
        o = F.scaled_dot_product_attention(qh, kh, vh).transpose(1, 2).reshape(1, -1, 512)
        ref[tag + "o"] = o
        print(f"{tag}: logits max {sc.max().item():.1f}, row max-min (median) "
              f"{(sc.max(-1).values - sc.min(-1).values).median().item():.1f}, top prob median "
              f"{pr.max(-1).values.median().item():.4f}", flush=True)
        return A.wo(o)

    xn = L.cross_attention_x_norm(h, c)
    yn = L.cross_attention_y_norm(y, c)
    ref["xn"], ref["yn"] = xn, yn
    a = attn(L.cross_attention, xn, yn, "x.")
    ref["x.a"] = a
    x1 = h + L.cross_attention_norm_post(a)
    ref["x1"] = x1
    xn2 = L.attention_norm(x1, c)
    ref["xn2"] = xn2
    a2 = attn(L.attention, xn2, xn2, "s.")
    ref["s.a"] = a2
    x2 = x1 + L.attention_norm_post(a2)
    ref["x2"] = x2
    ref["out"] = x2 + L.ffn_norm_post(L.feed_forward(L.ffn_norm(x2, c)))
    print("ref out vs hook", metrics.nrmse(hs[li], ref["out"]))

from tt_zuna.tt.model import HD, TtZuna, step_table_at  # noqa: E402

with open_p150() as device:
    import ttnn

    tt = TtZuna(device, model)
    m = tt.upload_mods(step_table_at(model, t))
    ctx = tt.context(tt.up(lat[None]), w.tok_idx)
    cos, sin = ctx["cos"], ctx["sin"]
    Wd = tt.dec[li]
    dev = {}

    def dattn(Wa, xn, ykv, tag, fused):
        if fused:
            q, k, v = tt.split(tt.lin(xn, Wa["qkv"]), 8)
        else:
            q = tt.split(tt.lin(xn, Wa["q"]), 0)[0]
            kv = tt.lin(ykv, Wa["kv"])
            S = kv.shape[-2]
            k = tt.split(ttnn.slice(kv, [0, 0, 0, 0], [1, 1, S, 512]), 0)[0]
            v = tt.split(ttnn.slice(kv, [0, 0, 0, 512], [1, 1, S, 1024]), 0)[0]
        q = tt.heads_norm_rope(q, Wa["qn"], cos, sin)
        k = tt.heads_norm_rope(k, Wa["kn"], cos, sin)
        dev[tag + "q"], dev[tag + "k"], dev[tag + "v"] = q, k, v
        qs = ttnn.multiply(q, HD ** -0.5)
        sc = ttnn.matmul(qs, k, transpose_b=True, compute_kernel_config=tt.norm_k, dtype=ttnn.float32)
        pr = ttnn.softmax(sc, dim=-1, numeric_stable=True, compute_kernel_config=tt.norm_k)
        dev[tag + "scores"], dev[tag + "probs"] = sc, pr
        o = tt.attention_fp32_scores(q, k, v)
        dev[tag + "o"] = o
        return tt.lin(o, Wa["o"])

    x = tt.up(h[None])
    dev["xn"] = tt.rms(x, scale=m[4 * li])
    dev["yn"] = ttnn.multiply(ctx["yn"], m[4 * li + 1])
    dev["x.a"] = dattn(Wd["xattn"], dev["xn"], dev["yn"], "x.", False)
    dev["x1"] = ttnn.add(x, tt.rms(dev["x.a"], Wd["xnp"]))
    dev["xn2"] = tt.rms(dev["x1"], scale=m[4 * li + 2])
    dev["s.a"] = dattn(Wd["attn"], dev["xn2"], None, "s.", True)
    dev["x2"] = ttnn.add(dev["x1"], tt.rms(dev["s.a"], Wd["anp"]))
    dev["out"] = ttnn.add(dev["x2"], tt.rms(tt.ffn(Wd["ffn"], tt.rms(dev["x2"], scale=m[4 * li + 3])), Wd["fnp"]))
    for k_ in ref:
        r = ref[k_].float().reshape(-1)
        dd = tt.host(dev[k_]).reshape(-1)[: r.numel()]
        print(f"{k_:10s} pcc {metrics.pcc(r, dd):.6f} nrmse {metrics.nrmse(r, dd):.5f} maxabs err "
              f"{(r - dd).abs().max().item():.4g}", flush=True)

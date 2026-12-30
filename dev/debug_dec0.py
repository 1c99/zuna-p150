"""Debug probe: decoder layer 0 sub-op by sub-op, device vs fp32 reference (development window S001)."""
import os

import torch

from tt_zuna import rope, samples
from tt_zuna._vendor.tt_med_common import metrics
from tt_zuna._vendor.tt_med_common.device import open_p150
from tt_zuna.reference import apply_rotary_emb, freqs_4d, load

W = os.path.expanduser("~/data/zuna-p150/raw/zuna11/")
model = load(W + "model-00001-of-00001.safetensors", W + "config.json")
w = samples.window(1, layout="idealised")
d = model.decoder
L0 = d.layers[0]
ref = {}
with torch.no_grad():
    lat = model.encoder(w.enc_input, w.tok_idx)
    t = torch.tensor([[[1.0]]])
    c = d.t_embedder(t)
    y = d.encoder_proj(lat)
    h = d.tok_embeddings(w.noise)
    ref["h0"] = h
    xn = L0.cross_attention_x_norm(h, c)
    yn = L0.cross_attention_y_norm(y, c)
    ref["xn"], ref["yn"] = xn, yn
    ca = L0.cross_attention
    q = ca.q_norm(ca.wq(xn).view(1, -1, 8, 64))
    k = ca.k_norm(ca.wk(yn).view(1, -1, 8, 64))
    v = ca.wv(yn).view(1, -1, 8, 64)
    f = freqs_4d(d.freqs_cis, w.tok_idx)
    qr, kr = apply_rotary_emb(q, k, f, f)
    p = rope.head_perm()
    ref["q"] = qr[..., p].transpose(1, 2)
    ref["k"] = kr[..., p].transpose(1, 2)
    ref["v"] = v.transpose(1, 2)
    o = torch.nn.functional.scaled_dot_product_attention(qr.transpose(1, 2), kr.transpose(1, 2), v.transpose(1, 2))
    ref["sdpa"] = o.transpose(1, 2).reshape(1, -1, 512)
    a = ca.wo(ref["sdpa"])
    ref["a"] = a
    ref["x1"] = h + L0.cross_attention_norm_post(a)
    x1 = ref["x1"]
    sa = L0.attention
    ref["xn2"] = L0.attention_norm(x1, c)
    ref["a2"] = sa(ref["xn2"], ref["xn2"], f, f)
    ref["x2"] = x1 + L0.attention_norm_post(ref["a2"])
    ref["fn"] = L0.ffn_norm(ref["x2"], c)
    ref["f"] = L0.feed_forward(ref["fn"])
    ref["x3"] = ref["x2"] + L0.ffn_norm_post(ref["f"])
    ref["layer0"] = L0(h, y, c, f, f)

from tt_zuna.tt.model import TtZuna  # noqa: E402

with open_p150() as device:
    import ttnn

    tt = TtZuna(device, model)
    m = tt.mods[0]
    ctx = tt.context(tt.up(lat[None]), w.tok_idx)
    W0 = tt.dec[0]["xattn"]
    z = tt.up(w.noise[None])
    x = tt.lin(z, tt.dec_tok_w, tt.dec_tok_b, dtype=ttnn.float32)
    dev = {"h0": x}
    dev["xn"] = tt.rms(x, scale=m[0])
    dev["yn"] = ttnn.multiply(ctx["yn"], m[1])
    qd = tt.split(tt.lin(dev["xn"], W0["q"]), 0)[0]
    kv = tt.lin(dev["yn"], W0["kv"])
    S = kv.shape[-2]
    kd = tt.split(ttnn.slice(kv, [0, 0, 0, 0], [1, 1, S, 512]), 0)[0]
    vd = tt.split(ttnn.slice(kv, [0, 0, 0, 512], [1, 1, S, 1024]), 0)[0]
    dev["v"] = vd
    dev["q"] = tt.heads_norm_rope(qd, W0["qn"], ctx["cos"], ctx["sin"])
    dev["k"] = tt.heads_norm_rope(kd, W0["kn"], ctx["cos"], ctx["sin"])
    dev["sdpa"] = tt.sdpa(dev["q"], dev["k"], dev["v"])
    dev["a"] = tt.lin(dev["sdpa"], W0["o"])
    dev["x1"] = ttnn.add(x, tt.rms(dev["a"], tt.dec[0]["xnp"]))
    Wd = tt.dec[0]
    dev["xn2"] = tt.rms(dev["x1"], scale=m[2])
    dev["a2"] = tt.self_attention(Wd["attn"], dev["xn2"], ctx["cos"], ctx["sin"])
    dev["x2"] = ttnn.add(dev["x1"], tt.rms(dev["a2"], Wd["anp"]))
    dev["fn"] = tt.rms(dev["x2"], scale=m[3])
    dev["f"] = tt.ffn(Wd["ffn"], dev["fn"])
    dev["x3"] = ttnn.add(dev["x2"], tt.rms(dev["f"], Wd["fnp"]))
    hk = {}
    tt.velocity(z, 0, ctx, hook=lambda i, xx: hk.__setitem__(i, tt.host(xx)))
    dev["layer0"] = hk[0]
    print("mods[0][0] vs table", metrics.pcc(tt.host(m[0]).reshape(-1)[:1024], tt.table_host[0, 0]))
    for k_ in ref:
        r = ref[k_].float().reshape(-1)
        dd = (dev[k_] if isinstance(dev[k_], torch.Tensor) else tt.host(dev[k_])).reshape(-1)[: r.numel()]
        print(f"{k_:6s} shape ref {tuple(ref[k_].shape)} dev {tuple(dev[k_].shape)} pcc {metrics.pcc(r, dd):.6f} "
              f"nrmse {metrics.nrmse(r, dd):.5f}")

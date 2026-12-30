"""Debug probe (development window only): decoder layer by layer at t = 0.5, device vs fp32 reference, plus the
attention logit range of each layer's self- and cross-attention on the reference."""
import os
import sys

import torch

from tt_zuna import samples
from tt_zuna._vendor.tt_med_common import metrics
from tt_zuna._vendor.tt_med_common.device import open_p150
from tt_zuna.reference import load

s = int(sys.argv[1]) if len(sys.argv) > 1 else 2
t = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
assert s in samples.DEV_SUBJECTS
W = os.path.expanduser("~/data/zuna-p150/raw/zuna11/")
model = load(W + "model-00001-of-00001.safetensors", W + "config.json")
w = samples.window(s, layout="idealised")
ref = torch.load(f"eval/cache/dev/{w.key}.fp32.pt")
lat = ref["latent"]
z = 0.5 * w.tokens + 0.5 * w.noise if t == 0.5 else w.noise
dec_ref = {}
logit = {}


def qk_hook(name):
    def f(mod, args, out):
        logit[name] = out
    return f


with torch.no_grad():
    v_ref = model.decoder(z, lat, torch.tensor([[[t]]]), w.tok_idx, hook=lambda i, h: dec_ref.__setitem__(i, h.clone()))
print("v ref vs cache", metrics.nrmse(ref["v_t05" if t == 0.5 else "v_t1"], v_ref))

from tt_zuna.tt.model import TtZuna, step_table_at  # noqa: E402

with open_p150() as device:
    tt = TtZuna(device, model)
    ctx = tt.context(tt.up(lat[None]), w.tok_idx)
    mods = tt.upload_mods(step_table_at(model, t))
    dd = {}
    v = tt.host(tt.velocity(tt.up(z[None]), 0, ctx, mods=mods, hook=lambda i, x: dd.__setitem__(i, tt.host(x)[0, 0])))[0]
    for i in range(16):
        print(f"layer{i:02d} pcc {metrics.pcc(dec_ref[i][0], dd[i]):.6f} nrmse {metrics.nrmse(dec_ref[i][0], dd[i]):.5f} "
              f"absmax {dec_ref[i].abs().max().item():.1f}", flush=True)
    print("v", metrics.nrmse(v_ref, v), "per-channel worst:")
    e = ((v_ref[0] - v[0]) ** 2).mean(-1)
    top = torch.topk(e, 5).indices
    print("worst tokens", top.tolist(), "chan", [int(w.chan[j]) for j in top.tolist()],
          "err", e[top].tolist(), "mean err", e.mean().item())

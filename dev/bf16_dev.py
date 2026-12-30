"""Development windows only: the bf16 CPU outputs (gate.cpu_outputs) next to the fp32 cache of M1, and the device
outputs if a dry run left them, to see the device against the v2 bound before the profile is fixed. Run in the
canonical environment, as the gate references are."""
import json
import os
import sys
from pathlib import Path

import torch

from tt_zuna import gate, samples
from tt_zuna._vendor.tt_med_common import gates_v2, metrics
from tt_zuna.reference import load

W = os.path.expanduser("~/data/zuna-p150/raw/zuna11/")
root = Path("eval/cache/dev")
torch.set_num_threads(8)
m16 = load(W + "model-00001-of-00001.safetensors", W + "config.json", torch.bfloat16)
for s in map(int, sys.argv[1:]):
    assert s in samples.DEV_SUBJECTS
    w = samples.window(s, layout="idealised")
    f = torch.load(root / f"{w.key}.fp32.pt")
    p = root / f"{w.key}.bf16.pt"
    b = torch.load(p) if p.exists() else gate.cpu_outputs(m16, w, lat_fp32=f["latent"])
    torch.save(b, p)
    dp = root / f"{w.key}.device.pt"
    d = torch.load(dp) if dp.exists() else {}
    for n in gate.OUTPUTS:
        row = {}
        for m, fn in (("pcc", metrics.pcc), ("nrmse", metrics.nrmse)):
            e = float(fn(f[n], b[n]))
            e = 1 - e if m == "pcc" else e
            fl = gates_v2.FLOORS[gates_v2.metric_type(m)]
            dd = None if n not in d else float(fn(f[n], d[n]))
            dd = None if dd is None else (1 - dd if m == "pcc" else dd)
            row[m] = {"bf16": e, "device": dd, "floor": fl}
        print(w.key, n, json.dumps(row), flush=True)

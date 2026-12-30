"""M1: the fp32 CPU reference on real weights, development subjects only (docs/GATES.md 2.2).

Per window: the 50-step sample with 16 channels dropped; NMSE of the dropped channels against the recording for ZUNA
and for the spherical spline of the 48 kept channels; NMSE of the kept channels (ZUNA re-generates them too). Saves
the fp32 outputs (gate.cpu_outputs) to eval/cache/dev/ (idealised) or eval/cache/dev/template/ for the M2 stage checks."""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from tt_zuna import data, gate, samples, spline
from tt_zuna.reference import load

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default=os.path.expanduser("~/data/zuna-p150/raw/zuna11/model-00001-of-00001.safetensors"))
ap.add_argument("--config", default=os.path.expanduser("~/data/zuna-p150/raw/zuna11/config.json"))
ap.add_argument("--subjects", type=int, nargs="+", default=list(samples.DEV_SUBJECTS))
ap.add_argument("--out", required=True)
ap.add_argument("--cache", default="eval/cache/dev")
data.add_layout_args(ap)
a = ap.parse_args()
if set(a.subjects) & set(samples.GATE_SUBJECTS):
    raise SystemExit("gate subjects are not development inputs")
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "code"], text=True).strip())
model = load(a.weights, a.config, torch.float32)
cache = data.layout_dir(a.cache, a.layout)
cache.mkdir(parents=True, exist_ok=True)
res = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "commit": commit, "code_dirty": dirty,
       "capability": torch.backends.cpu.get_cpu_capability(), "threads": torch.get_num_threads(), "windows": []}
for s in a.subjects:
    w = samples.window(s, layout=a.layout, elc=a.elc)
    t0 = time.time()
    out = gate.cpu_outputs(model, w)
    sec = time.time() - t0
    torch.save({k: v.clone() for k, v in out.items()}, cache / f"{w.key}.fp32.pt")
    rec = data.untokenize(out["sample50"][0], 64)
    drop, keep = w.drop, [i for i in range(64) if i not in w.drop]
    spl = spline.interpolate(w.signal, w.spline_pos, drop)
    row = {"window": w.key, "drop": drop, "seconds": round(sec, 1),
           "nmse_zuna_dropped": samples.nmse(w.signal[drop], rec[drop]),
           "nmse_spline_dropped": samples.nmse(w.signal[drop], spl[drop]),
           "nmse_zuna_kept": samples.nmse(w.signal[keep], rec[keep]),
           "pcc_zuna_dropped": float(np.corrcoef(w.signal[drop].ravel(), rec[drop].ravel())[0, 1]),
           "pcc_spline_dropped": float(np.corrcoef(w.signal[drop].ravel(), spl[drop].ravel())[0, 1]),
           "signal_std": float(w.signal.std()), "sample_std": float(rec.std()),
           "latent_std": float(out["latent"].std())}
    res["windows"].append(row)
    print(json.dumps(row), flush=True)
for k in ("nmse_zuna_dropped", "nmse_spline_dropped", "nmse_zuna_kept"):
    res["mean_" + k] = float(np.mean([r[k] for r in res["windows"]]))
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "windows"}))

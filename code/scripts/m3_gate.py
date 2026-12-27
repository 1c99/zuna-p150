"""M3 gate: the 8 rows of docs/GATES.md from the cached fp32 / bf16 / device outputs of the gate windows, plus the
reported-not-gated values (per-window metrics, reconstruction NMSE of the dropped channels, z1/z25)."""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

import torch

from tt_zuna import data, gate, samples, spline
from tt_zuna._vendor.tt_med_common import metrics, refmanifest

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="eval/cache/gate")
ap.add_argument("--subjects", type=int, nargs="+", default=list(samples.GATE_SUBJECTS), help="dry runs only")
ap.add_argument("--out", required=True)
a = ap.parse_args()
root = Path(a.root)
doc = json.loads((root / "reference_manifest.v2.json").read_text())
problems = refmanifest.verify(doc, root)
runs = {r: [] for r in ("fp32", "bf16", "device")}
wins = []
for s in a.subjects:
    w = samples.window(s)
    wins.append(w)
    for r in runs:
        p = root / f"{w.key}.{r}.pt"
        runs[r].append(torch.load(p) if p.exists() else {})
results = gate.rows(runs["fp32"], runs["bf16"], runs["device"])
if problems:  # a reference file differs from its manifest or the host was off canonical: no row can pass
    from tt_zuna._vendor.tt_med_common import gates_v2

    results = [gates_v2.Result(r.key, gates_v2.INCONCLUSIVE, r.type, r.d_device, r.e_ref, r.bound,
                               "manifest: " + "; ".join(problems)) for r in results]
rep = {"subjects": a.subjects, "date": time.strftime("%Y-%m-%d %H:%M:%S"),
       "commit": subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip(),
       "manifest_problems": problems, "reference_commit": doc["port_commit"],
       "rows": [r.__dict__ for r in results], "verdict": gate.verdict(results), "per_window": {}, "recon": {}}
for i, w in enumerate(wins):
    pw = {}
    for o in list(gate.OUTPUTS) + ["z1", "z25"]:
        r = runs["fp32"][i].get(o)
        for run in ("bf16", "device"):
            x = runs[run][i].get(o)
            if r is not None and x is not None:
                pw[f"{o}.{run}"] = {"pcc": metrics.pcc(r, x), "nrmse": metrics.nrmse(r, x)}
    rep["per_window"][w.key] = pw
    drop = w.drop
    rec = {"spline": samples.nmse(w.signal[drop], spline.interpolate(w.signal, w.pos, drop)[drop])}
    for run in runs:
        z = runs[run][i].get("sample50")
        if z is not None:
            rec[run] = samples.nmse(w.signal[drop], data.untokenize(z.reshape(-1, 32), 64)[drop])
    rep["recon"][w.key] = rec
rep["recon_mean"] = {k: float(np.mean([v[k] for v in rep["recon"].values() if k in v]))
                     for k in ("spline", "fp32", "bf16", "device")}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(rep, indent=1))
for r in results:
    print(f"{r.key:16s} {r.verdict:12s} d_dev {r.d_device}  e_ref {r.e_ref}  bound {r.bound}  {r.reason}")
print("VERDICT", rep["verdict"], "| recon NMSE of dropped channels (mean):", json.dumps(rep["recon_mean"]))

"""M3 gate: the 8 rows of docs/GATES.md from the cached fp32 / bf16 / device outputs of the gate windows, plus the
reported-not-gated values (per-window metrics, reconstruction NMSE of the dropped channels, z1/z25).

A stopped run (`--stopped`, or a device pool that is empty or partly unreadable) pools only the windows with a readable
device file, marks each row "within bound" or "over bound", and has the verdict "stopped, incomplete"."""
import argparse
import dataclasses
import json
import subprocess
import time
from pathlib import Path

import numpy as np

import torch

from tt_zuna import data, files, gate, refcheck, samples, spline
from tt_zuna._vendor.tt_med_common import gates_v2, metrics

STOPPED = "stopped, incomplete"
MARK = {gates_v2.PASS: "within bound", gates_v2.FAIL: "over bound"}

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="eval/cache/gate")
ap.add_argument("--subjects", type=int, nargs="+", default=list(samples.GATE_SUBJECTS), help="the windows to pool")
ap.add_argument("--device-dir", help="folder of the .device.pt files (default: --root)")
ap.add_argument("--stopped", action="store_true", help="score a stopped run: never PASS or FAIL")
ap.add_argument("--out", required=True)
data.add_layout_args(ap)
a = ap.parse_args()
root = Path(a.root)
device_dir = Path(a.device_dir) if a.device_dir else root


def load_device(path: Path, ref: dict) -> dict:
    """The outputs of one device file; it raises if the file does not hold them all as tensors of the reference's shape."""
    out = torch.load(path)
    for o in [*gate.OUTPUTS, "z1", "z25"]:
        if o in gate.OUTPUTS or o in out:
            if not (isinstance(out[o], torch.Tensor) and (o not in ref or out[o].shape == ref[o].shape)):
                got = tuple(out[o].shape) if isinstance(out[o], torch.Tensor) else type(out[o]).__name__
                want = tuple(ref[o].shape) if o in ref else "a tensor"
                raise ValueError(f"{o} is {got}, the reference is {want}")
    return out


wins = [samples.window(s, layout=a.layout, elc=a.elc) for s in a.subjects]
doc, problems = refcheck.load(root)
if doc is not None:
    problems = refcheck.check_windows(doc, root, wins, a.layout, False)
device_file = {w.key: device_dir / f"{w.key}.device.pt" for w in wins}
device, unreadable = {}, []
if not problems:  # with a problem no tensor is loaded
    for w in wins:
        p = device_file[w.key]
        if not p.exists():
            continue
        ref = torch.load(root / f"{w.key}.fp32.pt")
        try:
            device[w.key] = load_device(p, ref)
        except Exception as e:  # noqa: BLE001 -- a half or damaged file is reported, never scored
            message = " ".join(str(e).replace(str(p), p.name).split())  # one line, no folder
            unreadable.append(f"{p.name}: {type(e).__name__}: {message}")
    empty = not device
else:
    empty = not any(p.exists() for p in device_file.values())
stopped = a.stopped or bool(unreadable) or empty
pool = [w for w in wins if w.key in device] if stopped else wins
runs = {r: [] for r in ("fp32", "bf16", "device")}
if not problems:
    for w in pool:
        for r in ("fp32", "bf16"):
            runs[r].append(torch.load(root / f"{w.key}.{r}.pt"))
        runs["device"].append(device.get(w.key, {}))
if problems:  # a reference is missing, changed or of another layout, or the host was off canonical: no row can pass
    results = [gates_v2.Result(k, gates_v2.INCONCLUSIVE, gates_v2.metric_type(k), None, None, None,
                               "manifest: " + "; ".join(problems)) for k in gate.ROWS]
    pool = []
elif not pool:
    results = []
else:
    results = gate.rows(runs["fp32"], runs["bf16"], runs["device"])
if stopped:
    results = [dataclasses.replace(r, verdict=MARK.get(r.verdict, r.verdict)) for r in results]
rep = {"subjects": a.subjects, "date": time.strftime("%Y-%m-%d %H:%M:%S"),
       "commit": subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip(),
       "layout": a.layout, "manifest_problems": problems, "reference_commit": doc and doc.get("port_commit"),
       "windows_pooled": [w.key for w in pool],
       "windows_without_device_file": [k for k, p in device_file.items() if not p.exists()],
       "unreadable_device_files": unreadable, "partial_files": files.partials(device_dir),
       "rows": [r.__dict__ for r in results], "verdict": STOPPED if stopped else gate.verdict(results),
       "per_window": {}, "recon": {}}
for i, w in enumerate(pool):
    pw = {}
    for o in list(gate.OUTPUTS) + ["z1", "z25"]:
        r = runs["fp32"][i].get(o)
        for run in ("bf16", "device"):
            x = runs[run][i].get(o)
            if r is not None and x is not None:
                pw[f"{o}.{run}"] = {"pcc": metrics.pcc(r, x), "nrmse": metrics.nrmse(r, x)}
    rep["per_window"][w.key] = pw
    drop = w.drop
    rec = {"spline": samples.nmse(w.signal[drop], spline.interpolate(w.signal, w.spline_pos, drop)[drop])}
    for run in runs:
        z = runs[run][i].get("sample50")
        if z is not None:
            rec[run] = samples.nmse(w.signal[drop], data.untokenize(z.reshape(-1, 32), 64)[drop])
    rep["recon"][w.key] = rec
rep["recon_mean"] = {k: float(np.mean(v)) for k in ("spline", "fp32", "bf16", "device")
                     if (v := [x[k] for x in rep["recon"].values() if k in x])}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(rep, indent=1))
for r in results:
    print(f"{r.key:16s} {r.verdict:12s} d_dev {r.d_device}  e_ref {r.e_ref}  bound {r.bound}  {r.reason}")
for line in problems:
    print("manifest problem:", line)
for line in unreadable:
    print("unreadable device file, not scored:", line)
for line in rep["partial_files"]:
    print("leftover temporary file, not scored:", line)
print("VERDICT", rep["verdict"], f"| windows pooled: {len(pool)} of {len(wins)}",
      "| recon NMSE of dropped channels (mean):", json.dumps(rep["recon_mean"]))

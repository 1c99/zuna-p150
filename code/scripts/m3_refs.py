"""M3 references: fp32 and bf16 CPU outputs (gate.cpu_outputs) of the gate windows, in the canonical v2 CPU
environment, written to eval/cache/gate/ with reference_manifest.v2.json (docs/GATES.md section 3).

Run with the canonical variables set before Python starts:
  ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
Resumable: a window whose two files exist is not recomputed; the manifest is rebuilt from all files at the end. A half
pair (one of the two files) stops the run, and so does a folder whose references were made with another layout or whose
manifest lists windows that --subjects leaves out (the new manifest would drop them) or cannot be read."""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import torch

from tt_zuna import data, gate, refcheck, samples
from tt_zuna._vendor.tt_med_common import refmanifest
from tt_zuna.reference import load

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default=os.path.expanduser("~/data/zuna-p150/raw/zuna11/model-00001-of-00001.safetensors"))
ap.add_argument("--config", default=os.path.expanduser("~/data/zuna-p150/raw/zuna11/config.json"))
ap.add_argument("--root", default="eval/cache/gate")
ap.add_argument("--subjects", type=int, nargs="+", default=list(samples.GATE_SUBJECTS))
data.add_layout_args(ap)
a = ap.parse_args()
root = Path(a.root)
# A manifest that is there but cannot be used may hold entries a new one would drop: stop before anything is made.
old, unusable = refcheck.load(root) if os.path.lexists(root / refcheck.MANIFEST) else (None, [])
if unusable:
    raise SystemExit(f"{root}: {'; '.join(unusable)}; nothing computed or changed")


def pair(s: int) -> tuple[Path, Path]:
    key = f"S{s:03d}{samples.RUN}@{samples.START_S:g}s"
    return root / f"{key}.fp32.pt", root / f"{key}.bf16.pt"


half = [p.name for s in a.subjects if pair(s)[0].exists() != pair(s)[1].exists() for p in pair(s) if p.exists()]
if half:
    raise SystemExit(f"half a reference pair, not overwritten: {', '.join(half)}")
torch.set_num_threads(8)
host = refmanifest.host_env()
print(json.dumps(host), flush=True)
if host["deviations"]:
    raise SystemExit(f"not the canonical environment: {host['deviations']}")
commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
if subprocess.check_output(["git", "status", "--porcelain", "code"], text=True).strip():
    raise SystemExit("uncommitted code: the manifest must name the commit that made the references")
root.mkdir(parents=True, exist_ok=True)
wins = {s: samples.window(s, layout=a.layout, elc=a.elc) for s in a.subjects}
pos = next(iter(wins.values())).pos
if any((w.pos != pos).any() for w in wins.values()):
    raise SystemExit("the windows have different positions")
want = {"layout": a.layout}
if a.layout == "template":
    want |= {"elc_sha256": data.ELC_SHA256, "positions_sha256": data.positions_sha256(pos)}
# The layout a folder's references were made with: its manifest, else (none written yet) the note made before the first
# pair, else (v0.1.0 wrote neither until the end) idealised.
note = root / "layout.json"
if any(root.glob("*.fp32.pt")):
    if old is None:  # no manifest yet
        old = json.loads(note.read_text()) if note.exists() else {}
    had = {k: old.get(k) for k in want} | {"layout": old.get("layout", "idealised")}
    if had != want:
        raise SystemExit(f"{root} holds references of {had}, this run is {want}: use an empty --root")
    left_out = {e["sample"] for e in old.get("entries", [])} - {w.key for w in wins.values()}
    if left_out:
        raise SystemExit(f"the manifest of {root} also lists {', '.join(sorted(left_out))}: give their --subjects too")
else:
    note.unlink(missing_ok=True)  # a link goes, not its target
    with open(note, "x") as f:
        f.write(json.dumps(want) + "\n")
m32 = load(a.weights, a.config, torch.float32)
m16 = load(a.weights, a.config, torch.bfloat16)
times = {}
for s in a.subjects:
    w = wins[s]
    f32, f16 = root / f"{w.key}.fp32.pt", root / f"{w.key}.bf16.pt"
    if f32.exists() and f16.exists():
        continue
    t0 = time.time()
    o32 = gate.cpu_outputs(m32, w)
    t1 = time.time()
    o16 = gate.cpu_outputs(m16, w, lat_fp32=o32["latent"])
    t2 = time.time()
    torch.save(o32, f32)
    torch.save(o16, f16)
    times[w.key] = {"fp32_s": round(t1 - t0, 1), "bf16_s": round(t2 - t1, 1)}
    print(time.strftime("%H:%M:%S"), w.key, json.dumps(times[w.key]), flush=True)
entries = []
for s in a.subjects:
    key = wins[s].key
    for role in ("fp32", "bf16"):
        p = root / f"{key}.{role}.pt"
        o = torch.load(p)
        for name in gate.OUTPUTS:
            entries.append(refmanifest.entry(root, p, role=role, sample=key, split=name, tensor=o[name]))
doc = refmanifest.build("zuna-p150", commit, entries, host)
doc["times"] = times
doc |= want
(root / "reference_manifest.v2.json").write_text(json.dumps(doc, indent=1))
print("manifest entries", len(entries), "problems", refmanifest.verify(doc, root))

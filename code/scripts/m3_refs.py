"""M3 references: fp32 and bf16 CPU outputs (gate.cpu_outputs) of the gate windows, in the canonical v2 CPU
environment, written to eval/cache/gate/ with reference_manifest.v2.json (docs/GATES.md section 3).

Run with the canonical variables set before Python starts:
  ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
Resumable: a window whose two files exist is not recomputed; the manifest is rebuilt from all files at the end."""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import torch

from tt_zuna import gate, samples
from tt_zuna._vendor.tt_med_common import refmanifest
from tt_zuna.reference import load

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default=os.path.expanduser("~/data/zuna-p150/raw/zuna11/model-00001-of-00001.safetensors"))
ap.add_argument("--config", default=os.path.expanduser("~/data/zuna-p150/raw/zuna11/config.json"))
ap.add_argument("--root", default="eval/cache/gate")
a = ap.parse_args()
torch.set_num_threads(8)
host = refmanifest.host_env()
print(json.dumps(host), flush=True)
if host["deviations"]:
    raise SystemExit(f"not the canonical environment: {host['deviations']}")
commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
if subprocess.check_output(["git", "status", "--porcelain", "code"], text=True).strip():
    raise SystemExit("uncommitted code: the manifest must name the commit that made the references")
root = Path(a.root)
root.mkdir(parents=True, exist_ok=True)
m32 = load(a.weights, a.config, torch.float32)
m16 = load(a.weights, a.config, torch.bfloat16)
times = {}
for s in samples.GATE_SUBJECTS:
    w = samples.window(s)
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
for s in samples.GATE_SUBJECTS:
    key = f"S{s:03d}{samples.RUN}@{samples.START_S:g}s"
    for role in ("fp32", "bf16"):
        p = root / f"{key}.{role}.pt"
        o = torch.load(p)
        for name in gate.OUTPUTS:
            entries.append(refmanifest.entry(root, p, role=role, sample=key, split=name, tensor=o[name]))
doc = refmanifest.build("zuna-p150", commit, entries, host)
doc["times"] = times
(root / "reference_manifest.v2.json").write_text(json.dumps(doc, indent=1))
print("manifest entries", len(entries), "problems", refmanifest.verify(doc, root))

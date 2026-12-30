"""M3 device run: the outputs of docs/GATES.md section 4 for every gate window on the p150a, plus device timing.

Needs the fp32 references (code/scripts/m3_refs.py): the velocity probes are conditioned on the fp32 latents.
Writes eval/cache/gate/<window>.device.pt (through a temporary file) and a JSON log of times. The sample runs as the
traced sampler (tt/trace.py, mode "step"), the port's default path."""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import torch

from tt_zuna import data, files, gate, refcheck, samples
from tt_zuna._vendor.tt_med_common.device import open_p150
from tt_zuna.reference import load

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default=os.path.expanduser("~/data/zuna-p150/raw/zuna11/model-00001-of-00001.safetensors"))
ap.add_argument("--config", default=os.path.expanduser("~/data/zuna-p150/raw/zuna11/config.json"))
ap.add_argument("--root", default="eval/cache/gate")
ap.add_argument("--profile", default="accurate")
ap.add_argument("--subjects", type=int, nargs="+", default=list(samples.GATE_SUBJECTS))
ap.add_argument("--timing-repeats", type=int, default=5)
ap.add_argument("--out", required=True)
ap.add_argument("--trace-region", type=int, default=64 << 20)
data.add_layout_args(ap)
a = ap.parse_args()
commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "code"], text=True).strip())
root = Path(a.root)
# Everything that can refuse the run comes before the model and the device: SystemExit, so no traceback.
try:
    wins = [samples.window(s, layout=a.layout, elc=a.elc) for s in a.subjects]
except data.ElcError as e:
    raise SystemExit(f"STOP: {e}")
doc, problems = refcheck.load(root)
if doc is not None:
    problems = refcheck.check_windows(doc, root, wins, a.layout, True)
if problems:
    raise SystemExit("STOP: references: " + "; ".join(problems))
model = load(a.weights, a.config, torch.float32)
log = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "commit": commit, "code_dirty": dirty, "profile": a.profile,
       "windows": {}, "timing": {}}

from tt_zuna.tt.model import TtZuna, step_table_at  # noqa: E402
from tt_zuna.tt.trace import TracedSampler  # noqa: E402

with open_p150(trace_region_size=a.trace_region) as device:
    import ttnn

    tt = TtZuna(device, model, a.profile)
    sampler = None
    for w in wins:
        ref = torch.load(root / f"{w.key}.fp32.pt")
        out = {}
        t0 = time.time()
        lat = tt.encode(w.enc_input, w.tok_idx)
        out["latent"] = tt.host(lat)[0]
        enc_s = time.time() - t0
        ctx_ref = tt.context(tt.up(ref["latent"][None]), w.tok_idx)
        for name, zin in gate.velocity_inputs(w).items():
            mods = tt.upload_mods(step_table_at(model, gate.VELOCITY_T[name]))
            out[name] = tt.host(tt.velocity(tt.up(zin[None]), 0, ctx_ref, mods=mods))[0]
        del ctx_ref
        ctx = tt.context(lat, w.tok_idx)
        if sampler is not None:
            sampler.release()
        sampler = TracedSampler(tt, ctx, w.tokens.shape[1], mode="step")
        sampler.load_noise(w.noise)
        t0 = time.time()
        kept = sampler.run(keep=gate.KEEP)
        out["sample50"] = sampler.result()[None]
        sample_s = time.time() - t0
        for k, v in kept.items():
            out[f"z{k}"] = v[None]
        files.save_atomic(out, root / f"{w.key}.device.pt")
        log["windows"][w.key] = {"encoder_eager_s": round(enc_s, 3), "sample_traced_with_readbacks_s": round(sample_s, 3),
                                 "trace_capture_s": round(sampler.capture_s, 2)}
        print(w.key, json.dumps(log["windows"][w.key]), flush=True)

    # timing on the last window: encoder eager, traced sample without readbacks, per step
    enc_ms, smp_ms = [], []
    for _ in range(a.timing_repeats):
        ttnn.synchronize_device(device)
        t0 = time.perf_counter()
        lat = tt.encode(w.enc_input, w.tok_idx)
        ttnn.synchronize_device(device)
        enc_ms.append(1e3 * (time.perf_counter() - t0))
        sampler.load_noise(w.noise)
        ttnn.synchronize_device(device)
        t0 = time.perf_counter()
        sampler.run()
        ttnn.synchronize_device(device)
        smp_ms.append(1e3 * (time.perf_counter() - t0))
    med = lambda v: sorted(v)[len(v) // 2]  # noqa: E731
    log["timing"] = {"window": w.key, "tokens": int(w.tokens.shape[1]), "encoder_eager_ms": enc_ms,
                     "sample50_traced_ms": smp_ms, "encoder_eager_median_ms": med(enc_ms),
                     "sample50_traced_median_ms": med(smp_ms), "per_step_median_ms": med(smp_ms) / gate.STEPS}
    print(json.dumps(log["timing"]), flush=True)
    sampler.release()

Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(log, indent=1))

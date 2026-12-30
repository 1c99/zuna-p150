"""M2: the device path stage by stage against the fp32 CPU reference, on one development window.

Stages: every encoder layer's output and the latents (device encoder from the masked tokens); every decoder layer's
output and the velocity at t = 1 (device decoder fed the fp32 latents and the initial noise); then the eager 50-step
sample against the fp32 sample (from the M1 cache when present, else computed here). PCC and NRMSE per stage; the
bf16 CPU run's latents and velocity for scale. Device times are eager (no trace) and only indicative."""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import torch

from tt_zuna import data, gate, samples
from tt_zuna._vendor.tt_med_common import metrics
from tt_zuna._vendor.tt_med_common.device import open_p150
from tt_zuna.reference import load

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default=os.path.expanduser("~/data/zuna-p150/raw/zuna11/model-00001-of-00001.safetensors"))
ap.add_argument("--config", default=os.path.expanduser("~/data/zuna-p150/raw/zuna11/config.json"))
ap.add_argument("--subject", type=int, default=1)
ap.add_argument("--profile", default="accurate")
ap.add_argument("--steps", type=int, default=50, help="sampler steps to run on the device (50 = full sample)")
ap.add_argument("--no-bf16", action="store_true")
ap.add_argument("--trace", nargs="*", default=[], choices=["step", "loop"], help="also run the traced sampler")
ap.add_argument("--trace-region", type=int, default=64 << 20)
ap.add_argument("--cache", default="eval/cache/dev")
ap.add_argument("--out", required=True)
data.add_layout_args(ap)
a = ap.parse_args()
assert a.subject in samples.DEV_SUBJECTS, "M2 uses development windows only"
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "code"], text=True).strip())
res = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "commit": commit, "code_dirty": dirty, "profile": a.profile,
       "stages": {}, "times_ms": {}}


def stage(name, ref, dev):
    r, d = ref.float().reshape(-1), dev.float().reshape(-1)
    m = {"pcc": metrics.pcc(r, d), "nrmse": metrics.nrmse(r, d)}
    res["stages"][name] = m
    print(f"{name:24s} pcc {m['pcc']:.6f}  nrmse {m['nrmse']:.5f}", flush=True)


model = load(a.weights, a.config, torch.float32)
w = samples.window(a.subject, layout=a.layout, elc=a.elc)
L = w.tokens.shape[1]
enc_ref = {}
with torch.no_grad():
    lat = model.encoder(w.enc_input, w.tok_idx, hook=lambda i, h: enc_ref.__setitem__(i, h.clone()))
    dec_ref = {}
    v_ref = model.decoder(w.noise, lat, torch.tensor([[[1.0]]]), w.tok_idx,
                          hook=lambda i, h: dec_ref.__setitem__(i, h.clone()))
bf = None
if not a.no_bf16:
    mb = load(a.weights, a.config, torch.bfloat16)
    with torch.no_grad():
        lat_b = mb.encoder(w.enc_input.bfloat16(), w.tok_idx)
        v_b = mb.decoder(w.noise.bfloat16(), lat.bfloat16(), torch.tensor([[[1.0]]]), w.tok_idx)
    bf = {"latent": {"pcc": metrics.pcc(lat, lat_b.float()), "nrmse": metrics.nrmse(lat, lat_b.float())},
          "v_t1": {"pcc": metrics.pcc(v_ref, v_b.float()), "nrmse": metrics.nrmse(v_ref, v_b.float())}}
    res["bf16_cpu"] = bf
    print("bf16 CPU:", json.dumps(bf), flush=True)
    del mb

from tt_zuna.tt.model import TtZuna  # noqa: E402  (ttnn import after the CPU work)

with open_p150(trace_region_size=a.trace_region if a.trace else 0) as device:
    import ttnn

    t0 = time.time()
    tt = TtZuna(device, model, a.profile)
    res["times_ms"]["load_weights"] = 1e3 * (time.time() - t0)
    enc_dev = {}

    def ehook(i, x):
        enc_dev[i] = tt.host(x)[0, 0]

    t0 = time.time()
    lat_d = tt.encode(w.enc_input, w.tok_idx, hook=ehook)
    lat_dh = tt.host(lat_d)[0]
    res["times_ms"]["encoder_first"] = 1e3 * (time.time() - t0)
    for i in range(16):
        h = enc_ref[i][0]
        ref_rows = torch.cat([h[0::2], h[1::2]], 0)  # device order: registers, then tokens
        stage(f"enc.layer{i:02d}", ref_rows, enc_dev[i])
    stage("latent", lat, lat_dh)
    for k in range(2):
        t0 = time.time()
        tt.host(tt.encode(w.enc_input, w.tok_idx))
        res["times_ms"][f"encoder_eager_{k}"] = 1e3 * (time.time() - t0)

    ctx = tt.context(tt.up(lat[None]), w.tok_idx)
    dec_dev = {}
    v_d = tt.host(tt.velocity(tt.up(w.noise[None]), 0, ctx,
                              hook=lambda i, x: dec_dev.__setitem__(i, tt.host(x)[0, 0])))[0]
    for i in range(16):
        stage(f"dec.layer{i:02d}", dec_ref[i][0], dec_dev[i])
    stage("v_t1", v_ref, v_d)
    z = tt.up(w.noise[None])
    for k in range(3):
        ttnn.synchronize_device(device)
        t0 = time.time()
        zz = tt.euler(z, 0, ctx)
        ttnn.synchronize_device(device)
        res["times_ms"][f"step_eager_{k}"] = 1e3 * (time.time() - t0)
    del zz

    cache = data.layout_dir(a.cache, a.layout) / f"{w.key}.fp32.pt"
    ref_out = torch.load(cache) if cache.exists() else None
    if a.steps:
        ctx2 = tt.context(lat_d, w.tok_idx)
        z = tt.up(w.noise[None])
        ttnn.synchronize_device(device)
        t0 = time.time()
        kept = {}
        for s in range(a.steps):
            z = tt.euler(z, s, ctx2)
            if s + 1 in (1, 25, 50):
                kept[s + 1] = tt.host(z)[0, 0]
        ttnn.synchronize_device(device)
        res["times_ms"][f"sample_{a.steps}_eager_with_readback"] = 1e3 * (time.time() - t0)
        if ref_out is None:
            ref_out = gate.cpu_outputs(model, w)
        for s, name in ((1, "z1"), (25, "z25"), (50, "sample50")):
            if s in kept:
                stage(f"sample.{name}", ref_out[name][0], kept[s])
        eager50 = kept.get(50)
        from tt_zuna.tt.trace import TracedSampler  # noqa: E402

        for mode in a.trace:
            try:
                t0 = time.time()
                smp = TracedSampler(tt, ctx2, L, mode=mode)
                res["times_ms"][f"trace_{mode}_build"] = 1e3 * (time.time() - t0)
                ms = []
                for _ in range(3):
                    smp.load_noise(w.noise)
                    ttnn.synchronize_device(device)
                    t0 = time.perf_counter()
                    smp.run()
                    ttnn.synchronize_device(device)
                    ms.append(1e3 * (time.perf_counter() - t0))
                res["times_ms"][f"sample50_trace_{mode}"] = ms
                zt = smp.result()
                stage(f"trace_{mode}.sample50", ref_out["sample50"][0], zt)
                if eager50 is not None:
                    res["stages"][f"trace_{mode}.equal_to_eager"] = bool(torch.equal(zt, eager50))
                    print(f"trace {mode}: bit-identical to eager: {torch.equal(zt, eager50)}; ms {ms}", flush=True)
                smp.release()
                del smp
            except Exception as e:  # noqa: BLE001 -- record and go on
                res["times_ms"][f"trace_{mode}_error"] = repr(e)[:500]
                print(f"trace {mode} failed: {e!r}"[:800], flush=True)

Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=1))
print(json.dumps(res["times_ms"]))

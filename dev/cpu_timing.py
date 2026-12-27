"""CPU cost of the reference (real weights, random input, no data): encoder and one decoder pass, fp32 and bf16.
Used to size the gate's CPU runs; outputs no metric."""
import argparse
import os
import time

import torch

from tt_zuna.reference import load

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default=os.path.expanduser("~/data/zuna-p150/raw/zuna11/model-00001-of-00001.safetensors"))
ap.add_argument("--config", default=os.path.expanduser("~/data/zuna-p150/raw/zuna11/config.json"))
ap.add_argument("--tokens", type=int, default=2560)
ap.add_argument("--threads", type=int, default=8)
a = ap.parse_args()
torch.set_num_threads(a.threads)
print("capability", torch.backends.cpu.get_cpu_capability(), "threads", torch.get_num_threads(),
      {k: os.environ.get(k) for k in ("ATEN_CPU_CAPABILITY", "MKL_CBWR", "ONEDNN_MAX_CPU_ISA")}, flush=True)
g = torch.Generator().manual_seed(0)
L = a.tokens
tokens = 0.1 * torch.randn(1, L, 32, generator=g)
tok_idx = torch.randint(0, 100, (L, 4), generator=g)
tok_idx[:, 3] = torch.arange(L) // 64
for dt in (torch.float32, torch.bfloat16):
    m = load(a.weights, a.config, dt)
    with torch.no_grad():
        t0 = time.time()
        lat = m.encoder(tokens.to(dt), tok_idx)
        t1 = time.time()
        v = m.decoder(tokens.to(dt), lat, torch.tensor([[[1.0]]]), tok_idx)
        t2 = time.time()
    print(f"{dt}: encoder {t1 - t0:.1f} s, one decoder pass {t2 - t1:.1f} s, |v| {v.float().std():.4f}", flush=True)
    del m

"""The 50-step sampler as a TTNN trace: every decoder pass and Euler update replayed on the device.

mode "step": one step captured once; before each replay the step's 65 scale vectors are copied into the fixed
buffers the trace reads, and after it z_out is copied back into z_in (device-to-device copies, no host data).
mode "loop": all 50 steps captured as one trace (each step reads its own scale vectors); one replay is the sample.
Everything the trace reads is allocated before the capture and kept alive until the trace is released.
"""

from __future__ import annotations

import time

import torch


class TracedSampler:
    def __init__(self, tt, ctx: dict, L: int, mode: str = "step"):
        ttnn = tt.ttnn
        self.tt, self.ctx, self.mode, self.L = tt, ctx, mode, L
        self.device = tt.device
        self.z_in = tt.up(torch.zeros(1, 1, L, 32))
        if mode == "step":
            self.cur = [ttnn.clone(m) for m in tt.mods[0]]
        # warm-up (compile every program) on a scratch z, eagerly
        tmp = tt.euler(self.z_in, 0, ctx, mods=self.cur if mode == "step" else None)
        ttnn.synchronize_device(self.device)
        del tmp
        t0 = time.time()
        self.tid = ttnn.begin_trace_capture(self.device, cq_id=0)
        if mode == "step":
            self.z_out = tt.euler(self.z_in, 0, ctx, mods=self.cur)
        else:
            z = self.z_in
            for s in range(tt.steps):
                z = tt.euler(z, s, ctx)
            self.z_out = z
        ttnn.end_trace_capture(self.device, self.tid, cq_id=0)
        ttnn.synchronize_device(self.device)
        self.capture_s = time.time() - t0

    def load_noise(self, noise: torch.Tensor):
        ttnn = self.tt.ttnn
        host = ttnn.from_torch(noise.float().reshape(1, 1, self.L, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        ttnn.copy_host_to_device_tensor(host, self.z_in)

    def run(self, keep=()):
        """The full sample from the loaded noise. Returns ({step: host z} for the steps in keep, mode "step" only)."""
        ttnn, tt = self.tt.ttnn, self.tt
        kept = {}
        if self.mode == "loop":
            ttnn.execute_trace(self.device, self.tid, cq_id=0, blocking=False)
            return kept
        for s in range(tt.steps):
            for src, dst in zip(tt.mods[s], self.cur):
                ttnn.copy(src, dst)
            ttnn.execute_trace(self.device, self.tid, cq_id=0, blocking=False)
            ttnn.copy(self.z_out, self.z_in)
            if s + 1 in keep:
                kept[s + 1] = tt.host(self.z_in)[0, 0]
        return kept

    def result(self) -> torch.Tensor:
        z = self.z_out if self.mode == "loop" else self.z_in
        return self.tt.host(z)[0, 0]

    def release(self):
        self.tt.ttnn.release_trace(self.device, self.tid)

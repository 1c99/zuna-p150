"""Precision and program profiles of the device code, one table.

  accurate  bf16 weights; every matmul HiFi4 with fp32 accumulation; norms, RoPE and the residual in fp32; the decoder
            self-attention with fp32 scores and softmax (its q/k norm gains reach ~66; with the SDPA op the
            self-attention output of decoder layer 0 has pcc 0.76 and the velocity NRMSE is 0.115, against 0.013
            for the bf16 CPU run, on development window S001, M2 2026-12-24). The decoder cross-attention likewise
            (q/k gain products up to ~800 in layers 1-2; with SDPA there, v_t05 on development window S002 has nrmse
            0.021 against 0.0088 for bf16 CPU, dev/bf16_dev.py 2026-12-24); fp32 scores alone did not change that
            (logits reach 6e3 / 2.5e4 in decoder layer 1, dev/debug_layer.py), so in the decoder attention q, k and v
            also stay fp32 from the projections on (the precise path). With it in every decoder attention all 8 rows
            of both development windows are below bf16 CPU, 50 steps 11.85 s. It is used where the largest q-norm x
            k-norm weight product exceeds `precise_gain` = 50 (self-attention of layers 0, 1, 2, 3, 4, 7, 10 and
            cross-attention of layers 1, 2; the rest is under 26) and the SDPA op elsewhere; the encoder uses SDPA.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    name: str
    weights: str          # ttnn dtype name of the big matmul weights
    matmul_fidelity: str
    q_chunk: int          # SDPA chunk sizes
    k_chunk: int
    precise_gain: float = 50.0  # decoder attentions whose q/k norm-weight product exceeds this run the precise path


PROFILES: dict[str, Profile] = {
    "accurate": Profile("accurate", "bfloat16", "HiFi4", 256, 256),
}

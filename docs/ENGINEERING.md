# Engineering notes: ZUNA1.1 on p150a

The accuracy check passed: 8 of 8 rows, the card against fp32 on a CPU.\
It needed an fp32 attention path in the decoder layers with large query and key norm gains.\
The quality result of the first ZUNA's paper was not reproduced, on the CPU or on the card ([M1.md](M1.md)).

What we did and why, as of v0.1.0, with the note on 0.2.0 under Next. Times are medians of repeated 50-step runs on one p150a in the test PC, shared
with other jobs. Research use only, not a medical device.

## What runs where

- **Card:** the 16 encoder layers, the 16 decoder layers and the sampler's update, in TTNN.
- **Host:** EDF reading, resampling, filtering, normalisation, tokens, electrode positions, RoPE tables, the
  timestep-conditioning table and the initial noise.

## Design choices

- The register tokens come first in the sequence, not interleaved as upstream does. Attention is full and each token's
  RoPE comes from its own position and time, so the order does not change a token's output
  ([`tt/model.py`](../code/tt_zuna/tt/model.py)).
- Every AdaRMSNorm scale of the 50 steps is one host table, computed once per model and uploaded once. The
  cross-attention input is normalised once per sample.
- One decoder step is captured as a trace and replayed 50 times ([`tt/trace.py`](../code/tt_zuna/tt/trace.py)).

This is the first release, so there is no before/after speed figure between releases.

## Accuracy

The check asks whether the card gives the same answer as fp32 on a CPU, within a bound set by a bf16 CPU run
([GATES.md](GATES.md)). It does not measure EEG quality.

**First verdict, on record: PASS, 8 of 8 rows (2026-12-24).** [Results](../packaging/evidence/p150/wavefive-r7-9700x/m3/m3_gate.json),
[table](M3.md).

The scored code is development commit `af8a5a1`. Under `code/`, only docstrings in `data.py` and `spline.py` have changed
since then, and `repro.py` with its test and the two layout-check scripts (`layout_positions.py`, `layout_check.py`) were added;
the other model, gate and script files are byte-identical to it. The
wrapper `reproduce.sh` is newer too.

The fixes below were chosen on development windows only (subjects 1 and 2), before the card ran any gate window. The CPU
references of the gate windows were already being computed while fix 2 was made.

1. **Decoder self-attention.**
   Symptom: with the SDPA op, the output of decoder layer 0's self-attention had PCC 0.76 against fp32, and the 50-step
   sample had NRMSE 0.276
   ([op by op](../packaging/evidence/p150/wavefive-r7-9700x/m2/debug_dec0_S001_sdpa.log),
   [stages](../packaging/evidence/p150/wavefive-r7-9700x/m2/m2_stages_S001_sdpa.log)).
   Cause: the query and key norm gains reach about 66 (read from the checkpoint's norm weights).
   Fix: scores and softmax in fp32.
   Check: decoder layers NRMSE 0.010 to 0.029, sample 0.0161
   ([stages](../packaging/evidence/p150/wavefive-r7-9700x/m2/m2_stages_S001_fp32scores.log)).
2. **The velocity at t = 0.5.**
   Symptom: on window S002, NRMSE 0.0213 on the card against 0.0088 for bf16 CPU
   ([rows](../packaging/evidence/p150/wavefive-r7-9700x/m2/bf16_dev.log)).
   Cause: in decoder layer 1 the attention logits reach 6.4e3 (cross) and 2.5e4 (self), and the softmax amplifies the
   bf16 rounding of q and k ([op by op](../packaging/evidence/p150/wavefive-r7-9700x/m2/debug_layer1_S002_S001_t05.log)).
   Fix: q, k and v stay fp32 too, in the attentions whose q and k norm-gain product is above 50.
   Check: NRMSE 0.0076 on S002, and all 8 rows of S001 and S002 within the bound
   ([dry run](../packaging/evidence/p150/wavefive-r7-9700x/m2/m3dry_dev_precise_gain50.log)).

**Cost of the fixes.** 50 traced steps took 5.04 s with the SDPA op everywhere, which is inaccurate here, and 6.96 s
with the profile that shipped ([stages](../packaging/evidence/p150/wavefive-r7-9700x/m2/m2_stages_S001_sdpa.log),
[dry run](../packaging/evidence/p150/wavefive-r7-9700x/m2/m3dry_dev_precise_gain50.log)). Shared, loaded PC.

## Tried and didn't help

- **fp32 scores alone** in the decoder cross-attention as well: the S002 velocity at t = 0.5 stayed at NRMSE 0.0211,
  and 50 steps took 8.91 s ([dry run](../packaging/evidence/p150/wavefive-r7-9700x/m2/m3dry_dev_fp32scores_cross.log)).
- **The fp32 path in every decoder attention:** all development rows passed, but 50 steps took 11.85 s, so it did not
  ship ([dry run](../packaging/evidence/p150/wavefive-r7-9700x/m2/m3dry_dev_precise_all.log)).
- **One trace of all 50 steps** instead of one step's trace replayed 50 times: bit-identical, 5.02 s against 5.04 s
  ([stages](../packaging/evidence/p150/wavefive-r7-9700x/m2/m2_stages_S001_sdpa.log)). The step trace ships.

## Limits

- One input shape: 64 channels x 5 s. Batch 1, one chip, one profile.
- Research scripts for fixed windows of one public dataset. No server and no API.
- The reconstructed channels are poor; do not use them ([README](../README.md#limitations)).
- Traced against eager was checked bit for bit with earlier profiles only, not with the gated one.

## Next

Version 0.2.0 makes MNE's `standard_1020` template the default and ran it on the p150a in a fresh check on windows seen before
([M3.md](M3.md#fresh-check-of-version-020-template-layout)). Held-out windows that no run has seen are still not run.

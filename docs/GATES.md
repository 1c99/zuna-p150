# zuna-p150 accuracy gate (M3): pre-registration

Status: registered 2026-12-24, before any device run with the real weights and before any reference output of the
gate windows exists. This file and the constants in `code/tt_zuna/gate.py` and `code/tt_zuna/samples.py` (checked
by `tests/test_gate_host.py`) are fixed. They are not edited after the measured run. The first complete run is the
result, PASS or FAIL. A rerun is allowed only after an infrastructure fault (card hang, process killed for memory),
and the faulted run is kept in the evidence too.

The rule is the project's v2 rule (`ports/GATES_V2_PREREG.md`, vendored as `tt_med_common.gates_v2`): a row passes
iff `d_dev <= 1.5 * e_ref + floor`, with `e_ref` the distance of the bf16 CPU run from the fp32 CPU run and `d_dev`
that of the device run, same input, same noise.

## 1. Data and training-set overlap
EEG Motor Movement/Imagery Dataset v1.0.0 (PhysioNet `eegmmidb`, ODC-By 1.0; 109 subjects, 64 channels, 160 Hz;
de-identified, public). The ZUNA (v1) paper lists this dataset (as "BCI2000 motor imagery") among four held-out
evaluation sets not in its training sources. ZUNA1.1's larger training corpus is not listed; its sources (TUH,
OpenNeuro) include an OpenNeuro copy of this dataset (`ds004362`). **So these recordings may be in ZUNA1.1's
training data.** That does not affect the device gate (device against CPU on the same input), but every quality
number on this data (reconstruction NMSE against the recording) is reported with this caveat.

## 2. Windows
### 2.1 One window
Run `R04` (motor imagery, left/right fist) of a subject. The whole run is resampled to 256 Hz and high-passed at
0.5 Hz (`data.resample`, `data.highpass`); the window is the 5.0 s from 30.0 s (1280 samples); average reference,
z-score per channel, divided by 10, clipped to +/-1 (`data.normalize_segment`). Positions: `data.montage_1010`,
discretised (`data.discretize`). 64 x 40 = 2560 tokens, order "A".

Dropped channels: `sorted(numpy.random.default_rng(subject).choice(64, 16, replace=False))`, their tokens zeroed
in the encoder input. Initial sampler noise: `0.1 * torch.randn(1, 2560, 32)` from `torch.Generator` seeded
`1000 * subject + 1`. (`samples.window`, `samples.drop_channels`, `samples.noise_for`.)

### 2.2 Which subjects
- **Development** (M1, M2, any tuning of the device code): subjects 1, 2, 3, 4. Never gate inputs.
- **Gate (held out from all development)**: the 8 highest-numbered subjects whose R04 header is 64 channels at
  160 Hz. The header survey (`code/scripts/survey.py`, run 2026-12-24 before this file) found subjects 88, 92 and 100
  at 128 Hz and all others at 160 Hz, so the gate subjects are **102, 103, 104, 105, 106, 107, 108, 109**.
  No output of the model on these windows exists before this file is committed.

## 3. The three runs
| run | what runs |
|---|---|
| `fp32` | `tt_zuna.reference` (upstream's inference path, see its docstring), float32, WAVEFIVE CPU |
| `bf16` | the same module after `model.to(torch.bfloat16)`: weights bf16, the floating inputs (encoder input, noise, decoder input z, latents fed to a velocity probe) cast to bf16, tok_idx integer. Upstream's own fp32 casts stay (norms, residual stream, RoPE products, the Euler update, whose fp32 dt makes z fp32 after the first step). Where upstream's code feeds an fp32 tensor to a linear (timestep projection, AdaRMSNorm linears), the input is cast to the weight dtype (`reference._lin`). |
| `device` | this port on the WAVEFIVE p150a, its default profile at the commit of the M3 run; host parts (tokens, RoPE tables, the timestep-conditioning table) in fp32 on the host. The profile's settings are fixed before the M3 run, from development-subject results only. |

CPU environment: the canonical v2 environment (`ATEN_CPU_CAPABILITY=avx2`, `MKL_CBWR=AVX2,STRICT`,
`ONEDNN_MAX_CPU_ISA=AVX2`, 8 threads, torch 2.11.0+cpu of the tt-metal Python environment). Measured cost there on
random input (2026-12-24, `dev/cpu_timing.py`): fp32 encoder 5.4 s and 3.6 s per decoder pass; bf16 18.1 s and
12.3 s. The references are written to the git-ignored `eval/cache/` with a `reference_manifest.v2.json`
(`tt_med_common.refmanifest`).

## 4. Outputs compared
For each gate window:

| output | definition |
|---|---|
| `latent` | the encoder output [1, 2560, 32] from the masked encoder input (each run its own encoder) |
| `v_t1` | one decoder pass (velocity) at t = 1.0 with z = the initial noise, conditioned on the **fp32** latents |
| `v_t05` | one decoder pass at t = 0.5 with z = 0.5 * clean tokens + 0.5 * noise, conditioned on the fp32 latents |
| `sample50` | z after the full 50-step Euler sampler (cfg 1.0) from the initial noise, each run end to end (own encoder) |

The velocity probes feed every run the same fp32 latents so they measure the decoder alone; `sample50` measures the
whole model including the 50-step accumulation.

## 5. The gate
Metrics, each over the 8 windows pooled (all values of the output of all windows concatenated), `x` the run's
output and `r` the fp32 output: `pcc` = Pearson correlation (`tt_med_common.metrics.pcc`, type `similarity`,
distance `1 - pcc`, floor 1e-5) and `nrmse` = rms(x - r) / std(r) (`tt_med_common.metrics.nrmse`, type
`relative_error`, floor 2e-3).

Rows (8): `latent_pcc`, `latent_nrmse`, `v_t1_pcc`, `v_t1_nrmse`, `v_t05_pcc`, `v_t05_nrmse`, `sample50_pcc`,
`sample50_nrmse`. Each passes iff `d_dev <= 1.5 * e_ref + floor`. The verdict is PASS iff all 8 pass
(`gates_v2.port_verdict`); a missing or non-finite value fails its row.

## 6. Reported, not gated
- Per-window values of every row's metric, for bf16 and device.
- Reconstruction quality of the dropped channels against the recording, per window and pooled: NMSE (upstream's
  `compute_nmse`) of fp32, bf16, device and of the spherical spline (`spline.interpolate`) from the 48 kept channels.
  With the section 1 caveat.
- z after steps 1 and 25 against fp32 (PCC, NRMSE).
- Device time: encoder, one sampler step, the 50-step sample (median of repeats, traced if traced), host prep.
  Speed is reported, not gated.

## 7. Constants (machine-readable; `tests/test_gate_host.py` compares them with the code)
```json
{
  "K": 1.5,
  "floors": {"similarity": 1e-05, "relative_error": 0.002},
  "rows": ["latent_pcc", "latent_nrmse", "v_t1_pcc", "v_t1_nrmse", "v_t05_pcc", "v_t05_nrmse", "sample50_pcc",
           "sample50_nrmse"],
  "gate_subjects": [102, 103, 104, 105, 106, 107, 108, 109],
  "dev_subjects": [1, 2, 3, 4],
  "run": "R04", "start_s": 30.0, "window_s": 5.0, "n_drop": 16, "steps": 50,
  "velocity_t": {"v_t1": 1.0, "v_t05": 0.5}
}
```

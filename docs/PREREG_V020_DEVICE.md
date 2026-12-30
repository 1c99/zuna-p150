# Pre-registration of the fresh device check of v0.2.0 (template layout, p150a against fp32)

Committed before any reference or card output of these runs exists. It holds the two values that C1 fixed (`head_transform` and `positions_sha256`, from `v020/head_transform.json`) and the later decisions on stopped runs (decided 2026-12-28).
The constants of section 2.10 are compared with the code by `code/tt_zuna/tests/test_prereg_v020_host.py`.
In section 2.8, `$EV` is `packaging/evidence/p150/wavefive-r7-9700x/v020`, `$R` is `eval/cache/v020`, and the `s*.sh` files are the run scripts `s0` to `s4`, which source `env.sh`. For reading only, copies of these six scripts, with their sha256 values, are in `$EV/run/`, added in the evidence commit C3. No run or score reads them.

### 2.1 State what kind of check this is

This is a fresh check, not a held-out gate. All 12 windows were seen before. Subjects 1-4 were the development windows, subjects 102-109 the M3 gate windows, and all 12 ran in the layout check with this template on the CPU.
Their template fp32 reconstruction NMSE is already known from `m1/layout_check.json`.
The frozen M3 gate and its record (PASS, 8 of 8 rows, idealised layout) stay first and unchanged, and this check does not re-score them.
The first complete run of this check is its result, PASS or FAIL.

### 2.2 Fix the inputs

- The windows are the 12 of the layout check. Subjects 1, 2, 3, 4, 102, 103, 104, 105, 106, 107, 108 and 109, run R04, 5.0 s from 30.0 s, preprocessed as in `GATES.md` section 2.1.
- Dropped channels are `samples.drop_channels(subject)`, 16 of 64. Initial noise is `samples.noise_for(subject, 2560)`, seed `1000 * subject + 1`. Neither has changed since M1.
- The layout is `"template"`: the 64 positions that `data.template_positions` computes from `colin27_1020.elc` (MNE commit and sha256 in section 2.10) with the transform C1 ships. Their float32 sha256 is in section 2.10.
- The sampler runs 50 Euler steps with cfg 1.0. The profile is `accurate` at the C2 commit. C2 checks `git diff --quiet af8a5a1 C2 -- code/tt_zuna/tt code/tt_zuna/reference.py code/tt_zuna/rope.py code/tt_zuna/gate.py code/tt_zuna/_vendor`.
- The profile picks its precise attention layers from weights only (`tt/model.py:111-116`), so the layout does not change which layers run precise.

### 2.3 Name the three runs

| run | what runs | where |
|---|---|---|
| `fp32` | `tt_zuna.reference` in float32, `gate.cpu_outputs` | the test PC's CPU, canonical v2 environment |
| `bf16` | the same module after `model.to(torch.bfloat16)`, velocity probes on the fp32 latents, as in `GATES.md` section 3 | the same CPU and environment |
| `device` | `m3_device.py`, profile `accurate`, traced sampler, worker dispatch, 1.5 GB trace region | the test PC's p150a, tt-metal `18b718f8` |

`code/scripts/m3_refs.py --layout template --subjects <the 12>` makes `fp32` and `bf16` in one process and writes `reference_manifest.v2.json`.
The canonical environment is `ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8` with torch 2.11.0+cpu, and `m3_refs.py` stops on any deviation.

### 2.4 Compare the same outputs as M3

The outputs are `latent`, `v_t1`, `v_t05` and `sample50` as defined in `GATES.md` section 4.
The metrics come from `tt_med_common.metrics`. `pcc` has type `similarity`, distance `max(0, 1 - pcc)` and floor 1e-5. `nrmse` has type `relative_error`, distance `nrmse` and floor 2e-3.
Each of the 8 rows (`latent_pcc` to `sample50_nrmse`) pools all 12 windows, every value concatenated in subject order.

### 2.5 Write the bound now

A row passes if and only if `d_dev <= 1.5 * e_ref + floor`. `e_ref` is the distance of the bf16 CPU run from the fp32 CPU run, and `d_dev` that of the device run, on the same inputs and noise.
This is the v2 rule of `docs/GATES_V2_PREREG.md` sections 2-4 in 1c99/tt-med, unchanged, vendored as `tt_med_common.gates_v2`.
Each row takes the first verdict that applies, in the order of v2 section 4. NO-DATA comes first, then INCONCLUSIVE, then FAIL (the device value is missing, not finite, or over the bound), then PASS.
The check's verdict is `gates_v2.port_verdict` over the 8 rows. It is FAIL if any row fails, else INCONCLUSIVE if any row is inconclusive, else PASS if any row passes, else NO-DATA.
This holds for a complete run. A stopped run has no verdict and is reported as "stopped, incomplete" (section 2.8).
`m3_gate.py --layout template --subjects <the 12>` computes it, and `v020/v020_gate.json` holds the verdict.

### 2.6 Report every other number, ungated

- The same 8 rows pooled over the 8 held-out windows and over the 4 development windows, with `d_dev`, `e_ref`, bound and the verdict the rule would give, labelled "not gated".
- Per window, PCC and NRMSE of bf16 and device against fp32, for the four outputs and for z after steps 1 and 25.
- Reconstruction NMSE of the 16 dropped channels against the recording, per window and as means over 12, 8 and 4 windows, for fp32, bf16, device and the 7-term spline about MNE's fitted origin. The caveat of `GATES.md` section 1 applies, since the recordings may be in ZUNA1.1's training data.
- This run's fp32 reconstruction NMSE next to the layout check's. The CPU environments differ (AVX2 here, AVX512 there), so the last digits may differ. The difference is reported as it is.
- Device times as `m3_device.py` records them, with `load1` at the start and whether `~/.ram.lock` was held. Unless `load1 < 1.5` and no one holds `~/.ram.lock`, they are labelled "shared, loaded PC". No CPU ratio is published.
- The v0.1.0 numbers come first on every page. These are the M3 record (PASS, 8 of 8, idealised) and the layout-check table.

### 2.7 Run the controls before any reference

`code/scripts/v020_controls.py` runs on the CPU in seconds and writes `v020/v020_controls.json`. If a control fails, the run stops before the references and nothing is scored.

- Control 1 checks that the template inputs are the layout check's. For each of the 12 windows, `samples.window(s)` has its 64 positions equal to `float32(positions_m)` of the recorded positions file (sha256 `3ac8bc3a…`), all 192 bins of `tok_idx` equal to that file's bins, and `spline_pos` equal to `float32(positions_m) - float64(origin_m)` with dtype float64. All three are compared bit for bit. The positions' sha256 equals `positions_sha256` of section 2.10. Its 7-term spline NMSE lies within 1e-12 of `spline7.nmse_dropped` in `layout_check.json`.
- Control 2 checks that the record inputs are unchanged. For each of the 8 gate windows, `samples.window(s, layout="idealised")` has `pos` equal to `montage_1010(names)` and `tok_idx` equal to its bins, bit for bit. Its spline NMSE lies within 1e-12 of `recon[...]["spline"]` in `m3/m3_gate.json`.
- The inputs are compared bit for bit and the spline NMSE within 1e-12, because the recorded values ran with 4 and 8 threads and LAPACK may change the last bits with the thread count. Every difference is recorded.

### 2.8 Stop on faults, reset once

- **Every attempt keeps its own files.** Each attempt `n` writes `v020_refs.a<n>.log`, `v020_device.a<n>.log`, `v020_device.a<n>.json` and `v020_device_load.a<n>.txt` under `$EV`. The scripts run with `set -o noclobber` and stop rather than overwrite any log, JSON or output.
- **The references are checked by `refcheck` before the card and again at scoring.** The device step starts only when `refcheck.problems(..., exact=True)` is empty for the 12 windows. That means 96 `ok` entries, every file matching its sha256, no host deviation, and `layout`, `elc_sha256` and `positions_sha256` matching C2.
  At scoring, `m3_gate.py` checks with `exact=False` for the windows it pools, so the 8-window and 4-window pools are not refused for the other windows' entries. `s4_score.sh` runs one `exact` check of all 12 first, into `$EV/v020_refcheck.score.txt`, and goes on to score whatever it finds, since a problem there makes the rows INCONCLUSIVE.
  After the `refs` step, `s2_refs.sh` writes the manifest's sha256 to `$EV/v020_manifest.sha256` and copies the manifest to `$EV`. The operator adds that sha256 to the freeze record of the check before the device step. Scoring stops if the manifest's sha256 has changed.
- **A references restart is allowed once.** The references are deterministic and are not the measurement. If the `refs` step is killed (memory, timeout, reboot), the operator runs `s2_refs.sh 2` once. It moves every window that has only one of its two files, and every pair that fails `torch.load`, to `~/jobs/zuna-v020/faulted-refs-2/`. A `reference_manifest.v2.json` that cannot be read (a cut-off write) is moved there too, and the rerun names all 12 subjects. It deletes nothing. `m3_refs.py` then skips the complete pairs and refuses a half pair (C1). A second kill goes to the person responsible for the check.
- **The card lock is held from the first attempt through the reset and the one retry.** `s3_device.sh` runs entirely inside one `flock -n -E 75 ~/.p150.lock` and is started with `setsid nohup`. Exit 75 means the card was busy and nothing ran. The operator tries again later and never stops another job.
  Inside the hold, the reset is `tt-smi -r 0` itself, because a nested `flock` on the same lock file would wait for its own holder.
- **A card fault has a fixed definition.** It is an attempt that exits with 124 (timeout) or any code above 128 (killed by a signal, 128 plus its number, such as 134 abort, 135 bus error, 137 kill, 139 crash or 143 term), or with any other non-zero code and a `Traceback` or `NOC0 is hung` in that attempt's log. Log lines alone, with exit 0, are not a fault. A non-zero exit up to 128 without a traceback is a refusal, such as `refcheck` or a tt-metal mismatch. It stops the check with no retry.
- **Only a fault gets the one reset and retry.** `s3_device.sh 2` reads the last `RC=` line of attempt 1's log. `RC=0` means nothing to retry. A refusal stops with no reset. A fault, or no `RC=` line because the script itself died, leads to the reset and attempt 2.
  On a fault, `s3_device.sh` moves `$R/*.device.pt` to `~/jobs/zuna-v020/faulted-1/`, kept and never deleted, and writes their sha256 list to `$EV/faulted-1.sha256`. Then it runs `tt-smi -r 0` and attempt 2 at the same commit. C3 commits the logs, JSON and sha256 lists of every attempt. The tensors stay on the test PC, like the record's cache.
  A fault in attempt 2 stops the check as "stopped, incomplete" with no verdict, and the operator reports to the person responsible for the check.
  A reset that fails or does not finish is "stopped, incomplete" too, with no second reset and no attempt 2 (decided 2026-12-28).
- **A stopped run is scored as "stopped, incomplete", never PASS or FAIL.** The run is complete when the last attempt's log ends with `RC=0` and `$R` holds 12 device files. Otherwise it is stopped, for example after a refusal or a fault in attempt 2. `s4_score.sh` reads this from the logs. It refuses to score while a retry is still due, and the operator runs `s3_device.sh 2` first.
  A stop before any output gives a "stopped, incomplete" report with no measured rows, and an empty list of kept files is valid (decided 2026-12-28).
  Every measured row is still reported. `m3_gate.py --stopped` scores the last attempt's device files in `$R` and, after a retry, attempt 1's kept files in `faulted-1/`, each pool apart, with the windows each covers. Attempt 1's kept files are scored also when the reset failed and no attempt 2 ran.
- **The run starts clean.** It uses its own clone (`s0_prepare.sh` refuses an existing `src`) and an empty root (`test ! -e $R`). The record cache `~/ports/zuna-p150/eval/cache/gate` is never read or written. `s3_device.sh` stops unless tt-metal is at `18b718f8cc9c9f15ecec754e28489d1dc915dd81`.

### 2.9 Decide now what a FAIL changes

The template stays the default whatever this check finds. The layout is a property of the model's input, and the device verdict is reported as measured.
A FAIL is shown first on the pages and stays on record. No setting is tuned on these windows. A fix would need new windows and its own pre-registration.

### 2.10 Fix the constants (compared with the code by `code/tt_zuna/tests/test_prereg_v020_host.py`)

```json
{
  "check": "v020-template-device",
  "kind": "fresh check, windows seen before; not a held-out gate",
  "subjects": [1, 2, 3, 4, 102, 103, 104, 105, 106, 107, 108, 109],
  "gated_pool": "all 12",
  "reported_pools": {"held-out 8": [102, 103, 104, 105, 106, 107, 108, 109], "development 4": [1, 2, 3, 4]},
  "layout": "template",
  "elc": {"path": "mne/channels/data/montages/colin27_1020.elc", "mne_tag": "v1.13.2",
          "mne_commit": "bf67729b805865b5bb0f2f97621e416278efd1b2", "bytes": 2896,
          "sha256": "9936aa407862cc85f060e9f0c741f01cfbbd7e9ff5c75541a0622d1cb0b4d97e"},
  "head_transform": "b",
  "positions_sha256": "1ec00d5c677bce1071003782d7d5234daa03c3a8ea7c2bc10387cb7808e52ffb",
  "origin_m": [-0.0007834481371181373, 0.015072014135837317, 0.044550073491097714],
  "positions_file_sha256": "3ac8bc3aad0e0625a83a74d417785acbedf98da40d0adcff42cac757e6f4d679",
  "run": "R04", "start_s": 30.0, "window_s": 5.0, "n_drop": 16, "steps": 50, "profile": "accurate",
  "K": 1.5, "floors": {"similarity": 1e-05, "relative_error": 0.002},
  "distance": {"similarity": "max(0, 1 - s)", "relative_error": "v"},
  "rows": ["latent_pcc", "latent_nrmse", "v_t1_pcc", "v_t1_nrmse", "v_t05_pcc", "v_t05_nrmse",
           "sample50_pcc", "sample50_nrmse"],
  "verdict": "gates_v2.port_verdict",
  "manifest_entries": 96,
  "velocity_t": {"v_t1": 1.0, "v_t05": 0.5},
  "tt_metal": "18b718f8cc9c9f15ecec754e28489d1dc915dd81"
}
```

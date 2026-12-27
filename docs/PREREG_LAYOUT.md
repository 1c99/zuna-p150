# Pre-registration: the electrode-layout check (2026-12-28)

Written and committed before any score of this check. One run, one layout; nothing is tuned and no second layout is
tried afterwards. The frozen gate (docs/GATES.md) is not touched: the layout is an input on all sides of it.

## Question

The first result (docs/M1.md: ZUNA reconstructs dropped channels worse than a spherical spline) used an idealised
spherical layout. What are the numbers with the layout Zyphra's own pipeline gives the model?

## Template and frame, from Zyphra's code

Zyphra/zuna at c7b01952 (read from the source copy this port was written from; it has no .git, so the commit id is the
port's record; sha256 of the files read below).

| What | Where (under src/zuna/) |
|---|---|
| the .fif reconstruction entry point defaults to montage="standard_1020" | pipeline.py:203, passed on at pipeline.py:283 |
| the config says v4_montage: standard_1020, "used ONLY if a .fif lacks channel positions" | inference/AY2l/lingua/apps/AY2latent_bci/configs/config_infer_fif.yaml:119 |
| channels without positions get raw.set_montage(montage, match_case=False) | .../AY2latent_bci/eeg_data.py:1766-1768 |
| the model's positions are ch["loc"][:3] | eeg_data.py:2026 |
| then 100 bins over +-0.12 m ("twelves"), clamped | eeg_data.py:2095 and 389-432; config_infer_fif.yaml:97-98 |

- eeg_data.py sha256 170414f7375a47b83bdc4143a3cf2625ef25af1a0a4226263e1aea884398537f
- pipeline.py sha256 92d782715c13e2332abc83c8a4780deac2bebf4d62dfc00d6e054944b4404a02
- config_infer_fif.yaml sha256 5b7cd9723dc25b09743670ed133ad99d709936e7348d33d6d9ce5d6b007ca4ee

EEGMMIDB files carry no positions, so the fallback applies: **standard_1020**. MNE's set_montage turns the template
into the **head frame** (through its fiducials), and ch["loc"] holds that. Nothing between loc and the bins recentres
or rescales it. Zyphra's README example uses standard_1005; for these 64 electrodes MNE 1.13.2 gives identical
positions under both names, so there is no choice to make.

In this frame 9 of the 64 electrodes (FCz, C1, Cz, C2, CP1, CPz, CP2, Pz, P2) lie above 0.12 m and fall in the last
bin. Zyphra's code does the same (it warns and clamps), so it is kept.

The positions were written before this file, by code/scripts/layout_positions.py with MNE 1.13.2 (the montage data
ships inside MNE; nothing was downloaded). No EEG was read for it. Its output file has sha256
3ac8bc3aad0e0625a83a74d417785acbedf98da40d0adcff42cac757e6f4d679.

## The run

- **Windows:** the 12 already scored: development subjects 1-4 and held-out subjects 102-109, run R04, 30-35 s.
- **Unchanged:** signal and preprocessing, the 16 dropped channels per subject, the initial noise and its seed, fp32 on
  the CPU, 50 steps, the M1 environment (the tt-metal Python environment on the test PC, OMP_NUM_THREADS=8, no
  canonical-capability variables) and nothing else. Only tok_idx x, y, z change. The script asserts this.
- **Spline baselines,** on the same positions, sphere origin as MNE's interpolate_bads fits it (origin="auto"):
  this port's spline.py with 7 Legendre terms, and MNE's own interpolate_bads with its default 50 terms.
- **Control, first:** the S001 window with the idealised sphere must give the M1 number 0.8246 (within 1e-4). If not,
  the run stops and nothing is scored. It repeats a recorded layout and is not a second layout.
- **Script:** code/scripts/layout_check.py. No card.

## Reporting

- Every window: ZUNA, spline 7 and spline 50 NMSE of the dropped channels (also NMSE of the kept channels and PCC in
  the record), beside the old idealised-sphere numbers, which stay the first result (M1 record for subjects 1-4, the
  fp32 column of m3_gate.json for 102-109; the held-out ones were computed in the canonical CPU environment).
- Means over the 8 held-out windows, the 4 development windows and all 12, whichever way they go.
- **Headline, fixed now:** the mean over the 8 held-out windows (S001 and S003 were looked at with another layout in
  M1). "Better than the spline" only if ZUNA's mean is lower than both spline means; "worse" only if higher than both;
  otherwise the pages say it lies between them. The number of windows where ZUNA is lower is given beside it.

## Limits known in advance

A template head, not the subjects' digitised electrodes; 12 five-second windows; one run type (R04); one random set
of dropped channels per subject. This does not reproduce the paper's evaluation, which gives plots only.

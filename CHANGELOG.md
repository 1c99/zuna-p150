# Changelog

All notable changes to zuna-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-30

The v0.1.0 results stand as recorded. The new device results are of 2026-12-28. No new speed claim.

### Changed

- The scripts put the electrodes by default on MNE's `standard_1020` template in the head frame (`--layout template`;
  one checked download of 2,896 bytes, or `--elc PATH`). `--layout idealised` gives the sphere of 0.1.0, and
  `reproduce.sh` uses it, so it still reproduces the v0.1.0 record.

### Added

- A fresh check of the p150a with the template layout on 12 windows seen before, fixed before its runs
  ([docs/PREREG_V020_DEVICE.md](docs/PREREG_V020_DEVICE.md)): PASS, 8 of 8 rows. It is not a held-out gate
  ([docs/M3.md](docs/M3.md)).
- Reference checks (`refcheck.py`) and controls (`code/scripts/v020_controls.py`), with host tests.

### Known

- With the template ZUNA is still worse than the spline on 10 of the 12 windows, on the p150a as on the CPU.

## [0.1.0] - 2026-12-28

The device results are of 2026-12-24. The speed rows were measured on a shared, loaded PC and are not quiet-host
figures.

### Added

- ZUNA1.1 encoder, decoder and 50-step Euler sampler in TTNN on one p150a, profile `accurate`, with a traced sampler.
- fp32 and bf16 CPU reference of the same model, EEG input pipeline and spherical-spline baseline.
- Accuracy check v2 on 8 held-out windows: PASS, 8 of 8 rows.
- `reproduce.sh` and [docs/REPRODUCE.md](docs/REPRODUCE.md): one command re-runs the accuracy check (references,
  p150a run, gate) and compares it with the record; the inputs are checked against pinned sizes and sha256 values.
- [docs/ENGINEERING.md](docs/ENGINEERING.md): what runs where, the accuracy fixes and what did not help.
- The electrode-layout check, fixed beforehand ([docs/PREREG_LAYOUT.md](docs/PREREG_LAYOUT.md)): the 12 scored windows
  with the positions of MNE's `standard_1020` template, fp32 on a CPU.

### Known

- The quality result of the first ZUNA's paper was not reproduced, with the idealised layout or with the template one.
  See [docs/M1.md](docs/M1.md).

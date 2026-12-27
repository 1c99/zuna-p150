# Changelog

All notable changes to zuna-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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

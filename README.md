**Research use only. Not a medical device. Not for diagnosis or treatment.**

**The paper's quality result was not reproduced: with the template electrode positions Zyphra's code uses, ZUNA filled missing EEG channels worse than spherical-spline interpolation (8 held-out windows, mean error 0.46 against 0.42; lower is better).**

# ZUNA1.1 on Tenstorrent p150a

Zyphra's ZUNA1.1 EEG diffusion autoencoder running on one Tenstorrent Blackhole p150a, with an fp32 CPU reference.
An unofficial port, not affiliated with or endorsed by Tenstorrent, Zyphra or PhysioNet.

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/1c99/zuna-p150/actions/workflows/ci.yml/badge.svg)](https://github.com/1c99/zuna-p150/actions/workflows/ci.yml)
[![tt-metal 18b718f8](https://img.shields.io/badge/tt--metal-18b718f8-6f42c1)](https://github.com/tenstorrent/tt-metal/tree/18b718f8cc9c9f15ecec754e28489d1dc915dd81)
[![Status: Runs on p150a](https://img.shields.io/badge/status-Runs%20on%20p150a-green)](#results-on-tenstorrent-p150a)

**Accuracy check v2 (the p150a against fp32 on a CPU, limit fixed before the run): PASS, 8 of 8 rows, `accurate`.** It does not say the reconstructed EEG is good. The fresh check of version 0.2.0, with the template electrode positions, also passed 8 of 8 rows ([Validation](#validation)).

## Paper claim not reproduced

The paper of the first ZUNA ([arXiv:2602.18478](https://arxiv.org/abs/2602.18478)) reports an advantage over spherical-spline interpolation for filling in dropped-out channels, "with the gap widening at higher dropout rates" (its abstract). **Its quality result was not reproduced here.** The paper is about the first ZUNA; this port runs ZUNA1.1.

With the electrode positions Zyphra's code gives a recording that has none (MNE's `standard_1020` template, head frame), in a run fixed in writing beforehand ([docs/PREREG_LAYOUT.md](docs/PREREG_LAYOUT.md)), fp32 on a CPU:

| windows (16 of 64 channels dropped) | ZUNA NMSE | spline NMSE, 7 terms | spline NMSE, 50 terms (MNE's default) | ZUNA lower than both splines |
| --- | --- | --- | --- | --- |
| 8 held-out windows | 0.46 | 0.42 | 0.42 | 2 of 8 |
| 4 development windows | 0.39 | 0.34 | 0.34 | 0 of 4 |
| all 12 | 0.44 | 0.39 | 0.39 | 2 of 12 |

The gap is small next to the spread between windows (mean difference 0.043, standard error 0.037, 8 windows), so this run doesn't show which method is better in general. It also doesn't show the advantage the paper reports.

NMSE is the mean squared error over the mean square of the recording, averaged over windows. Lower is better, and 1.0 is what predicting zero scores.

The first result, with this port's idealised spherical layout, stays on record. The accuracy check and the p150a run use that layout:

| windows, idealised layout | ZUNA NMSE | spline NMSE, 7 terms |
| --- | --- | --- |
| 4 development windows, fp32 CPU | 0.99 | 0.34 |
| 8 held-out windows, fp32 CPU | 1.01 | 0.42 |
| the same 8 windows, p150a | 1.00 | 0.42 |

- The layout made most of the difference for ZUNA: its held-out mean fell from 1.01 to 0.46 with the template, while the spline's stayed at 0.42.
- The template is an average head, not the subjects' digitised electrodes. The table of this layout check is fp32 on a CPU. The p150a ran the template later, in the fresh check of version 0.2.0 ([Validation](#validation)).
- Zyphra's own pipeline was not run, so this is not a verdict on the paper.

Evidence: [docs/M1.md](docs/M1.md), [`m1/`](packaging/evidence/p150/wavefive-r7-9700x/m1/), [`m3/m3_gate.json`](packaging/evidence/p150/wavefive-r7-9700x/m3/m3_gate.json).

## What it does

- Takes 5 s of 64-channel scalp EEG with some channels missing, plus each electrode's position.
- Puts the electrodes by default on MNE's `standard_1020` template in the head frame, the positions Zyphra's code gives a recording without any. The first use downloads one 2,896-byte file, `colin27_1020.elc`, from MNE-Python's GitHub at a pinned commit and checks its sha256; `--elc PATH` takes a local copy instead. The port divides the file's values by 1000 and applies one fixed rotation and shift, MNE's own head transform computed from three fsaverage points ([`v020/head_transform.json`](v020/head_transform.json)); all 64 positions equal the ones MNE gave, in float32. `--layout idealised` gives the sphere of version 0.1.0. `reproduce.sh` uses it, reproduces the v0.1.0 record and needs no such file.
- Generates every channel again, the missing ones included, with ZUNA1.1's 50-step sampler.
- Runs the encoder and the sampler in TTNN on the p150a, or the same model in fp32 or bf16 PyTorch on a CPU.
- Has one precision profile, `accurate`: bf16 weights, fp32 norms and residual stream, and fp32 attention in the decoder layers that need it.
- Ships scripts for one public dataset. No server, Python API or container.

## Results on Tenstorrent p150a

| measurement | accurate | unit |
| --- | --- | --- |
| Encoder call, eager, 64 channels x 5 s (median, N=5) | 142.2 | ms |
| 50-step sampler, traced, no readback (median, N=5) | 6958.5 | ms |
| One sampler step (that median / 50) | 139.2 | ms |

Source: [`m3/m3_device.json`](packaging/evidence/p150/wavefive-r7-9700x/m3/m3_device.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/zuna-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

Measured on 2026-12-24 on one p150a in the test PC (AMD Ryzen 7 9700X, tt-metal `18b718f8`), batch 1, one window, card shared with other jobs. **Measured on a shared, loaded PC; not a quiet-host figure.** No quiet-host re-measure exists. There is no `fast` profile. Status: **Runs on p150a**.

Every speed row and how it was measured: [docs/PERFORMANCE.md](docs/PERFORMANCE.md). Which records hold CPU times: [SPEED.md](packaging/evidence/p150/wavefive-r7-9700x/SPEED.md). What runs where, the fixes and what did not help: [docs/ENGINEERING.md](docs/ENGINEERING.md).

## Quickstart

**Install and run the host tests** (no card, no weights):

```bash
git clone https://github.com/1c99/zuna-p150
cd zuna-p150
pip install -e ".[test]" huggingface_hub
python -m pytest -q -m "not device"
```

**Reproduce the accuracy check with one command.** Download the weights (the command under [Model licence and weights](#model-licence-and-weights)) and the EEGMMIDB 1.0.0 recordings; [docs/REPRODUCE.md](docs/REPRODUCE.md) gives both commands, with the pinned revision and sha256 values. Then, on a PC with a p150a and tt-metal `18b718f8`, in tt-metal's Python environment:

```bash
DATA=/path/to/a/data/folder   # where you put the two downloads
./reproduce.sh --dry-run --weights "$DATA/zuna11" --eegmmidb "$DATA/eegmmidb/files"   # prints every step, runs nothing heavy
./reproduce.sh --weights "$DATA/zuna11" --eegmmidb "$DATA/eegmmidb/files"
```

It checks the input files against their pins, computes the fp32 and bf16 CPU references in the canonical CPU environment, runs the same windows on the card, scores the gate and prints the result next to the recorded one. The CPU references need an AVX2 CPU and torch exactly `2.11.0+cpu`. Steps, requirements and the CPU-only M1 run: [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Validation

**Accuracy check v2: PASS, 8 of 8 rows (`accurate`).** It says how close the p150a is to fp32 on a CPU, not whether the reconstructed EEG is good.

The check ran on 8 windows of 8 subjects (102-109) that development did not use. A row passes when the p150a is at most 1.5 times as far from fp32 as a bf16 CPU run is, plus a small floor. The rule was fixed before any run on the card with the real weights. [docs/GATES.md](docs/GATES.md) is that record as registered, shipped unchanged. The precision profile was chosen on development windows only.

The rows pool all 8 windows. Single windows differ: on one (S109) the card's sample is further from fp32 than bf16 CPU's (NRMSE 0.040 against 0.008), and on another (S105) both are far off (0.111 and 0.167). Every row: [docs/M3.md](docs/M3.md) and [`m3/m3_gate.json`](packaging/evidence/p150/wavefive-r7-9700x/m3/m3_gate.json).

**Fresh check of version 0.2.0, template layout: PASS, 8 of 8 rows** (2026-12-28, same rule, fixed before its runs: [docs/PREREG_V020_DEVICE.md](docs/PREREG_V020_DEVICE.md)). It is not a held-out gate: all 12 windows (4 development, 8 held-out) had been seen before. Dropped-channel NMSE, mean of the 12: p150a 0.437, fp32 CPU 0.436, spline 0.392; the p150a is worse than the spline on 10 of the 12. Details: [docs/M3.md](docs/M3.md#fresh-check-of-version-020-template-layout).

## Limitations

- **Do not use the reconstructed channels.** With the template layout ZUNA was worse than spherical-spline interpolation on 10 of the 12 windows scored here. With the idealised layout of the v0.1.0 accuracy check and p150a run it was worse on all 12, and worse than predicting zero on 5 of the 8 held-out ones.
- Why ZUNA stays behind the spline with the template is not known. The EDF reader and the filtering are this port's own code, not MNE's; the filter follows MNE's default design. The fp32 reference was not compared output for output with Zyphra's code. The 7-term spline (adapted from MNE-Python, BSD-3-Clause, see [NOTICE](NOTICE)) and MNE's 50-term default gave nearly equal means.
- With the template, the p150a ran only the fresh check of version 0.2.0, on windows that had all been seen before. The scripts default to the template; `reproduce.sh` uses the idealised layout of the v0.1.0 record.
- One input shape ran on the p150a: 64 channels x 5 s (2560 tokens). Batch 1, one chip, one profile.
- The scripts read the fixed EEGMMIDB windows of this port. There is no command for your own recording, and the output stays in the model's normalised units, not microvolts.
- Slower than real time: the 50-step sampler alone took 6.96 s for 5 s of EEG (on the shared, loaded PC).
- Research use only. Not a medical device. Reconstructed channels are imputed data, not measurements. The recordings used here may be in ZUNA1.1's training data.

## Citation

ZUNA: C. Warner, J. Mago, JR Huml, M. Osman, B. Millidge, [ZUNA: Flexible EEG Superresolution with Position-Aware Diffusion Autoencoders](https://arxiv.org/abs/2602.18478), arXiv:2602.18478 (2026). The paper is about the first ZUNA; the ZUNA1.1 model card says its own paper is coming.

Data: PhysioNet's [EEG Motor Movement/Imagery Dataset 1.0.0](https://physionet.org/content/eegmmidb/1.0.0/) (`eegmmidb`), under the [Open Data Commons Attribution License v1.0](https://physionet.org/content/eegmmidb/view-license/1.0.0/). PhysioNet asks to cite:

- Schalk, G. (2009). EEG Motor Movement/Imagery Dataset (version 1.0.0). PhysioNet. RRID:SCR_007345. https://doi.org/10.13026/C28G6P
- Schalk, G., McFarland, D.J., Hinterberger, T., Birbaumer, N., Wolpaw, J.R. BCI2000: A General-Purpose Brain-Computer Interface (BCI) System. IEEE Transactions on Biomedical Engineering 51(6):1034-1043, 2004.
- Pollard, T., Moody, B. E., Lehman, L., Gow, B., Fernandes, C., Xie, C., Johnson, A., Mark, R. G., & Heldt, T. (2026). PhysioNet as a global platform for biomedical research. Nature Health. https://doi.org/10.1038/s44360-026-00096-z

## Model licence and weights

The code in this repository is Apache-2.0 ([LICENSE](LICENSE)); parts of `reference.py` follow Meta Lingua and `spline.py` is
adapted from MNE-Python (both BSD 3-Clause); [NOTICE](NOTICE) quotes both licences with the other notices. The weights are not included and are
never redistributed. They are [Zyphra/ZUNA1.1](https://huggingface.co/Zyphra/ZUNA1.1) at commit
`10b9d6c8285ab808685f079f586bdafe3ad2c9a3`, under Apache-2.0, and not gated. Your use of them is governed by its model
card, whose disclaimer limits Zyphra's software and services to research use. Download them, with `DATA` a folder of
your choice (no login is needed):

```bash
hf download Zyphra/ZUNA1.1 config.json model-00001-of-00001.safetensors \
  --revision 10b9d6c8285ab808685f079f586bdafe3ad2c9a3 --local-dir "$DATA/zuna11"
```

Licence check (2026-12-24), on record in
[`m0/licence_check_2026-12-24.json`](packaging/evidence/p150/wavefive-r7-9700x/m0/licence_check_2026-12-24.json):
the model card `README.md` at that commit, git blob `f7c7fcaa2ad0b0ffb8b60a012a0c59c6a61b5b41` (the id in the recorded
file list [`m0/hub_tree_10b9d6c.json`](packaging/evidence/p150/wavefive-r7-9700x/m0/hub_tree_10b9d6c.json)), declares
`license: apache-2.0` and says that ZUNA1.1 is released under the Apache 2.0 licence. The Hugging Face API gave `sha`
`10b9d6c8285ab808685f079f586bdafe3ad2c9a3`, `cardData.license` `apache-2.0` and `gated` `false`. To repeat the check:
[docs/REPRODUCE.md](docs/REPRODUCE.md#checking-the-weights-licence).

The EEG recordings are not included either: PhysioNet `eegmmidb` 1.0.0 is under the Open Data Commons Attribution
License 1.0. See [NOTICE](NOTICE).

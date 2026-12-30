# Reproduce the accuracy check

`reproduce.sh` re-runs the chain behind the published accuracy check (the M3 gate, [GATES.md](GATES.md),
[M3.md](M3.md)) from a git clone of this repository, with one command. It reproduces the v0.1.0 record, so every step runs
the idealised electrode layout (`--layout idealised`); since 0.2.0 the scripts otherwise default to MNE's template. It downloads nothing: the two downloads below
are yours to run, and when the `inputs` step is selected, as it is by default, the script first checks the input files of the selected steps against pinned sizes and sha256 values. Include `inputs` again if files may have changed between two runs.

| step | what runs | where |
| --- | --- | --- |
| `inputs` | size and sha256 of the two weight files and the EEG files against the pins in `code/tt_zuna/repro.py` | CPU |
| `refs` | `code/scripts/m3_refs.py`: fp32 and bf16 CPU outputs of the 8 held-out windows, in the canonical CPU environment (the script sets `ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8`), with `reference_manifest.v2.json` | CPU |
| `device` | `code/scripts/m3_device.py`: the same windows on one p150a, profile `accurate`, traced sampler, then the timing repeats; worker dispatch and a 1.5 GB trace region, as in the recorded run (set by the run's job script and the environment file it sources; neither is in this repository, and the records do not store these settings) | p150a |
| `gate` | `code/scripts/m3_gate.py`: the 8 rows of the gate and the reported values | CPU |
| `compare` | the re-run next to the recorded evidence: how many of the 64 reference tensors are bit-identical, each row's distance, the verdict | CPU |
| `m1` (optional) | `code/scripts/m1_reference.py`: the fp32 run on the 4 development windows, the first row of the README table | CPU |

A re-run is a new measurement. It does not replace the recorded result, which stays first on record, and its timing
rows are not a quiet-host figure unless the PC was quiet.

## Requirements

- A git clone with `code/` unchanged: the scripts record the commit they ran at, and `m3_refs.py` refuses uncommitted
  code.
- `refs`: an x86-64 CPU with AVX2 and torch exactly `2.11.0+cpu`; `m3_refs.py` stops otherwise. tt-metal's Python
  environment at `18b718f8` has that torch.
- `device`: one Tenstorrent Blackhole p150a, tt-metal `18b718f8` built, its Python environment active, `TT_METAL_HOME`
  set to the checkout. The script stops on another tt-metal commit.
- Disk: 1.53 GB of weights, the 2.0 GB EEG archive (or only the 12 files it needs, 31 MB), and the outputs: the 16
  reference files of the record hold 31.5 MB, and the device run adds 8 files.
- Peak memory was not recorded.

## 1. Weights

Zyphra/ZUNA1.1 at commit `10b9d6c8285ab808685f079f586bdafe3ad2c9a3`, Apache-2.0, not gated (no login needed). Two
files are read: `config.json` and `model-00001-of-00001.safetensors`.

```bash
pip install huggingface_hub   # for the `hf` command
DATA=/path/to/a/data/folder
hf download Zyphra/ZUNA1.1 config.json model-00001-of-00001.safetensors \
  --revision 10b9d6c8285ab808685f079f586bdafe3ad2c9a3 --local-dir "$DATA/zuna11"
```

The recorded runs read files fetched on 2026-12-24 with `curl` from the repository's `resolve/main` URLs, which
pointed at that commit then. Their sha256 values are the pins.

## 2. Recordings

PhysioNet EEG Motor Movement/Imagery Dataset 1.0.0 (`eegmmidb`, Open Data Commons Attribution License 1.0; cite it as
the README says). The scripts read run R04 of subjects 1-4 (M1 only) and 102-109.

```bash
(   # a subshell, so that you stay in the clone for the next steps
  mkdir -p "$DATA/eegmmidb" && cd "$DATA/eegmmidb"
  curl -fL -C - -o eegmmidb-1.0.0.zip \
    https://physionet.org/static/published-projects/eegmmidb/eeg-motor-movementimagery-dataset-1.0.0.zip
  curl -fL -o SHA256SUMS.txt https://physionet.org/files/eegmmidb/1.0.0/SHA256SUMS.txt
  unzip -q eegmmidb-1.0.0.zip 'files/S00[1-4]/S00[1-4]R04.edf' 'files/S10[2-9]/S10[2-9]R04.edf'
)
```

This leaves `$DATA/eegmmidb/files/S001/S001R04.edf` and the other 11 files. The two URLs are the ones of the recorded
download (2026-12-24): the archive was 1,997,435,063 bytes and its files matched the dataset's `SHA256SUMS.txt`
(sha256 `7f5d16957d8ee7bce86cc7ccba0e5994f63f33781607eb3f838392d49311a208`). The sha256 of each of the 12 files is
pinned in `code/tt_zuna/repro.py`.

## 3. Dry run

Prints every step's command and checks paths, file sizes, the git state and the tool versions. It reads no large
file, loads no model and opens no device.

```bash
./reproduce.sh --dry-run --weights "$DATA/zuna11" --eegmmidb "$DATA/eegmmidb/files"
```

## 4. Run

All steps at once, on the PC with the card:

```bash
./reproduce.sh --weights "$DATA/zuna11" --eegmmidb "$DATA/eegmmidb/files"
```

Or the CPU references first (no card needed), then the card steps:

```bash
./reproduce.sh --steps inputs,refs --weights "$DATA/zuna11" --eegmmidb "$DATA/eegmmidb/files"
./reproduce.sh --steps device,gate,compare --weights "$DATA/zuna11" --eegmmidb "$DATA/eegmmidb/files"
```

The recorded `refs` step ran from 03:13 to 05:37 on 2026-12-24 (the
[evidence README](../packaging/evidence/p150/wavefive-r7-9700x/README.md); the time of each window is in
`m3/m3_refs.log`), on a shared, loaded PC; not a quiet-host figure. `--resume` lets an interrupted `refs` step
reuse the windows it finished. It does not check where the files in the cache came from, and the manifest names the
commit of the run that writes it: use it only to continue an interrupted run of the same clone, at the same commit and
with the same inputs. The optional M1 run: `./reproduce.sh --steps inputs,m1 ...`; in the record it took
minutes to tens of minutes per window (`m1/m1_reference.log`), also on the shared, loaded PC.

`--out DIR` puts the results elsewhere than `eval/repro/`. So that a re-run can never overwrite the record:
- An empty value, or one with a `..` component, is refused first, as typed.
- Then only two places are accepted: the default `eval/repro/` of this clone (git-ignored, with no symbolic link on
  the way), and a folder that lies in no git work tree (this clone or any other). Paths are resolved by the file
  system (symbolic links included) and folders compared by identity (device and inode), not by how the path is
  spelled.
- Every file a step writes that already exists in that folder must be a regular file with a single link (no symbolic
  link, dangling or not, and no hard link); `cache/` and `dev/` must be plain folders.

The dry run checks all of this, and the run checks it again before each step. A refused `--out` prints a `STOP:` line
and exits 1 before anything is written.

## Output

In `eval/repro/` (or `--out`): `cache/` (the reference and device tensors, `reference_manifest.v2.json`),
`m3_device.json`, `m3_gate.json`, `m1_reference.json` if `m1` ran, one log per step and `reproduce.log`. `compare`
prints the recorded and the new distance of each row and both verdicts. Exit status of `reproduce.sh`: 0 done (or a
clean dry run), 1 a check or step failed (this includes a refused `--out`, and `compare` finding nothing to compare:
a re-run file is missing, or the re-run's files are the record's own), 2 usage (`--out` without a value included),
4 the new verdict differs from the recorded one.

The record: [`m3/m3_gate.json`](../packaging/evidence/p150/wavefive-r7-9700x/m3/m3_gate.json), **PASS, 8 of 8 rows**,
device run at development commit `af8a5a1`, references at `d3f61c5`. A public tree starts with a new history, so these
commit ids do not resolve there.

## Checking the weights licence

The check on record is
[`m0/licence_check_2026-12-24.json`](../packaging/evidence/p150/wavefive-r7-9700x/m0/licence_check_2026-12-24.json):
the card's `license:` line and licence sentence, quoted, and the Hub API's `cardData.license`, `gated` and `sha`,
copied from files saved from the Hub on 2026-12-24. The model card at the pinned commit is the file whose git blob id
the recorded file list holds
([`m0/hub_tree_10b9d6c.json`](../packaging/evidence/p150/wavefive-r7-9700x/m0/hub_tree_10b9d6c.json)):

```bash
hf download Zyphra/ZUNA1.1 README.md --revision 10b9d6c8285ab808685f079f586bdafe3ad2c9a3 --local-dir "$DATA/card"
git hash-object "$DATA/card/README.md"   # f7c7fcaa2ad0b0ffb8b60a012a0c59c6a61b5b41
head -3 "$DATA/card/README.md"           # license: apache-2.0
```

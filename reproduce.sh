#!/usr/bin/env bash
# reproduce.sh: re-run the published accuracy check of this port (the M3 gate, docs/GATES.md) from a git clone:
# fp32 and bf16 CPU references in the canonical CPU environment, the p150a run, the gate, and a comparison with the
# recorded evidence. Requirements, downloads and run times: docs/REPRODUCE.md. The script downloads nothing.
set -euo pipefail

usage() {
  cat <<'EOF'
usage: ./reproduce.sh --weights DIR --eegmmidb DIR [--out DIR] [--steps LIST] [--resume] [--dry-run]

  --weights DIR   folder with config.json and model-00001-of-00001.safetensors of Zyphra/ZUNA1.1 at
                  10b9d6c8285ab808685f079f586bdafe3ad2c9a3 (or set ZUNA_WEIGHTS)
  --eegmmidb DIR  folder with S001/S001R04.edf ... S109/S109R04.edf of PhysioNet eegmmidb 1.0.0 (or ZUNA_EEGMMIDB)
  --out DIR       results and the reference cache (default: eval/repro in this clone). Only the default or a
                  folder in no git work tree is accepted, and no file a step writes there may be a symbolic or hard
                  link (docs/REPRODUCE.md), so that a re-run cannot overwrite a record
  --steps LIST    comma-separated, always run in this order: inputs,m1,refs,device,gate,compare
                  (default: inputs,refs,device,gate,compare; m1 is the optional fp32 run on the development windows)
  --resume        let the refs step reuse reference files already in DIR/cache
  --dry-run       print every step's command and check only what is cheap: paths, file sizes, git state, the
                  Python and torch versions, TT_METAL_HOME. Reads no large file, loads no model, opens no device.

Environment: PYTHON (default: python), TT_METAL_HOME (device step), TT_DISPATCH_CORE_TYPE (default: worker).
Exit: 0 done (or a clean dry run), 1 a check or step failed (a refused --out included), 2 usage, 4 the gate
verdict differs from the record.

The script reproduces the v0.1.0 record, so every step runs the idealised electrode layout, which needs no other file.
EOF
}

WEIGHTS=${ZUNA_WEIGHTS:-}
EEG=${ZUNA_EEGMMIDB:-}
OUT=
OUT_GIVEN=0
STEPS=inputs,refs,device,gate,compare
RESUME=0
DRY=0
while [[ $# -gt 0 ]]; do
  case $1 in
    --weights) WEIGHTS=${2:?}; shift 2;;
    --eegmmidb) EEG=${2:?}; shift 2;;
    --out) [[ $# -ge 2 ]] || { echo "--out needs a value" >&2; usage >&2; exit 2; }; OUT=$2; OUT_GIVEN=1; shift 2;;
    --steps) STEPS=${2:?}; shift 2;;
    --resume) RESUME=1; shift;;
    --dry-run) DRY=1; shift;;
    -h|--help) usage; exit 0;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2;;
  esac
done
[[ -n $WEIGHTS && -n $EEG ]] || { echo "--weights and --eegmmidb are required" >&2; usage >&2; exit 2; }
# The raw --out value, before any normalisation: the system applies a '..' after the link before it, text does not.
if [[ $OUT_GIVEN == 1 ]]; then
  [[ -n $OUT ]] || { echo "STOP: --out is empty"; exit 1; }
  case "/$OUT/" in */../*) echo "STOP: --out $OUT has a '..' component: give the folder without '..'"; exit 1;; esac
fi

ORDER="inputs m1 refs device gate compare"
for s in ${STEPS//,/ }; do
  [[ " $ORDER " == *" $s "* ]] || { echo "unknown step: $s" >&2; exit 2; }
done
want() { [[ ",$STEPS," == *",$1,"* ]]; }

abspath() { case $1 in /*) printf '%s\n' "$1";; *) printf '%s\n' "$PWD/$1";; esac; }
WEIGHTS=$(abspath "$WEIGHTS")
EEG=$(abspath "$EEG")
ROOT=$(cd -P "$(dirname "$0")" && pwd -P)
OUT=$(abspath "${OUT:-$ROOT/eval/repro}")
PY=${PYTHON:-python}
case "$ROOT|$OUT|$WEIGHTS|$EEG|$PY" in
  *[[:space:]]*) echo "paths with spaces are not supported" >&2; exit 2;;
esac
cd "$ROOT"
export PYTHONPATH="$ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
CACHE=$OUT/cache
MODEL=$WEIGHTS/model-00001-of-00001.safetensors
CONFIG=$WEIGHTS/config.json
CANONICAL="ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8"
# The M1, device and gate runs of the record ran outside the canonical environment, with OMP_NUM_THREADS 8, 4 and 4.
PLAIN="-u ATEN_CPU_CAPABILITY -u MKL_CBWR -u ONEDNN_MAX_CPU_ISA -u MKL_NUM_THREADS"
TT_METAL_COMMIT=18b718f8cc9c9f15ecec754e28489d1dc915dd81
subjects=gate
if want m1; then
  subjects=all
  if ! { want refs || want device || want gate; }; then subjects=dev; fi
fi

cmd() {
  case $1 in
    inputs) echo "$PY -m tt_zuna.repro inputs --weights $WEIGHTS --eegmmidb $EEG --subjects $subjects";;
    m1) echo "env $PLAIN OMP_NUM_THREADS=8 ZUNA_EEGMMIDB=$EEG $PY code/scripts/m1_reference.py --weights $MODEL" \
             "--config $CONFIG --layout idealised --cache $OUT/dev --out $OUT/m1_reference.json";;
    refs) echo "env $CANONICAL ZUNA_EEGMMIDB=$EEG $PY code/scripts/m3_refs.py --weights $MODEL --config $CONFIG" \
               "--root $CACHE --layout idealised";;
    device) echo "env $PLAIN OMP_NUM_THREADS=4 TT_DISPATCH_CORE_TYPE=${TT_DISPATCH_CORE_TYPE:-worker}" \
                 "TT_LOGGER_LEVEL=${TT_LOGGER_LEVEL:-error} LOGURU_LEVEL=${LOGURU_LEVEL:-WARNING} ZUNA_EEGMMIDB=$EEG" \
                 "$PY code/scripts/m3_device.py --weights $MODEL --config $CONFIG --root $CACHE" \
                 "--layout idealised --trace-region 1500000000 --out $OUT/m3_device.json";;
    gate) echo "env $PLAIN OMP_NUM_THREADS=4 ZUNA_EEGMMIDB=$EEG $PY code/scripts/m3_gate.py --root $CACHE" \
               "--layout idealised --out $OUT/m3_gate.json";;
    compare) echo "$PY -m tt_zuna.repro compare --out $OUT";;
  esac
}

stops=0
stop() { echo "STOP: $*"; stops=$((stops + 1)); }
note() { echo "note: $*"; }

if [[ $DRY == 1 ]]; then echo "== reproduce.sh, dry run: the commands below are printed, not run"
else echo "== reproduce.sh"; fi
echo "clone: $ROOT"
if commit=$(git rev-parse HEAD 2>/dev/null); then
  echo "commit: $commit"
  if [[ -n $(git status --porcelain code) ]] && { want m1 || want refs || want device; }; then
    msg="code/ has uncommitted changes: m3_refs.py refuses them, and the record names a clean commit"
    if [[ $DRY == 1 ]]; then note "$msg"; else stop "$msg"; fi
  fi
else
  stop "not a git clone: the scripts record the commit they ran at"
fi
echo "out: $OUT"
if ! msg=$("$PY" -m tt_zuna.repro check-out --out "$OUT" 2>&1); then stop "${msg:-cannot check --out $OUT}"; fi
echo "python: $(command -v "$PY" || echo "$PY not found")"
if want m1 || want refs; then
  tv=$("$PY" -c 'import torch; print(torch.__version__)' 2>/dev/null || echo none)
  echo "torch: $tv"
  if want refs && [[ $tv != 2.11.0+cpu ]]; then stop "the refs step needs torch 2.11.0+cpu (m3_refs.py checks it)"; fi
fi
if want device; then
  if [[ -z ${TT_METAL_HOME:-} || ! -d ${TT_METAL_HOME:-/nonexistent} ]]; then
    stop "the device step needs TT_METAL_HOME: a tt-metal checkout at ${TT_METAL_COMMIT:0:8}, its Python environment active"
  elif mc=$(git -C "$TT_METAL_HOME" rev-parse HEAD 2>/dev/null); then
    echo "tt-metal: $mc"
    [[ $mc == "$TT_METAL_COMMIT" ]] || stop "tt-metal is at ${mc:0:8}; the record ran at ${TT_METAL_COMMIT:0:8}"
  else
    note "cannot read the tt-metal commit of $TT_METAL_HOME; the record ran at ${TT_METAL_COMMIT:0:8}"
  fi
fi
if want refs && [[ $RESUME == 0 ]] && compgen -G "$CACHE/*.pt" > /dev/null; then
  stop "$CACHE already holds reference files: pass --resume to reuse them, or a new --out"
fi
if [[ $DRY == 0 ]] && ! want refs && { want device || want gate; }; then
  n=$( (compgen -G "$CACHE/S1[0-9][0-9]R04?30s.fp32.pt" || true) | wc -l | tr -d ' ')
  [[ $n == 8 ]] || stop "$CACHE holds $n of the 8 fp32 references; run the refs step first"
fi

if [[ $DRY == 1 ]]; then
  for s in $ORDER; do if want "$s"; then echo "[$s] $(cmd "$s")"; fi; done
  if want inputs; then
    echo "-- input files, sizes only (the real run also checks every sha256):"
    set -f  # the commands are split into words; no word is a pattern
    $(cmd inputs) --sizes-only || stop "input files missing or of the wrong size"
    set +f
  fi
  echo "dry run: $stops problem(s) that would stop the real run"
  exit $((stops > 0))
fi

[[ $stops == 0 ]] || { echo "$stops problem(s); nothing run" >&2; exit 1; }
mkdir -p "$OUT"
for s in $ORDER; do
  want "$s" || continue
  # Again before each step: a link planted in OUT since the preflight would let the step write through it.
  if ! msg=$("$PY" -m tt_zuna.repro check-out --out "$OUT" 2>&1); then echo "STOP before [$s]: $msg" >&2; exit 1; fi
  echo "== [$s] $(date '+%F %T') $(cmd "$s")" | tee -a "$OUT/reproduce.log"
  set +e -f
  $(cmd "$s") 2>&1 | tee "$OUT/$s.log"
  rc=${PIPESTATUS[0]}
  set -e +f
  echo "== [$s] $(date '+%F %T') rc=$rc" | tee -a "$OUT/reproduce.log"
  if [[ $rc != 0 ]]; then
    if [[ $s == compare && $rc == 4 ]]; then echo "the gate verdict differs from the record" >&2; exit 4; fi
    exit 1
  fi
done
echo "done: $OUT"

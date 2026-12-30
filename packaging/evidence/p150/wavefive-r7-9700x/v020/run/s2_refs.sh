#!/usr/bin/env bash
# fp32 and bf16 references. Argument 1: the first run; 2: the one restart after the step was killed.
# Start: setsid nohup bash ~/jobs/zuna-v020/s2_refs.sh 1 > ~/jobs/zuna-v020/s2_outer.a1.log 2>&1 < /dev/null &
# It waits for ~/.ram.lock and is not requeued. A second kill is reported to the person responsible for the check.
# The restart (argument 2) moves half pairs, pairs that torch cannot load and a reference manifest that cannot be read
# (a cut-off write) to ~/jobs/zuna-v020/faulted-refs-2/. It deletes nothing. The rerun names all 12 subjects, so the
# manifest it writes is complete again.
set -eo pipefail
set -o noclobber
. "$(dirname "$0")/env.sh"
set -u
n=${1:-}
case $n in 1 | 2) ;; *) echo "usage: s2_refs.sh 1|2"; exit 2 ;; esac
cd $SRC
log=$EV/v020_refs.a$n.log
fresh $log $EV/v020_refcheck.a$n.txt $EV/v020_manifest.sha256 $EV/reference_manifest.v2.json
grep -qE '^ "both_controls_passed": true,?$' $EV/v020_controls.json || { echo "STOP: the controls did not both pass"; exit 4; }
disk_ok || { echo "STOP: disk: $(df -P / | tail -n 1)"; exit 4; }
if [ $n = 1 ]; then
  fresh $R
else
  [ -e $EV/v020_refs.a1.log ] || { echo "STOP: no first run to restart"; exit 4; }
  python -c 'import torch; from tt_zuna import refcheck'  # an environment that cannot load must move nothing
  mkdir $J/faulted-refs-2
  shopt -s nullglob
  loads() { python -c 'import sys, torch; torch.load(sys.argv[1])' "$1" > /dev/null 2>&1; }
  for s in "${SUBJ[@]}"; do
    key=$(printf 'S%03dR04@30s' $s)
    f32=$R/$key.fp32.pt; f16=$R/$key.bf16.pt
    if [ ! -e $f32 ] && [ ! -e $f16 ]; then continue; fi
    if [ -e $f32 ] && [ -e $f16 ] && loads $f32 && loads $f16; then continue; fi
    for p in $f32 $f16; do if [ -e $p ]; then mv -n -- $p $J/faulted-refs-2/; fi; done
  done
  m=$R/reference_manifest.v2.json
  if [ -e $m ] && ! python -c 'import sys; from tt_zuna import refcheck; sys.exit(refcheck.load(sys.argv[1])[0] is None)' $R; then
    mv -n -- $m $J/faulted-refs-2/
  fi
fi
: > $log
rc=0
flock ~/.ram.lock systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 \
  env "${CANON[@]}" nice -n 10 /usr/bin/time -v timeout -k 60 36000 python code/scripts/m3_refs.py \
  --weights $W/model-00001-of-00001.safetensors --config $W/config.json --layout template --elc $ELC \
  --subjects "${SUBJ[@]}" --root $R >> $log 2>&1 || rc=$?
echo "RC=$rc $(date '+%F %T %Z')" >> $log
[ $rc = 0 ] || { echo "STOP: references, rc $rc"; exit 6; }
python -m tt_zuna.refcheck --root $R --layout template --elc $ELC --subjects "${SUBJ[@]}" --exact > $EV/v020_refcheck.a$n.txt
sha256sum $R/reference_manifest.v2.json > $EV/v020_manifest.sha256
cp -n $R/reference_manifest.v2.json $EV/
echo "references done: $(cat $EV/v020_manifest.sha256)"

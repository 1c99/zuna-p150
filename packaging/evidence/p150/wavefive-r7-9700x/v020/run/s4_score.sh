#!/usr/bin/env bash
# Score the check. Start: bash ~/jobs/zuna-v020/s4_score.sh
# Complete run: the v2 verdict. Any other end: "stopped, incomplete", with the rows of the windows that were measured.
# Exit 5: a retry is still due (run s3_device.sh 2 first).
set -eo pipefail
set -o noclobber
. "$(dirname "$0")/env.sh"
set -u
cd $SRC
fresh $EV/v020_gate.json $EV/v020_gate_heldout8.json $EV/v020_gate_dev4.json $EV/v020_gate_attempt1.json \
  $EV/v020_refcheck.score.txt $EV/v020_score_state.txt
if [ -e $EV/v020_manifest.sha256 ]; then sha256sum -c $EV/v020_manifest.sha256; fi   # a changed manifest: nothing is scored
last=1; if [ -e $EV/v020_device.a2.log ]; then last=2; fi
rcl=
if [ -e $EV/v020_device.a$last.log ]; then rcl=$(sed -n 's/^RC=\([0-9][0-9]*\) .*/\1/p' $EV/v020_device.a$last.log | tail -n 1); fi
shopt -s nullglob
dev=($R/*.device.pt)
if [ ! -e $EV/v020_device.a1.log ]; then state=stopped   # stopped before any output
elif [ "$rcl" = 0 ] && [ ${#dev[@]} = 12 ]; then state=complete
elif [ $last = 1 ] && [ "$rcl" != 0 ] && ! grep -qs '^STOPPED, incomplete' $EV/v020_device_decision.txt \
    && { [ -z "$rcl" ] || fault $rcl 1; }; then echo "retry due: run s3_device.sh 2 first"; exit 5
else state=stopped; fi
echo "state=$state last_attempt=$last rc=$rcl device_files=${#dev[@]} $(date '+%F %T %Z')" > $EV/v020_score_state.txt
rc=0
python -m tt_zuna.refcheck --root $R --layout template --elc $ELC --subjects "${SUBJ[@]}" --exact > $EV/v020_refcheck.score.txt 2>&1 || rc=$?
echo "RC=$rc" >> $EV/v020_refcheck.score.txt
G=(env "${PLAIN[@]}" python code/scripts/m3_gate.py --layout template --elc $ELC --root $R)
if [ $state = stopped ]; then G+=(--stopped); fi
"${G[@]}" --subjects "${SUBJ[@]}" --out $EV/v020_gate.json
"${G[@]}" --subjects 102 103 104 105 106 107 108 109 --out $EV/v020_gate_heldout8.json
"${G[@]}" --subjects 1 2 3 4 --out $EV/v020_gate_dev4.json
if [ $state = stopped ] && [ -d $J/faulted-1 ]; then   # attempt 1's kept files, a pool of their own
  if [ -s $EV/faulted-1.sha256 ]; then (cd $J/faulted-1 && sha256sum -c $SRC/$EV/faulted-1.sha256); fi   # an empty list is valid
  "${G[@]}" --device-dir $J/faulted-1 --subjects "${SUBJ[@]}" --out $EV/v020_gate_attempt1.json
fi
cat $EV/v020_score_state.txt

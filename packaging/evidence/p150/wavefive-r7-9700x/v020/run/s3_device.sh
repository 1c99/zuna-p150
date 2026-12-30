#!/usr/bin/env bash
# The device run, with one reset and one retry after a card fault. Everything runs inside ONE hold of the card lock:
# setsid nohup bash -c 'flock -n -E 75 ~/.p150.lock bash ~/jobs/zuna-v020/s3_device.sh 1; echo OUTER_RC=$?' > ~/jobs/zuna-v020/s3_outer.$(date +%H%M%S).log 2>&1 < /dev/null &
# OUTER_RC=75: the card was busy and nothing ran. Argument 2 only after this script died during attempt 1.
# Exit: 0 done, 3 output exists, 4 refusal (no retry), 6 stopped, incomplete, 7 nothing to retry.
set -eo pipefail
set -o noclobber
. "$(dirname "$0")/env.sh"
set -u
n=${1:-}
case $n in 1 | 2) ;; *) echo "usage: s3_device.sh 1|2"; exit 2 ;; esac
cd $SRC
DEC=$EV/v020_device_decision.txt
decide() { echo "$* $(date '+%F %T %Z')" | tee -a $DEC; }
refuse() { decide "STOP: $*"; exit 4; }
stopped() { decide "STOPPED, incomplete: $*"; exit 6; }

attempt() {   # $1 = attempt number
  local log=$EV/v020_device.a$1.log rc=0
  : > $log || return 1
  { cat /proc/loadavg; if flock -n ~/.ram.lock true; then echo "ram.lock free"; else echo "ram.lock held"; fi; } > $EV/v020_device_load.a$1.txt
  nice -n 10 /usr/bin/time -v timeout -k 60 5400 env "${PLAIN[@]}" python code/scripts/m3_device.py \
    --weights $W/model-00001-of-00001.safetensors --config $W/config.json --layout template --elc $ELC \
    --subjects "${SUBJ[@]}" --root $R --trace-region 1500000000 --out $EV/v020_device.a$1.json \
    >> $log 2>&1 || rc=$?
  echo "RC=$rc $(date '+%F %T %Z')" >> $log
  return $rc
}
keep() {   # move attempt 1's device files aside, kept, and list their sha256 by name (safe to run twice)
  mkdir -p $J/faulted-1
  shopt -s nullglob
  local f
  for f in $R/*.device.pt; do mv -n -- "$f" $J/faulted-1/; done
  (cd $J/faulted-1; for f in *; do sha256sum -- "$f"; done) >| $EV/faulted-1.sha256
}
reset_once() {   # one reset in the whole check; one that failed or did not finish stops it
  if [ -e $EV/v020_reset.a1.log ]; then
    grep -q '^reset done' $DEC 2>/dev/null || stopped "the reset did not finish"
    return 0
  fi
  local rc=0
  timeout -k 30 300 nice -n 10 tt-smi -r 0 > $EV/v020_reset.a1.log 2>&1 || rc=$?
  [ $rc = 0 ] || stopped "the reset failed, rc $rc"
  decide "reset done"
}

[ "$(git -C ~/tt-metal rev-parse HEAD)" = $TTM ] || refuse "tt-metal is not at $TTM"
sha256sum -c $EV/v020_manifest.sha256 || refuse "the reference manifest is missing or changed"
disk_ok || refuse "disk: $(df -P / | tail -n 1)"
if [ $n = 1 ]; then
  fresh $EV/v020_device.a1.log $EV/v020_device.a1.json $EV/v020_device_load.a1.txt
  rc=0; attempt 1 || rc=$?
  if [ $rc = 0 ]; then decide "OK: attempt 1 rc 0"; exit 0; fi
  fault $rc 1 || { decide "STOP: refusal, rc $rc, no retry"; exit 4; }
  decide "FAULT: attempt 1 rc $rc, one reset and one retry"
else
  [ -e $EV/v020_device.a1.log ] || { echo "STOP: no attempt 1"; exit 4; }
  rc1=$(sed -n 's/^RC=\([0-9][0-9]*\) .*/\1/p' $EV/v020_device.a1.log | tail -n 1)
  if [ "$rc1" = 0 ]; then echo "attempt 1 ended with RC=0, nothing to retry"; exit 7; fi
  if [ -n "$rc1" ]; then fault $rc1 1 || { decide "STOP: refusal, rc $rc1, no retry"; exit 4; }; fi
  decide "FAULT: attempt 1 rc ${rc1:-none (the script died)}, one reset and one retry"
fi
fresh $EV/v020_device.a2.log $EV/v020_device.a2.json $EV/v020_device_load.a2.txt
keep
reset_once
rc=0; attempt 2 || rc=$?
[ $rc = 0 ] || stopped "attempt 2 rc $rc"
decide "OK: attempt 2 rc 0"

#!/usr/bin/env bash
# Prepare the clone of the C2 commit from the bundle. Start: bash ~/jobs/zuna-v020/s0_prepare.sh
set -eo pipefail
set -o noclobber
. "$(dirname "$0")/env.sh"
set -u
stop() { echo "STOP: $*"; exit 4; }
fresh $SRC
git clone -q $J/zuna-v020.bundle $SRC
git -C $SRC checkout -q $C2
[ "$(git -C $SRC rev-parse HEAD)" = $C2 ] || stop "HEAD is not $C2"
[ -z "$(git -C $SRC status --porcelain)" ] || stop "the clone is not clean"
[ "$(git -C ~/tt-metal rev-parse HEAD)" = $TTM ] || stop "tt-metal is not at $TTM"
[ "$(sha256sum < $ELC | cut -d' ' -f1)" = $ELC_SHA ] || stop "$ELC does not have sha256 $ELC_SHA"
[ -x /usr/bin/time ] || stop "no /usr/bin/time"
for c in systemd-run flock tt-smi; do command -v $c > /dev/null || stop "no $c"; done
disk_ok || stop "disk: $(df -P / | tail -n 1)"
fresh $SRC/$R
mkdir -p $SRC/$EV
echo "$C2 $TTM"
df -h /

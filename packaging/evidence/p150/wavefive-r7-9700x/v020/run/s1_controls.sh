#!/usr/bin/env bash
# Inputs and the two controls, before any reference. Start: bash ~/jobs/zuna-v020/s1_controls.sh
set -eo pipefail
set -o noclobber
. "$(dirname "$0")/env.sh"
set -u
cd $SRC
fresh $EV/v020_inputs.log $EV/v020_controls.json
python -m tt_zuna.repro inputs --weights $W --eegmmidb $ZUNA_EEGMMIDB --subjects all > $EV/v020_inputs.log 2>&1
python code/scripts/v020_controls.py --elc $ELC --positions ~/data/zuna-p150/layout/standard_1020.json --out $EV/v020_controls.json

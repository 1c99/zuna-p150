# Sourced by s0-s4 (docs/PREREG_V020_DEVICE.md). The test PC's tt-metal environment and the run's names.
source ~/tt-metal/python_env/bin/activate
export TT_METAL_HOME=~/tt-metal TT_LOGGER_LEVEL=error LOGURU_LEVEL=WARNING TT_DISPATCH_CORE_TYPE=worker
J=~/jobs/zuna-v020; SRC=$J/src; C2=9c2be8df8dc014bcc17d16d4b1660c6eb9163a40; TTM=18b718f8cc9c9f15ecec754e28489d1dc915dd81
W=~/data/zuna-p150/raw/zuna11; R=eval/cache/v020; EV=packaging/evidence/p150/wavefive-r7-9700x/v020
SUBJ=(1 2 3 4 102 103 104 105 106 107 108 109)
CANON=(ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8)
PLAIN=(-u ATEN_CPU_CAPABILITY -u MKL_CBWR -u ONEDNN_MAX_CPU_ISA -u MKL_NUM_THREADS OMP_NUM_THREADS=4)
export PYTHONPATH=$SRC/code ZUNA_EEGMMIDB=~/data/zuna-p150/eegmmidb
ELC=~/jobs/zuna-mne/venv/lib/python3.12/site-packages/mne/channels/data/montages/colin27_1020.elc
ELC_SHA=9936aa407862cc85f060e9f0c741f01cfbbd7e9ff5c75541a0622d1cb0b4d97e
# $1 exit code, $2 attempt: a card fault is a timeout, a signal, or a non-zero code with a traceback or a NOC hang.
fault() { [ "$1" -eq 124 ] || [ "$1" -gt 128 ] || grep -qE 'Traceback|NOC0 is hung' $EV/v020_device.a$2.log; }
# Disk rail: below 95 % used and at least 60 GiB free.
disk_ok() { df -P -k / | awk 'NR == 2 { u = $5; sub("%", "", u); ok = (u + 0 < 95 && $4 + 0 >= 60 * 1024 * 1024) } END { exit !ok }'; }
# The evidence is committed, so no home path may stay in a log: on exit the home folder is written as ~.
scrub() { if [ -d $SRC/$EV ]; then find $SRC/$EV -type f \( -name '*.log' -o -name '*.txt' \) -exec sed -i "s|$HOME|~|g" {} +; fi; }
trap scrub EXIT
# Refuse to start when an output of this step exists.
fresh() { local f; for f in "$@"; do if [ -e "$f" ]; then echo "STOP: $f exists"; exit 3; fi; done; }

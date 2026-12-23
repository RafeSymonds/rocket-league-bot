#!/usr/bin/env bash
# Repeated fresh launches with corruption checks. soak.sh <launches> <seconds> [train.py args]
cd "$(dirname "$0")"; n=$1; s=$2; shift 2
for i in $(seq $n); do rm -rf runs/soak; timeout -s TERM -k 8 $s ../env/bin/python -B train.py --run soak --arenas 256 --verify "$@" > /tmp/soak$i.txt 2>&1; echo "launch $i exit $? verified iterations $(grep -c "^verify" /tmp/soak$i.txt) with problems $(grep "^verify" /tmp/soak$i.txt | grep -vc "bad 0 | corrupted obs rows 0 | corrupted actions 0 | wrong logp 0 | nonfinite {.obs.: 0, .reward.: 0, .logp.: 0}") | $(grep -v "^verify" /tmp/soak$i.txt | tail -1 | cut -c1-220)"; done

#!/usr/bin/env bash
# Keeps a training run going: restarts from the last checkpoint after a hang (75), bad numbers (76) or a crash.
#   tmux new -d -s botboi "./run.sh fast1 --main-at 1e9"        stop cleanly: touch runs/fast1/STOP
cd "$(dirname "$0")"; run=$1; shift; mkdir -p runs/$run; log=runs/$run/train.log; fails=0
export OMP_WAIT_POLICY=${OMP_WAIT_POLICY:-active} PYTHONDONTWRITEBYTECODE=1
while true; do
  # a shutdown can land between saves: use the older one if the newest is missing or unreadable, never start over
  if [ -s runs/$run/checkpoint_prev.pt ] && ! unzip -tqq runs/$run/checkpoint.pt >/dev/null 2>&1; then cp runs/$run/checkpoint_prev.pt runs/$run/checkpoint.pt; echo "newest save was unusable, using the older one" >> "$log"; fi
  start=$(date +%s); ../env/bin/python train.py --run "$run" "$@" >> "$log" 2>&1; code=$?
  [ $code = 0 ] && exit 0
  [ $(( $(date +%s) - start )) -gt 900 ] && fails=0; fails=$((fails + 1))
  echo "$(date '+%F %T') trainer exited with $code, failure $fails in a row" >> "$log"
  [ $fails -ge 6 ] && { echo "giving up after 6 quick failures" >> "$log"; exit 1; }
  sleep 10
done

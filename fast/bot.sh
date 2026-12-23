#!/usr/bin/env bash
# The training run as a background job of the desktop's GPU launcher (~/bin/gpu, not in this repo), at the lowest
# CPU priority. Low priority only counts inside WSL,
# so it also uses fewer threads and doesn't spin while waiting, to leave cores for Windows games.
#   tmux new -d -s botboi ./bot.sh          stop for good: touch runs/fast1/STOP          threads: THREADS=7 ./bot.sh
cd "$(dirname "$0")"; mkdir -p runs/fast1; export OMP_WAIT_POLICY=${OMP_WAIT_POLICY:-passive}
nice -n 19 ~/bin/gpu bg --mem 2400 --name bot-training --stop "$PWD/runs/fast1/STOP" -- ./run.sh fast1 --arenas 256 --amp --threads "${THREADS:-5}" --main-at 500e6 --rivals ../runs/botboi/policies/100003940.pt \
  2>&1 | while IFS= read -r l; do echo "$(date '+%F %T') $l"; done | tee -a runs/fast1/launcher.log

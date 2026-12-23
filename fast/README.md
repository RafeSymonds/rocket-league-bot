# fast: a faster 1v1 trainer

Self-play PPO on a batched C++ environment (RocketSim called through ctypes). On the desktop it runs at about 85-99k
decisions/s, against about 15k for `bin/train`. It trains 1v1 only. Observations, actions, rewards and episode starts
follow `botboi/`, and policies are saved in the same format, so `bin/eval` and `bin/export` load them.

```bash
./build.sh                                     # once, and after changing engine.cpp. Needs cmake and g++, downloads RocketSim
./run.sh fast1 --arenas 256 --amp --main-at 500e6 --rivals ../runs/botboi/policies/100003940.pt     # start or resume
touch runs/fast1/STOP                          # save and stop
../env/bin/python match.py A.pt B.pt           # play two policies against each other
```

`bot.sh` starts the same run through the desktop's shared GPU launcher. The full state is saved every 2 minutes. Every
100M decisions it keeps a policy in `runs/<run>/policies/` and plays it against the rivals and older versions.

## Results so far

Run `fast1`, stopped on 2026-12-22 at 302.5M decisions, all with the `early` rewards. 256 games per match:

| Version | Opponent | Wins | Losses | Draws | Score |
|---|---|---|---|---|---|
| 100M | `bin/train` run at 100M | 96 | 118 | 42 | 45.7% |
| 200M | `bin/train` run at 100M | 104 | 80 | 72 | 54.7% |
| 200M | fast1 at 100M | 125 | 55 | 76 | 63.7% |
| 300M | `bin/train` run at 100M | 111 | 64 | 81 | 59.2% |
| 300M | fast1 at 200M | 74 | 70 | 112 | 50.8% |

The 95% margin is about 6 points either way, so 300M is not measurably better than 200M head to head. The next planned
step was the switch to the `main` rewards at 500M. `results/` has the match and training metrics. The checkpoint and
policies are not in git. They are on the desktop in `~/games/botboi-fast/runs/fast1`, the folder the run was made in.

## Checks

- `test_parity.py` plays the same starts and actions in `botboi`'s environment and in this engine.
- `test_finite.py` looks for invalid numbers in random play, on the CPU.
- `soak.sh <launches> <seconds>` launches the trainer repeatedly and checks GPU copies and results against the CPU.

`patches/` fixes uninitialised memory in RocketSim. The first ball bounce in a fresh arena could make the ball's position
NaN, which crashed 2 of 5 trainer launches and hit 70 of 752 fresh arenas. After the fix it was 0 of 1,051 arenas.

The run used Python 3.12 with PyTorch 2.16.0+cu132 from its own environment. `bin/setup` installs a different PyTorch
version, and training with `--amp` has not been tested on that one.

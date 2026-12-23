"""Runs the same starts and random actions through BotBoi's own environment and the fast engine."""
import math, random, sys, numpy as np
from engine import Engine, OBS
from botboi.config import PHASES, EnvConfig
from botboi.env import build_env
rng = np.random.default_rng(0); random.seed(0); np.random.seed(0)
names = ["ball"]*9+["pads"]*34+["self pos"]*3+["self fwd"]*3+["self up"]*3+["self vel"]*3+["self ang"]*3+["boost","ground","has_flip","demo","boosting","supersonic"]+["hold_jump","handbrake","has_jumped","jumping","flipped","flipping","dbl_jump","can_flip","flip_window"]+["ball local"]*6+["ally"]*28+["enemy1"]*28+["enemy2"]*28
for phase in ("early", "main"):
    env = build_env(EnvConfig(phase=phase, team_size_weights={1: 1.0}, kickoff_prob=0.3))
    e = Engine(PHASES[phase]["rewards"], groups=1, per=1, threads=1); E = 40; T = 60
    ob = np.zeros((2, OBS), np.float32); rw = np.zeros(2, np.float32); fin = np.zeros((2, OBS), np.float32); dn = np.zeros(1, np.uint8)
    err = np.zeros((E, T, OBS)); rerr = np.full((E, T), np.nan); n = 0; goals = [0, 0]; first = 0
    err[:] = np.nan; rs = [[], []]
    for ep in range(E):
        o = env.reset(); s = env.state; ids = sorted(s.cars, key=lambda a: s.cars[a].team_num); cars = []
        for a in ids:
            c = s.cars[a]; v = c.physics.linear_velocity; cars.append([*c.physics.position[:2], c.physics.yaw, float(np.hypot(v[0], v[1])), c.boost_amount])
        e.set_state(0, [*s.ball.position, *s.ball.linear_velocity], cars); e.obs(0, ob); first = max(first, max(np.abs(ob[k]-o[a]).max() for k, a in enumerate(ids)))
        act = rng.integers(90, size=2)
        for t in range(T):
            if t % 6 == 0: act = rng.integers(90, size=2)      # hold actions so cars get somewhere
            o, r, te, tr = env.step({a: np.array([act[k]]) for k, a in enumerate(ids)})
            e.begin(0, act.astype(np.int32), ob, rw, fin, dn); e.wait(); done = any(te.values()) or any(tr.values())
            mine = fin if dn[0] else ob
            err[ep, t] = np.max([np.abs(mine[k]-o[a]) for k, a in enumerate(ids)], 0); rerr[ep, t] = max(abs(rw[k]-r[a]) for k, a in enumerate(ids))
            rs[0].append(r[ids[0]]); rs[1].append(rw[0])
            if done or dn[0]: goals[0] += any(te.values()); goals[1] += dn[0] == 1; break
    print(f"[{phase}] start-state max error {first:.4f}")
    for a, b in ((0, 1), (1, 5), (5, 15), (15, 60)): 
        x = err[:, a:b]; print(f"  steps {a+1}-{b}: obs mean abs error {np.nanmean(x):.5f}, share of values off by >0.05: {np.nanmean(x[~np.isnan(x)] > .05):.4%}; reward error median {np.nanmedian(rerr[:, a:b]):.5f} p95 {np.nanpercentile(rerr[:, a:b], 95):.4f}")
    per = np.nanmean(err[:, :5], (0, 1)); worst = np.argsort(per)[::-1][:6]; print("  worst fields in the first 5 steps:", [(names[i], i, round(per[i], 4)) for i in worst]); print("  goals", goals, "corr of rewards", np.corrcoef(rs[0], rs[1])[0, 1].round(4)); e.close()

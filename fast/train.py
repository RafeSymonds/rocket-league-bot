#!/usr/bin/env python3
"""Fast 1v1 self-play PPO for BotBoi.

  python train.py --run fast1                     # start or resume
  python train.py --run fast1 --phase main        # switch rewards and keep going
  touch runs/fast1/STOP                           # save and stop cleanly

Policies are saved in BotBoi's own format, so its eval, export and RLBot
runtime load them unchanged.
"""
import argparse, csv, os, random, signal, threading, time
from pathlib import Path
import numpy as np, torch
from torch import nn
from engine import Engine, OBS, ROOT
from botboi.checkpoints import policy_meta
from botboi.config import PHASES
from botboi.model import Policy
from match import load, play, summary

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--run", required=True); p.add_argument("--phase", choices=sorted(PHASES)); p.add_argument("--arenas", type=int, default=192, help="per group, two groups")
p.add_argument("--threads", type=int, default=7); p.add_argument("--horizon", type=int, default=256); p.add_argument("--epochs", type=int, default=2); p.add_argument("--minibatch", type=int, default=49152)
p.add_argument("--lr", type=float, default=2e-4); p.add_argument("--ent", type=float, default=0.01); p.add_argument("--layers", default="1024,1024,512"); p.add_argument("--critic", default="1024,1024,512")
p.add_argument("--old", type=float, default=0.2, help="share of games played against an older version"); p.add_argument("--snapshot", type=float, default=100e6); p.add_argument("--steps", type=float, default=1e12); p.add_argument("--main-at", type=float, default=0, help="switch from the early to the main rewards at this step count (0 = never)")
p.add_argument("--rivals", default="", help="comma-separated policy files to play at every snapshot"); p.add_argument("--amp", action="store_true", help="16-bit PPO updates")
p.add_argument("--verify", action="store_true", help="check every GPU copy and result against the CPU, to find corruption"); p.add_argument("--init", help="start from a BotBoi policy file (critic starts fresh)")
a = p.parse_args()
run = ROOT / "runs" / a.run; (run / "policies").mkdir(parents=True, exist_ok=True); ckpt = run / "checkpoint.pt"
dev = "cuda"; torch.backends.cuda.matmul.allow_tf32 = True
G, M, T = 2, a.arenas, a.horizon; N = 2 * M                                   # N cars per group
state = torch.load(ckpt, map_location=dev, weights_only=True) if ckpt.exists() else None
phase = a.phase or (state["phase"] if state else "early"); cfg = PHASES[phase]; gamma, lam = cfg["gamma"], 0.95
if state: actor = Policy.from_actor_state_dict(state["actor"])
elif a.init: actor = Policy.load(a.init)[0]
else:
    actor = Policy(OBS, 90, [int(x) for x in a.layers.split(",")]); nn.init.orthogonal_(actor.model[-1].weight, 0.01); nn.init.zeros_(actor.model[-1].bias)
actor = actor.to(dev).train(); critic = Policy(OBS, 1, [int(x) for x in a.critic.split(",")]).to(dev)
oa = torch.optim.Adam(actor.parameters(), a.lr, eps=1e-5, fused=True); oc = torch.optim.Adam(critic.parameters(), a.lr, eps=1e-5, fused=True)
steps, ret_std, next_snap = 0, 1.0, a.snapshot
if state:
    critic.load_state_dict(state["critic"]); oa.load_state_dict(state["oa"]); oc.load_state_dict(state["oc"]); steps, ret_std = state["steps"], state["ret_std"]
    next_snap = (steps // a.snapshot + 1) * a.snapshot
    print(f"resumed at {steps:,} steps, phase {phase}", flush=True)
eng = Engine(cfg["rewards"], groups=G, per=M, threads=a.threads, seed=int(time.time()) % 2**31)
pin = lambda *s, d=torch.float32: torch.zeros(*s, dtype=d).pin_memory()
ob = [pin(N, OBS) for _ in range(G)]; rw = [pin(N) for _ in range(G)]; fin = [pin(N, OBS) for _ in range(G)]; dn = [pin(M, d=torch.uint8) for _ in range(G)]; act = [np.zeros(N, np.int32) for _ in range(G)]
for g in range(G): eng.obs(g, ob[g].numpy())
O = torch.zeros(T + 1, G, N, OBS, device=dev); A = torch.zeros(T, G, N, dtype=torch.long, device=dev); LP = torch.zeros(T, G, N, device=dev); R = torch.zeros(T, G, N, device=dev); D = torch.zeros(T, G, N, device=dev, dtype=torch.uint8)
n_old = int(M * a.old); old_rows = torch.arange(n_old, device=dev) * 2 + 1      # orange car in the first n_old arenas
learn = torch.ones(G, N, dtype=torch.bool, device=dev)
pool = sorted((run / "policies").glob("*.pt"), key=lambda f: int(f.stem)); old = None
if not pool: learn[:] = True

def watchdog():                                                                # a hung GPU update never returns; exit so the wrapper restarts us
    while True:
        time.sleep(15)
        if time.time() - beat[0] > 180: print("no progress for 3 minutes, exiting", flush=True); os._exit(75)
beat = [time.time()]; threading.Thread(target=watchdog, daemon=True).start()

def save(final=False):
    tmp = ckpt.with_suffix(".tmp"); torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "oa": oa.state_dict(), "oc": oc.state_dict(), "steps": steps, "ret_std": ret_std, "phase": phase}, tmp)
    with open(tmp, "rb") as f: os.fsync(f.fileno())                             # really on disk before the older save is moved
    if ckpt.exists(): os.replace(ckpt, run / "checkpoint_prev.pt")
    os.replace(tmp, ckpt)

def sample(logits):
    lp = torch.log_softmax(logits.float(), -1); x = (lp - torch.empty_like(lp).exponential_().log()).argmax(-1, keepdim=True); return x.squeeze(1), lp.gather(1, x).squeeze(1)

metrics = run / "metrics.csv"; new = not metrics.exists(); mf = open(metrics, "a", newline=""); w = csv.writer(mf)
if new: w.writerow("time steps phase sps collect_sps reward entropy kl clip value_loss explained_var goals_per_min own_goal_share touches_per_min aerial_touches_per_min ball_speed car_speed in_air boost".split())
last_save = time.time(); it = 0; stop = run / "STOP"; stop.unlink(missing_ok=True); asked = []
for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP): signal.signal(sig, lambda *_: asked.append(1))
scaler = torch.amp.GradScaler("cuda", enabled=a.amp); cast = lambda: torch.autocast("cuda", torch.float16, enabled=a.amp)

def matches():                                                                 # how strong is it, by BotBoi's own match rules
    rivals = [Path(x).expanduser() for x in a.rivals.split(",") if x] + [pool[i] for i in (-2, -6) if len(pool) >= -i]
    with open(run / "matches.csv", "a") as f:
        for q in rivals: res = play(actor, load(q, dev), 256, dev, a.threads); f.write(f"{steps},{phase},{q.parent.parent.name}/{q.stem},{','.join(map(str, res))}\n"); f.flush(); print(f"match at {steps:,} vs {q.parent.parent.name}/{q.stem}: {summary(*res)}", flush=True)
while steps < a.steps and not stop.exists() and not asked:
    if a.main_at and phase == "early" and steps >= a.main_at: phase = "main"; cfg = PHASES[phase]; gamma = cfg["gamma"]; eng.set_weights(cfg["rewards"]); print(f"switched to main rewards at {steps:,}", flush=True)
    t0 = time.time(); it += 1; bonus = []; host = []
    if n_old and pool and it % 4 == 1: old = Policy.load(random.choice(pool))[0].to(dev); learn[:, old_rows] = False
    with torch.no_grad():
        for t in range(T):
            for g in range(G):
                if t:                                                          # results of this group's previous step
                    R[t-1, g].copy_(rw[g], non_blocking=True); d = dn[g].repeat_interleave(2); D[t-1, g].copy_(d, non_blocking=True)
                    if (dn[g] == 2).any(): i = torch.nonzero(d == 2).squeeze(1); bonus.append((t-1, g, i.to(dev), fin[g][i].to(dev)))
                O[t, g].copy_(ob[g], non_blocking=True); o = O[t, g]
                logits = actor(o)
                if old is not None: logits[old_rows] = old(o[old_rows]).to(logits.dtype)
                x, lp = sample(logits); A[t, g] = x; LP[t, g] = lp; act[g][:] = x.cpu().numpy()
                if a.verify: host.append((ob[g].clone(), act[g].copy()))
                if t or g: eng.wait()                                          # finish the other group's step before reusing the worker
                eng.begin(g, act[g], ob[g].numpy(), rw[g].numpy(), fin[g].numpy(), dn[g].numpy())
                # group g now steps in the background while the next group's actions are picked
        for g in range(G):
            eng.wait()
        for g in range(G):
            R[T-1, g].copy_(rw[g]); d = dn[g].repeat_interleave(2); D[T-1, g].copy_(d); O[T, g].copy_(ob[g])
            if (dn[g] == 2).any(): i = torch.nonzero(d == 2).squeeze(1); bonus.append((T-1, g, i.to(dev), fin[g][i].to(dev)))
        tc = time.time()
        checks = {"obs": O, "reward": R, "logp": LP}; nbad = {k: int((~torch.isfinite(v)).sum()) for k, v in checks.items()}
        if a.verify:
            hb = hx = 0
            for j, (h, x) in enumerate(host): hb += int((O[j // G, j % G].cpu() != h).any(1).sum()); hx += int((A[j // G, j % G].cpu().numpy() != x).sum())
            lp2 = torch.stack([torch.log_softmax(actor(O[t].view(-1, OBS)), -1).gather(1, A[t].view(-1, 1)).view(G, N) for t in range(T)]); dl = ((lp2 - LP).abs() * learn > 1e-2).sum().item()
            hbad = sum(int((~torch.isfinite(h)).sum()) for h, _ in host)
            print(f"verify: host obs bad {hbad} | corrupted obs rows {hb} | corrupted actions {hx} | wrong logp {dl} | nonfinite {nbad}", flush=True)
        if any(nbad.values()):
            print(f"non-finite collection, exiting without saving: {nbad}, actor {sum(int((~torch.isfinite(q)).sum()) for q in actor.parameters())}", flush=True); torch.save({"O": O.cpu(), "R": R.cpu(), "LP": LP.cpu(), "A": A.cpu()}, run / "bad.pt"); os._exit(76)
        V = torch.stack([critic(O[t].view(-1, OBS)).view(G, N) for t in range(T + 1)]) * ret_std
        Rb = R.clone()
        for t, g, i, f_ in bonus: Rb[t, g, i] += gamma * critic(f_).squeeze(1) * ret_std   # cut off by the clock, not by a goal
        adv = torch.zeros_like(R); last = torch.zeros(G, N, device=dev)
        for t in reversed(range(T)):
            nd = (D[t] == 0).float(); last = Rb[t] + gamma * V[t+1] * nd - V[t] + gamma * lam * nd * last; adv[t] = last
        ret = adv + V[:-1]; ret_std = float(0.99 * ret_std + 0.01 * ret.std()) if steps else float(ret.std())
        ev = 1 - (ret - V[:-1]).var() / ret.var()
    mask = learn.expand(T, G, N).reshape(-1); bo, ba, bl, bv, br = O[:-1].reshape(-1, OBS)[mask], A.reshape(-1)[mask], LP.reshape(-1)[mask], adv.reshape(-1)[mask], ret.reshape(-1)[mask] / ret_std
    bv = (bv - bv.mean()) / (bv.std() + 1e-8); n = len(ba); stat = []
    for _ in range(a.epochs):
        perm = torch.randperm(n, device=dev)
        for idx in perm.split(a.minibatch):
            if len(idx) < a.minibatch // 2: continue
            with cast(): logits = actor(bo[idx])
            lp = torch.log_softmax(logits.float(), -1); new_lp = lp.gather(1, ba[idx, None]).squeeze(1); ratio = (new_lp - bl[idx]).exp(); ent = -(lp.exp() * lp).sum(-1).mean()
            loss = -torch.min(ratio * bv[idx], ratio.clamp(.8, 1.2) * bv[idx]).mean() - a.ent * ent; oa.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(oa); nn.utils.clip_grad_norm_(actor.parameters(), .5); scaler.step(oa)
            with cast(): v = critic(bo[idx]).squeeze(1)
            vl = (v.float() - br[idx]).pow(2).mean(); oc.zero_grad(set_to_none=True); scaler.scale(vl).backward(); scaler.unscale_(oc); nn.utils.clip_grad_norm_(critic.parameters(), .5); scaler.step(oc); scaler.update()
            with torch.no_grad(): stat.append(torch.stack([ent, (ratio - 1 - ratio.log()).mean(), ((ratio - 1).abs() > .2).float().mean(), vl]))
    ent, kl, clip, vl = torch.stack(stat).mean(0).tolist()
    if not np.isfinite([ent, kl, vl]).all():
        bad = lambda x: int((~torch.isfinite(x)).sum()); print(f"non-finite update, exiting without saving. ent {ent} kl {kl} vl {vl} | bad values: obs {bad(O)} reward {bad(R)} logp {bad(LP)} value {bad(V)} adv {bad(adv)} actor {sum(bad(q) for q in actor.parameters())} critic {sum(bad(q) for q in critic.parameters())} ret_std {ret_std} host obs {sum(bad(x) for x in ob)}", flush=True); os._exit(76)
    steps += T * G * N; dt = time.time() - t0; beat[0] = time.time(); s = eng.stats(); mins = s["steps"] / 900; k = max(s["steps"], 1)
    w.writerow([round(time.time()), steps, phase, round(T*G*N/dt), round(T*G*N/(tc-t0)), round(R.mean().item(), 5), round(ent, 4), round(kl, 5), round(clip, 4), round(vl, 4), round(ev.item(), 4), round(s["goals"]/mins, 3), round(s["own_goals"]/max(s["goals"], 1), 3), round(s["touches"]/mins, 2), round(s["aerial_touches"]/mins, 3), round(s["ball_speed"]/k), round(s["car_speed"]/k), round(s["in_air"]/k, 3), round(s["boost"]/k, 1)]); mf.flush()
    if it % 10 == 1: print(f"[{steps:,}] sps {T*G*N/dt:,.0f} (collect {T*G*N/(tc-t0):,.0f}) ent {ent:.3f} kl {kl:.4f} ev {ev:.2f} | goals/min {s['goals']/mins:.2f} own {s['own_goals']/max(s['goals'],1):.0%} touches/min {s['touches']/mins:.1f} ball {s['ball_speed']/k:.0f}", flush=True)
    if steps >= next_snap: Policy.save(actor, run / "policies" / f"{steps}.pt", policy_meta(steps, a.run)); pool.append(run / "policies" / f"{steps}.pt"); next_snap += a.snapshot; matches(); beat[0] = time.time()
    if time.time() - last_save > 120: save(); last_save = time.time()
save()
print(f"saved and stopped at {steps:,} steps", flush=True); os._exit(0)

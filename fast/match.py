#!/usr/bin/env python3
"""Fast 1v1 matches between two policies, by BotBoi's own evaluation rules.

  python match.py runs/fast1/checkpoint.pt ../runs/botboi/policies/100003940.pt [--games 512]

Every game starts from a kickoff and ends at the first goal (a win), or after 30 s
without a touch or 120 s in total (a draw). A plays blue in half the games.
Each arena counts only its first game, so quick games are not over-counted.
"""
import argparse, math, time
import numpy as np, torch
from engine import Engine, OBS
from botboi.config import PHASES
from botboi.model import Policy

def load(path, dev):
    s = torch.load(path, map_location="cpu", weights_only=True)
    return (Policy.from_actor_state_dict(s["actor"]) if "actor" in s else Policy.load(path)[0]).to(dev).eval()

@torch.no_grad()
def play(a, b, games=512, dev="cuda", threads=7, seed=1, max_seconds=120.0):
    """Returns wins, losses, draws for A."""
    games += games % 2; e = Engine(PHASES["main"]["rewards"], groups=1, per=games, threads=threads, seed=seed, kickoff=1.0, max_seconds=max_seconds)
    n = 2 * games; ob = np.zeros((n, OBS), np.float32); rw = np.zeros(n, np.float32); fin = ob.copy(); dn = np.zeros(games, np.uint8); e.obs(0, ob)
    a_car = np.arange(n).reshape(games, 2)[np.arange(games), np.arange(games) % 2]; b_car = a_car ^ 1     # A is blue in even arenas
    ia, ib = torch.as_tensor(a_car, device=dev), torch.as_tensor(b_car, device=dev); result = np.full(games, 9)
    torch.manual_seed(seed)
    while (result == 9).any():
        o = torch.as_tensor(ob, device=dev); x = torch.empty(n, dtype=torch.long, device=dev)
        for net, i in ((a, ia), (b, ib)):
            g = net(o[i]); x[i] = (g - torch.empty_like(g).exponential_().log()).argmax(-1)
        e.begin(0, x.cpu().numpy().astype(np.int32), ob, rw, fin, dn); e.wait()
        new = (dn > 0) & (result == 9); blue = fin[::2, 1] > 0                                             # ball in the +y net: blue scored
        a_blue = np.arange(games) % 2 == 0
        result[new] = np.where(dn[new] == 2, 0, np.where(blue[new] == a_blue[new], 1, -1))
    e.close(); return int((result == 1).sum()), int((result == -1).sum()), int((result == 0).sum())

def summary(w, l, d):
    n = w + l + d; p = (w + d / 2) / n; z = 1.96; den = 1 + z*z/n; c = (p + z*z/(2*n)) / den; h = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return f"{w} wins, {l} losses, {d} draws | score {p:.1%} (95% CI {c-h:.1%} to {c+h:.1%})"

if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q.add_argument("a"); q.add_argument("b"); q.add_argument("--games", type=int, default=512); q.add_argument("--dev", default="cuda"); q.add_argument("--threads", type=int, default=7); v = q.parse_args()
    t = time.time(); r = play(load(v.a, v.dev), load(v.b, v.dev), v.games, v.dev, v.threads); print(summary(*r), f"[{time.time()-t:.0f}s]")

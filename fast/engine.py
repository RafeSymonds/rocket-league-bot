"""ctypes wrapper around build/libengine.so."""
import ctypes as C, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))  # the botboi package
from botboi.actions import ACTION_TABLE
import rlgym.rocket_league.sim as _sim
OBS = 163
WEIGHTS = ["goal", "touch", "strong_touch", "ball_toward_goal", "speed_toward_ball", "face_ball", "in_air", "boost_pickup", "save_boost", "demo"]
STATS = ["steps", "goals", "touches", "aerial_touches", "demos", "ball_speed", "car_speed", "in_air", "boost", "episodes", "own_goals"]
L = C.CDLL(str(ROOT / "build/libengine.so")); L.eng_new.restype = C.c_void_p
f = lambda a: a.ctypes.data_as(C.POINTER(C.c_float)); i32 = lambda a: a.ctypes.data_as(C.POINTER(C.c_int)); u8 = lambda a: a.ctypes.data_as(C.POINTER(C.c_ubyte))
for n in ("obs", "begin", "wait", "weights", "stats", "set", "pose", "free"): getattr(L, "eng_" + n).restype = None

class Engine:
    def __init__(self, weights, groups=2, per=128, threads=7, seed=1, kickoff=0.5, no_touch=30.0, max_seconds=300.0):
        self.per, self.groups = per, groups; self.table = np.ascontiguousarray(ACTION_TABLE, np.float32)
        self.h = C.c_void_p(L.eng_new(str(Path(_sim.__file__).parent / "collision_meshes").encode(), groups, per, threads, seed, f(self.table), len(self.table), f(self._w(weights)), C.c_float(kickoff), C.c_float(no_touch), C.c_float(max_seconds)))
    @staticmethod
    def _w(w): return np.array([w[k] for k in WEIGHTS], np.float32)
    def set_weights(self, w): L.eng_weights(self.h, f(self._w(w)))
    def obs(self, g, out): L.eng_obs(self.h, g, f(out))
    def begin(self, g, act, obs, rew, fin, done):
        self._keep = (act, obs, rew, fin, done)  # the worker reads these after this call returns
        L.eng_begin(self.h, g, i32(act), f(obs), f(rew), f(fin), u8(done))
    def wait(self): L.eng_wait(self.h)
    def stats(self):
        o = np.zeros(len(STATS)); L.eng_stats(self.h, o.ctypes.data_as(C.POINTER(C.c_double))); return dict(zip(STATS, o))
    def set_state(self, i, ball, cars): L.eng_set(self.h, i, f(np.asarray(ball, np.float32)), f(np.asarray(cars, np.float32).ravel()))
    def pose(self, i): o = np.zeros(13, np.float32); L.eng_pose(self.h, i, f(o)); return o
    def close(self): L.eng_free(self.h); self.h = None

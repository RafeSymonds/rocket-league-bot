"""CPU only: random play in many arenas must never produce a non-finite or huge observation."""
import sys, time, numpy as np
from engine import Engine, OBS
from botboi.config import PHASES
M=256; seeds=[int(x) for x in sys.argv[1:]] or [1,2,3]
for seed in seeds:
    e=Engine(PHASES["early"]["rewards"],groups=2,per=M,threads=7,seed=seed); rng=np.random.default_rng(seed)
    ob=[np.zeros((2*M,OBS),np.float32) for _ in range(2)]; rw=[np.zeros(2*M,np.float32) for _ in range(2)]; fin=[np.zeros((2*M,OBS),np.float32) for _ in range(2)]; dn=[np.zeros(M,np.uint8) for _ in range(2)]
    bad=0; big=0; t0=time.time(); n=0
    for g in range(2): e.obs(g,ob[g]); bad+=(~np.isfinite(ob[g])).sum()
    print("seed",seed,"bad at start",bad,"max",max(np.abs(o).max() for o in ob))
    for t in range(700):
        for g in range(2):
            a=rng.integers(90,size=2*M).astype(np.int32); e.begin(g,a,ob[g],rw[g],fin[g],dn[g]); e.wait(); n+=2*M
            x=~np.isfinite(ob[g]); y=np.abs(ob[g])>20
            if x.any() or y.any() or not np.isfinite(rw[g]).all():
                r,c=np.where(x|y); 
                if bad+big<5: print("  step",t,"group",g,"cars",sorted(set(r))[:4],"fields",sorted(set(c))[:14],"vals",ob[g][r[0],c[0]],"done",dn[g][r[0]//2])
                bad+=x.sum(); big+=y.sum()
    print("  bad",bad,"huge",big,"| engine alone",round(n/(time.time()-t0)),"decisions/s",{k:round(v) for k,v in e.stats().items()}); e.close()

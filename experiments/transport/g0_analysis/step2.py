import json, numpy as onp, jax, jax.numpy as jnp
from common import *
from s5.transport import line as TL, model as TM
arm = ARMS[0]
a, model, em, s0, best, last, mb, ml = states(arm)
th0 = onp.asarray(s0.params["steering"], onp.float64)
thb = onp.asarray(best.params["steering"], onp.float64)
thl = onp.asarray(last.params["steering"], onp.float64)
wrap = lambda v: (v + onp.pi) % (2*onp.pi) - onp.pi
print("init offset", th0[0], "spacing", onp.diff(th0)[:2])
print("line  theta0   theta_best  dtheta   d(8theta)wrapped  theta_last")
for u in range(20):
    print(f"{u:3d} {th0[u]:8.4f} {thb[u]:9.4f} {thb[u]-th0[u]:+8.4f} {wrap(8*(thb[u]-th0[u])):+8.3f} {thl[u]:9.4f}")
d = thb - th0
print("|dtheta| mean/max", onp.abs(d).mean(), onp.abs(d).max(), " dtheta mean", d.mean(), "std", d.std())
# adam: maximum possible travel = sum of lr over the steps
sched = lambda s: 1e-6 + 0.5*(1e-3-1e-6)*(1+onp.cos(onp.pi*onp.minimum(s, 961*300)/(961*300)))
steps = onp.arange(mb["step"])
print("sum lr to best step (max |travel| under Adam ~ lr per step)", sched(steps).sum(), "lr at best", sched(mb["step"]), "lr at last", sched(ml["step"]))
# input geometry: projected radius distribution on validation and train subset
Xva, Yva = data()["val"]
Xtr, Ytr = data()["train"]
P = TM.make_projection("disc", 0, 20, 20)
X, Y = jax.vmap(lambda x: TL.project(x, P, "disc", a.disc_scale))(jnp.asarray(Xva))   # (N,T,U)
X, Y = onp.asarray(X, onp.float64), onp.asarray(Y, onp.float64)
r = onp.hypot(X, Y)
print("radius |(X,Y)| val: median", onp.median(r), "p90", onp.percentile(r, 90), "p99", onp.percentile(r, 99), "max", r.max())
print("per-line median radius", onp.round(onp.median(r, axis=(0,1)), 3))
def clockstats(th):
    ax = onp.cos(th)[None,None]*X + onp.sin(th)[None,None]*Y
    c = (1 + 0.52*ax)/1.52
    return ax, c
out = dict(theta0=th0.tolist(), theta_best=thb.tolist(), theta_last=thl.tolist())
for nm, th in (("init", th0), ("best", thb)):
    ax, c = clockstats(th)
    cm = c.mean(axis=(0,1)); cs = c.std(axis=(0,1))
    seqmean = c.mean(axis=1)               # (N,U)
    trav = 12/seqmean
    out[nm] = dict(c_mean=cm.tolist(), c_std=cs.tolist(), c_min=c.min(axis=(0,1)).tolist(), c_max=c.max(axis=(0,1)).tolist(),
                   traversal_median=onp.median(trav,0).tolist(), traversal_p10=onp.percentile(trav,10,0).tolist(), traversal_p90=onp.percentile(trav,90,0).tolist())
    print(nm, "Courant mean per line", onp.round(cm, 4))
    print(nm, "Courant std (frames,seqs) per line", onp.round(cs, 4))
    print(nm, "12/c traversal median per line", onp.round(onp.median(trav,0), 2), "range", onp.median(trav,0).min(), onp.median(trav,0).max())
# max possible Courant range, for reference
print("Courant bounds with |a|<=1: [", 0.48/1.52, ",", 1.0, "] -> traversal [12, 38]; at a=0: c=", 1/1.52, "traversal", 12*1.52)
json.dump(out, open("step2.json","w"), indent=1)

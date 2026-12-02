import json, numpy as onp, jax, jax.numpy as jnp
from common import *
Xva, Yva = data()["val"]
out = {}
for arm in ARMS:
    a, model, em, s0, best, last, mb, ml = states(arm)
    var = {"params": best.params}
    if best.batch_stats: var["batch_stats"] = best.batch_stats
    f = jax.jit(lambda x: em.apply(var, x, jnp.ones(x.shape[:2]), None))
    lg = onp.concatenate([onp.asarray(f(jnp.asarray(Xva[i:i+256]))) for i in range(0, len(Xva), 256)])   # (N,T,C)
    pf = (lg.argmax(-1) == Yva[:, None]).mean(0)               # per-frame accuracy
    cum = (onp.cumsum(lg, 1).argmax(-1) == Yva[:, None]).mean(0)   # accuracy of the running mean of logits up to t
    p = jax.nn.softmax(lg, -1); conf = onp.asarray(p.max(-1)).mean(0)
    out[arm] = dict(per_frame=pf.tolist(), running_mean=cum.tolist(), conf=conf.tolist())
    sel = [0, 10, 20, 40, 60, 80, 100, 120, 140, 160]
    print(arm, "per-frame acc", onp.round(pf[sel], 3), "max", pf.max().round(3), "at", pf.argmax())
    print(arm, "running-mean acc", onp.round(cum[sel], 3))
    print(arm, "mean max-prob", onp.round(conf[sel], 3))
json.dump(out, open("step7.json", "w"))

import json, numpy as onp, jax, jax.numpy as jnp, time
from common import *
from s5.transport import line as TL, model as TM
d = data()
Xtr, Ytr = d["train"]; Xva, Yva = d["val"]
print("shapes", Xtr.shape, Xva.shape)
# 1. feature equivalence: recompute disc_scale on the local train split
a = args_of(ARMS[0])
P = onp.asarray(TM.make_projection("disc", 0, 20, 20))
ds = TL.disc_scale(Xtr, P)
print("disc_scale local/cluster max rel diff", float(onp.max(onp.abs(ds/onp.array(a.disc_scale)-1))))
# 2. recorded vs local val accuracy of best checkpoints
out = {}
for arm in ARMS:
    t = time.time()
    a, model, em, s0, best, last, mb, ml = states(arm)
    r = RB.evaluate_split(best.params, best.batch_stats, em, Xva, Yva, 256, a.objective)
    r0 = RB.evaluate_split(s0.params, s0.batch_stats, em, Xva, Yva, 256, a.objective)
    idx = onp.random.RandomState(123).choice(Xtr.shape[0], 4096, replace=False); idx.sort()
    rt = RB.evaluate_split(best.params, best.batch_stats, em, onp.asarray(Xtr[idx]), Ytr[idx], 256, a.objective)
    out[arm] = dict(best_epoch=mb["epoch"], recorded=mb["loop_state"]["best"], local_val=r, init_val=r0, train4096_eval=rt)
    print(arm, json.dumps(out[arm]), f"{time.time()-t:.0f}s", flush=True)
json.dump(out, open("step1.json", "w"), indent=1)

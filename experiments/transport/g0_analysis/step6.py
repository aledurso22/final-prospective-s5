import json, numpy as onp, jax, jax.numpy as jnp, time
from common import *
out = {}
x = jnp.zeros((32, 161, 20)); y = jnp.zeros((32,), jnp.int32); rng = jax.random.PRNGKey(0)
for arm in ARMS:
    a, model, em, s0, best, last, mb, ml = states(arm)
    step = RB.make_step(a, model)
    t = time.time()
    comp = step.lower(RB.canonical_state(s0), x, y, rng).compile()
    ca = comp.cost_analysis()
    ca = ca[0] if isinstance(ca, list) else ca
    out[arm] = dict(flops=float(ca.get("flops", -1)), transcendentals=float(ca.get("transcendentals", -1)), bytes=float(ca.get("bytes accessed", -1)))
    print(arm, out[arm], f"compile {time.time()-t:.0f}s", flush=True)
json.dump(out, open("step6.json", "w"), indent=1)

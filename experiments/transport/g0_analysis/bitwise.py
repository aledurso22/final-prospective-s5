"""Run under REPO=<checkout>: dump control-arm outputs for a bitwise comparison."""
import sys, numpy as onp, jax, jax.numpy as jnp
from common import *
from s5 import streaming_training as ST
a, model, em, s0, best, last, mb, ml = states(ARMS[0])
Xva, Yva = data()["val"]
x = jnp.asarray(onp.asarray(Xva[:16])); y = jnp.asarray(Yva[:16])
r = RB.evaluate_split(best.params, None, em, Xva, Yva, 256, a.objective)
single = RB.build_model(a.arm, a.d_model, a.ssm_size, a.n_layers, True, batched=False, **RB.model_options(a))
masks = ST.dropout_masks(jax.random.PRNGKey(5), 16, 256, 0.1, jnp.float32)
l, g, lg = jax.jit(lambda p: ST.grad_fn("transport", single)(p, x, y, masks, 0.1))(best.params)
var = {"params": best.params}
logits = em.apply(var, x, jnp.ones(x.shape[:2]), None)
onp.savez(sys.argv[1], acc=r["accuracy"], ce=r["cross_entropy"], loss=l, logits=logits, stream_logits=lg,
          **{"g_" + jax.tree_util.keystr(k): v for k, v in jax.tree_util.tree_flatten_with_path(g)[0]})
print(r)

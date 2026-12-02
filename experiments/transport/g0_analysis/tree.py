from common import *
import jax
for arm in ARMS[1:]:
    a, model, em, s0, best, last, mb, ml = states(arm)
    print(arm)
    for p, v in jax.tree_util.tree_flatten_with_path(best.params)[0]:
        print("  ", jax.tree_util.keystr(p), v.shape, v.dtype)

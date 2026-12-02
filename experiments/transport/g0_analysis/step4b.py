import numpy as onp, jax, jax.numpy as jnp, optax, json
from common import *
from s5.transport import line as TL, model as TM
a, model, em, s0, best, last, mb, ml = states(ARMS[0])
P = TM.make_projection("disc", 0, 20, 20)
hp = {k: v for k, v in best.params.items() if k != "steering"}; thb = best.params["steering"]
def logits(chi_mode, x, key):
    X, Y = TL.project(x, P, "disc", a.disc_scale)
    chi = jnp.arctan2(Y[0], X[0])
    if chi_mode == "zero": chi = 0*chi
    if chi_mode == "random": chi = jax.random.uniform(key, chi.shape, minval=-onp.pi, maxval=onp.pi)
    phi = TL.WIND*thb + chi; ac, as_ = jnp.cos(phi), jnp.sin(phi)
    PX, PY = TL.payload(X), TL.payload(Y)
    def body(c, inp):
        f, lx, ly = c; xx, yy, px, py = inp
        f, R, _ = TL.step(f, TL.clock(thb, xx, yy), ac, as_, px, py, lx, ly, 2)
        return (f, px, py), R.reshape(-1)
    _, R = jax.lax.scan(body, (jnp.zeros((20, 12, 2)), PX[0], PY[0]), (X, Y, PX, PY))
    z = jax.vmap(lambda r: TM._head(hp, r))(R)
    return jax.vmap(lambda z_: TM._mlp(hp, z_))(z).mean(0)
Xva, Yva = data()["val"]
for mode in ("data", "zero", "random"):
    f = jax.jit(jax.vmap(lambda x, k: logits(mode, x, k)))
    lg = onp.concatenate([onp.asarray(f(jnp.asarray(Xva[i:i+256]), jax.random.split(jax.random.PRNGKey(i), len(Xva[i:i+256])))) for i in range(0, len(Xva), 256)])
    print("chi", mode, "val acc", (lg.argmax(-1) == Yva).mean(), "ce", float(optax.softmax_cross_entropy(lg, jax.nn.one_hot(Yva, 10)).mean()), flush=True)

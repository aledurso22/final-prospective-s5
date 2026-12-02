"""Transport: path decomposition of steering (clock vs orientation), ablations, impulse responses."""
import json, numpy as onp, jax, jax.numpy as jnp, optax
from common import *
from s5.transport import line as TL, model as TM
arm = ARMS[0]
a, model, em, s0, best, last, mb, ml = states(arm)
P = TM.make_projection("disc", 0, 20, 20)
hp = {k: v for k, v in best.params.items() if k != "steering"}
th0 = s0.params["steering"]; thb = best.params["steering"]

def feats(th_clock, th_orient, x):
    X, Y = TL.project(x, P, "disc", a.disc_scale)
    chi = jnp.arctan2(Y[0], X[0]); phi = TL.WIND*th_orient + chi
    ac, as_ = jnp.cos(phi), jnp.sin(phi)
    PX, PY = TL.payload(X), TL.payload(Y)
    U = X.shape[1]
    def body(carry, inp):
        f, lx, ly = carry; xx, yy, px, py = inp
        f, R, _ = TL.step(f, TL.clock(th_clock, xx, yy), ac, as_, px, py, lx, ly, 2)
        return (f, px, py), R.reshape(-1)
    _, R = jax.lax.scan(body, (jnp.zeros((U, 12, 2)), PX[0], PY[0]), (X, Y, PX, PY))
    return R
def logits(hp, thc, tho, x):
    R = feats(thc, tho, x)
    z = jax.vmap(lambda r: TM._head(hp, r))(R)
    return jax.vmap(lambda z_: TM._mlp(hp, z_))(z).mean(0)
L = jax.jit(jax.vmap(logits, (None, None, None, 0)))
Xva, Yva = data()["val"]
def evaluate(hp, thc, tho, n=None):
    xs = onp.asarray(Xva if n is None else Xva[:n]); ys = Yva if n is None else Yva[:n]
    lg = onp.concatenate([onp.asarray(L(hp, thc, tho, jnp.asarray(xs[i:i+256]))) for i in range(0, len(xs), 256)])
    ce = optax.softmax_cross_entropy(lg, jax.nn.one_hot(ys, 10)).mean()
    return dict(acc=float((lg.argmax(-1) == ys).mean()), ce=float(ce))
out = {}
out["check_best"] = evaluate(hp, thb, thb); print("reproduces runner (best):", out["check_best"], flush=True)
out["theta_init_both"] = evaluate(hp, th0, th0); print("learned readout, theta=init:", out["theta_init_both"], flush=True)
out["theta_init_clock_only"] = evaluate(hp, th0, thb); print("theta init in clock only:", out["theta_init_clock_only"], flush=True)
out["theta_init_orient_only"] = evaluate(hp, thb, th0); print("theta init in orientation only:", out["theta_init_orient_only"], flush=True)
# clock frozen at the input-independent speed: strength s -> 0 is not a param; emulate theta-independence by
# random theta draws (5) in the clock, orientation learned
rs = []
for k in range(5):
    tr = jax.random.uniform(jax.random.PRNGKey(100+k), (20,), minval=-onp.pi, maxval=onp.pi)
    rs.append(evaluate(hp, tr, thb)["acc"])
out["random_theta_clock_accs"] = rs; print("random theta in clock (orientation learned):", rs, flush=True)
rs = []
for k in range(5):
    tr = jax.random.uniform(jax.random.PRNGKey(200+k), (20,), minval=-onp.pi, maxval=onp.pi)
    rs.append(evaluate(hp, thb, tr)["acc"])
out["random_theta_orient_accs"] = rs; print("random theta in orientation (clock learned):", rs, flush=True)

# gradient of the validation loss (eval mode, per_step objective with label smoothing as trained)
def loss(thc, tho, hp, x, y):
    R = feats(thc, tho, x)
    z = jax.vmap(lambda r: TM._head(hp, r))(R)
    lg = jax.vmap(lambda z_: TM._mlp(hp, z_))(z)
    t = optax.smooth_labels(jax.nn.one_hot(y, 10), 0.1)
    return optax.softmax_cross_entropy(lg, jnp.broadcast_to(t, lg.shape)).mean()
G = jax.jit(jax.vmap(jax.grad(loss, argnums=(0, 1, 2)), (None, None, None, 0, 0)))
gc = go = 0; ghp = None; n = 0
for i in range(0, 1024, 128):
    g1, g2, g3 = G(thb, thb, hp, jnp.asarray(Xva[i:i+128]), jnp.asarray(Yva[i:i+128]))
    gc = gc + onp.asarray(g1).sum(0); go = go + onp.asarray(g2).sum(0)
    g3 = jax.tree_util.tree_map(lambda v: onp.asarray(v).sum(0), g3)
    ghp = g3 if ghp is None else jax.tree_util.tree_map(onp.add, ghp, g3); n += 128
gc, go = gc/n, go/n
gh = jax.tree_util.tree_map(lambda v: v/n, ghp)
out["val_grad_theta_clock"] = gc.tolist(); out["val_grad_theta_orient"] = go.tolist()
print("val-loss grad wrt theta via clock  |.|:", onp.round(onp.abs(gc), 5))
print("val-loss grad wrt theta via orient |.|:", onp.round(onp.abs(go), 5))
print("norms clock/orient/readout:", onp.linalg.norm(gc), onp.linalg.norm(go), float(optax.global_norm(gh)))

# impulse responses: the line is linear in the payload given the clock. Unit impulse in px at frame s.
def impulse(th, x, s, comp):
    X, Y = TL.project(x, P, "disc", a.disc_scale)
    chi = jnp.arctan2(Y[0], X[0]); phi = TL.WIND*th + chi
    ac, as_ = jnp.cos(phi), jnp.sin(phi)
    T, U = X.shape
    e = (jnp.arange(T) == s).astype(X.dtype)[:, None] * jnp.ones((1, U))
    PX, PY = (e, 0*e) if comp == 0 else (0*e, e)
    def body(carry, inp):
        f, lx, ly = carry; xx, yy, px, py = inp
        f, R, _ = TL.step(f, TL.clock(th, xx, yy), ac, as_, px, py, lx, ly, 2)
        return (f, px, py), (R ** 2).sum(-1)               # energy per line (U,)
    _, E = jax.lax.scan(body, (jnp.zeros((U, 12, 2)), PX[0], PY[0]), (X, Y, PX, PY))
    return E                                                # (T, U)
IMP = jax.jit(jax.vmap(impulse, (None, 0, None, None)), static_argnums=(2, 3))
s = 40
res = {}
for nm, th in (("init", th0), ("best", thb)):
    E = 0
    for comp in (0, 1):
        for i in range(0, 512, 128):
            E = E + onp.asarray(IMP(th, jnp.asarray(Xva[i:i+128]), s, comp)).sum(0)
    E = E[s:]                                               # lag 0..
    lag = onp.arange(E.shape[0])[:, None]
    w = E / E.sum(0, keepdims=True)
    mean_lag = (w*lag).sum(0)
    cum = onp.cumsum(w, 0)
    l90 = (cum < 0.9).sum(0); l99 = (cum < 0.99).sum(0)
    peak = E.argmax(0)
    res[nm] = dict(mean_lag=mean_lag.tolist(), lag90=l90.tolist(), lag99=l99.tolist(), energy_profile_line_mean=(w.mean(1)[:60]).tolist())
    print(nm, "impulse energy mean lag per line", onp.round(mean_lag, 2))
    print(nm, "lag90", l90, "lag99", l99)
    print(nm, "profile (mean over lines) lags 0..40:", onp.round(w.mean(1)[:41], 3))
out["impulse"] = res
json.dump(out, open("step3.json", "w"), indent=1)

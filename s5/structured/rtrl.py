"""Exact structured forward sensitivities for ONE diagonal complex recurrent layer.

One engine serves both the TSS memory layer (ideal synchronized prospective
RTRL) and a single native S5 layer with a fixed input projection (structured
exact forward differentiation): mathematically they are the same algorithm.

    s_t = A s_{t-1} + B_bar z_t,   A = A(theta_pole) (P,),  B_bar = b(theta_pole) * M
    z_t = pre(x_t)                fixed (no trainable parameter upstream)
    loss = sum_t ell(post_params, s_t, z_t)   memoryless per step

Because every mode depends only on its own pole parameters, the exact
sensitivities are per mode:

    pole parameter k (one real value per mode):
        sigma_k,t = A sigma_k,t-1 + (dA/dk) s_{t-1} + (dB_bar/dk) z_t     (P complex)
    input matrix M (P x n complex, stored (P, n, 2) re/im):
        ds_p/dM_pj = b_p q_pj,   q_t = A q_{t-1} + z_t                    (P x n complex)

and the gradient is accumulated at every frame by contracting the
instantaneous readout cotangent of s_t with them. Fixed parameters during the
sequence (gradient accumulation; the update is applied after the batch). The
coefficient derivatives dA/dk, dB_bar/dk and b are taken by forward-mode
differentiation of the model's OWN coefficient function, with one tangent per
parameter family, which is exact because the coefficients are diagonal in the
modes (asserted in the tests).

Nothing indexed by time is stored. Persistent scalars per sequence (real):
2P (state) + 2P*n (input traces) + 2P*K (K pole families); s is kept even
though it is reconstructable from q (s = B_bar q).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import optax


def _ones_like_key(rec, key, part=None):
    t = jax.tree_util.tree_map(jnp.zeros_like, rec)
    if part is None:
        t[key] = jnp.ones_like(rec[key])
    else:
        t[key] = t[key].at[..., part].set(1.)
    return t


def stream(problem, post, rec, x, y):
    """Loss and exact gradient of one sequence x (T, n_raw), label y.

    problem: dict with
      coef(rec) -> (A (P,), B_bar (P, n));  pole_keys; input_key
      pre(x_t) -> (z_t (n,), aux);  post_loss(post, s_re, s_im, z, aux, y, T) -> scalar
      optional aux_out=True: post_loss returns (scalar, out) and the per-frame
      `out` (e.g. logits) is summed over the sequence (a fixed-size accumulator)
    Returns (loss, grad_rec, grad_post), plus the summed `out` with aux_out.
    """
    aux_out = problem.get("aux_out", False)
    coef, pole_keys, input_key = problem["coef"], problem["pole_keys"], problem["input_key"]
    A, Bbar = coef(rec)
    dA, dB = {}, {}
    for k in pole_keys:
        _, (dA[k], dB[k]) = jax.jvp(coef, (rec,), (_ones_like_key(rec, k),))
    _, (_, dBin) = jax.jvp(coef, (rec,), (_ones_like_key(rec, input_key, 0),))
    b = dBin[:, 0]                                       # B_bar = b * (M_re + i M_im)
    P, n = Bbar.shape
    T = x.shape[0]
    cdt = Bbar.dtype

    def tick(carry, xt):
        s, q, sig, acc = carry
        z, aux = problem["pre"](xt)
        z = z.astype(cdt)
        sig = {k: A * sig[k] + dA[k] * s + dB[k] @ z for k in pole_keys}
        q = A[:, None] * q + z[None, :]
        s = A * s + Bbar @ z
        l, (gp, gr, gi) = jax.value_and_grad(problem["post_loss"], argnums=(0, 1, 2),
                                             has_aux=aux_out)(
            post, s.real, s.imag, z.real, aux, y, T)
        if aux_out:
            l, out = l
        else:
            out = jnp.zeros((), l.dtype)
        g = {k: acc["rec"][k] + (gr * sig[k].real + gi * sig[k].imag).reshape(rec[k].shape)
             for k in pole_keys}
        bq = b[:, None] * q
        g_in = acc["rec"][input_key] + jnp.stack(
            [gr[:, None] * bq.real + gi[:, None] * bq.imag,
             -gr[:, None] * bq.imag + gi[:, None] * bq.real], -1)
        g[input_key] = g_in
        acc = dict(loss=acc["loss"] + l, rec=g, out=acc["out"] + out,
                   post=jax.tree_util.tree_map(jnp.add, acc["post"], gp))
        return (s, q, sig, acc), None

    zero = lambda t: jax.tree_util.tree_map(jnp.zeros_like, t)
    out0 = (jnp.zeros((), Bbar.real.dtype) if not aux_out else
            jnp.zeros(problem["aux_shape"], Bbar.real.dtype))
    acc0 = dict(loss=jnp.zeros((), Bbar.real.dtype), out=out0,
                rec={k: jnp.zeros_like(rec[k]) for k in (*pole_keys, input_key)},
                post=zero(post))
    carry0 = (jnp.zeros((P,), cdt), jnp.zeros((P, n), cdt),
              {k: jnp.zeros((P,), cdt) for k in pole_keys}, acc0)
    (_, _, _, acc), _ = jax.lax.scan(tick, carry0, x)
    if aux_out:
        return acc["loss"], acc["rec"], acc["post"], acc["out"]
    return acc["loss"], acc["rec"], acc["post"]


def persistent_scalars(P, n, n_pole):
    return dict(state=2 * P, input_traces=2 * P * n, pole_traces=2 * P * n_pole,
                total=2 * P * (1 + n + n_pole))


# -- the shared readout, written out (flax defaults: LayerNorm eps 1e-6,
#    tanh-approximate GELU); equality with the flax modules is tested --------------

def _ln(v, p, eps=1e-6):
    mu = v.mean(-1, keepdims=True)
    var = ((v - mu) ** 2).mean(-1, keepdims=True)
    return (v - mu) / jnp.sqrt(var + eps) * p["scale"] + p["bias"]


def _dense(v, p):
    return v @ p["kernel"] + p["bias"]


def readout_logits(p, f, mask=None):
    """mask: the per-SEQUENCE dropout multiplier (mlp_hidden,), already scaled by
    1/keep (flax Dropout with broadcast_dims=[0]: one mask for every frame)."""
    z = _dense(_ln(f, p["readout_norm"]), p["readout_proj"])
    a = jax.nn.gelu(_dense(z, p["mlp_in"]), approximate=True)
    if mask is not None:
        a = a * mask
    return _dense(a, p["mlp_out"])


def _ce(logits, y, smoothing=0.1):
    C = logits.shape[-1]
    target = optax.smooth_labels(jax.nn.one_hot(y, C, dtype=logits.dtype), smoothing)
    return optax.softmax_cross_entropy(logits, target)


READOUT = ("readout_norm", "readout_proj", "mlp_in", "mlp_out")


# -- adapters ----------------------------------------------------------------------

def tss_problem(mask=None, smoothing=0.1, with_logits=False, n_classes=10, time_scale=1.0):
    """mask: per-sequence dropout multiplier of the readout (None = no dropout);
    with_logits: also return the per-sequence SUM of the frame logits;
    time_scale: s5.tss.model.coefficients."""
    from s5.tss import model as TM

    def post_loss(post, s_re, s_im, z, aux, y, T):
        f = jnp.stack([s_re, s_im], -1).reshape(-1)
        logits = readout_logits(post, f, mask)
        loss = _ce(logits, y, smoothing) / T
        return (loss, logits) if with_logits else loss

    return dict(coef=lambda r: TM.coefficients(r["log_tau"], r["omega"], r["W"], time_scale),
                pole_keys=("log_tau", "omega"), input_key="W",
                pre=lambda xt: (xt, None), post_loss=post_loss,
                aux_out=with_logits, aux_shape=(n_classes,))


def tss_split(params):
    return params["tss"], {k: params[k] for k in READOUT}


def tss_join(g_rec, g_post):
    return dict(g_post, tss=g_rec)


def s5_native_problem(params):
    """Single native S5 layer of RawatClassifier (n_layers=1, LayerNorm, half_glu1,
    per_step readout); the encoder and the layer's pre-norm are the FIXED input
    projection and are closed over as constants."""
    enc = params["encoder"]["encoder"]
    norm = params["encoder"]["layers_0"]["norm"]

    def coef(r):
        Lam = r["Lambda_re"] + 1j * r["Lambda_im"]
        delta = jnp.exp(r["log_step"][:, 0])
        A = jnp.exp(Lam * delta)
        return A, ((A - 1.) / Lam)[:, None] * (r["B"][..., 0] + 1j * r["B"][..., 1])

    def pre(xt):
        h = _dense(xt, enc)
        return _ln(h, norm), h

    def post_loss(post, s_re, s_im, z, skip, y, T):
        C = post["C"][..., 0] + 1j * post["C"][..., 1]
        yv = 2 * jnp.real(C @ (s_re + 1j * s_im)) + post["D"] * z
        g = jax.nn.gelu(yv, approximate=True)
        g = g * jax.nn.sigmoid(_dense(g, post["out2"]))
        return _ce(readout_logits(post, skip + g), y) / T

    return dict(coef=coef, pole_keys=("Lambda_re", "Lambda_im", "log_step"),
                input_key="B", pre=pre, post_loss=post_loss)


def s5_split(params):
    seq = params["encoder"]["layers_0"]["seq"]
    rec = {k: seq[k] for k in ("Lambda_re", "Lambda_im", "log_step", "B")}
    post = {k: params[k] for k in READOUT}
    post.update(C=seq["C"], D=seq["D"], out2=params["encoder"]["layers_0"]["out2"])
    return rec, post


def batch_grad(problem, split, params, x, y):
    """Mean loss and gradients over a batch (vmap of the streaming engine)."""
    rec, post = split(params)
    l, gr, gp = jax.vmap(lambda a, b: stream(problem, post, rec, a, b))(x, y)
    mean = lambda t: jax.tree_util.tree_map(lambda v: v.mean(0), t)
    return l.mean(), mean(gr), mean(gp)

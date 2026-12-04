"""Exact online gradients of the POOLED objective (no reverse pass in time).

Objective (Rawat's full-BPTT objective, `readout="pooled_features"`):

    u_t  = LN(f_t)                       f_t (F,) recurrent features of frame t
    z_t  = u_t K + c                     readout_proj, width D = 64
    zbar = (1/T) sum_t z_t
    L    = CE(mlp_out(drop(gelu(mlp_in(zbar)))), y)

The cotangent g = dL/dzbar exists only at the END of the sequence, so the
per-frame contraction used by the per-step streams (readout cotangent at frame t
times the forward sensitivity) is not available. Instead the stream carries the
JACOBIAN of zbar with respect to every recurrent parameter,

    J_p = (1/T) sum_t dz_t/dp = (1/T) sum_t  (dz_t/df_t) (df_t/dp)    (D,) per parameter,

and contracts it once, at the end: dL/dp = <J_p, g>. dz_t/df_t is LayerNorm's
Jacobian followed by K, in closed form (two-pass LayerNorm, eps 1e-6, as
s5.norm.layer_norm and s5.structured.rtrl._ln):

    xhat = (f - mu) / sigma,   sigma = sqrt(var + eps),   Ks = diag(scale) K
    dz/df_j = ( Ks_j - mean_i Ks_i - xhat_j (xhat^T Ks) / F ) / sigma

df_t/dp comes from the rule's own forward credit, exactly as in the per-step
streams:
  transport online   b w_t (the historical register; s5.transport.line)
  transport current  the current-write-only response (registers = 2)
  conventional       the conventional two-payload comparator's exact steering
                     tangent d field / d theta (s5.transport.line.
                     conventional_tangent_step; rule online)
  TSS rtrl           structured per-cell sensitivities (s5.structured.rtrl)
  TSS spatial        the one-frame (truncated) sensitivities: the carried state
                     is a constant, exactly the stop-gradient surrogate of
                     s5.tss.model.memory(rule="spatial")
Each such tangent is supported on the features of ONE line (24) or ONE cell (2),
so the contraction costs O(F D) per frame, the same as the forward projection.

The readout's own gradients need only time sums: dL/dK = mean_t u_t (x) g,
dL/dc = g, dL/dscale = mean_t xhat_t * (K g), dL/dbias = K g; mlp_in/mlp_out
are differentiated at the end.

Additional storage over the per-step stream, per sequence (real scalars, none
indexed by time): D per recurrent parameter (the Jacobian accumulators),
F (sum of xhat_t) and D (sum of z_t). See `pooled_extra_scalars`.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import optax

from s5.structured import rtrl as SR
from s5.transport import line as TL

EPS = 1e-6


def _source(x, frontend):
    """Per-tick input of the learner: the frame itself, or (frontend = the fixed
    acoustic front end's constants) its 20 band envelopes, computed sample by
    sample inside the sweep (state 60 reals; no (T, 20) buffer).
    Returns (carry0, f(carry, x_t) -> (carry, input_t))."""
    if frontend is None:
        return jnp.zeros((), x.dtype), lambda c, xt: (c, xt)
    from s5 import acoustic_frontend as FE
    return (FE.init_state((), x.dtype),
            lambda c, xt: FE.step(frontend, c, xt.reshape(())))


def ln_frame(hp, f):
    """xhat, sigma, z for one frame (the readout's LayerNorm + projection)."""
    mu = f.mean()
    d = f - mu
    sigma = jnp.sqrt((d * d).mean() + EPS)
    xhat = d / sigma
    u = xhat * hp["readout_norm"]["scale"] + hp["readout_norm"]["bias"]
    z = u @ hp["readout_proj"]["kernel"] + hp["readout_proj"]["bias"]
    return xhat, sigma, z


def contract(Ks_g, xhat_g, V):
    """Pieces of sum_j (dz/df_j) V_j over each group's support (see `_finish`).

    Ks_g (G, k, D): rows of diag(scale) K on each group's k features;
    xhat_g (G, k); V (..., G, k) tangents (leading axes: several parameters
    sharing the group's support). Returns (lead (..., G, D), sum V, sum V xhat)."""
    return jnp.einsum("...gk,gkd->...gd", V, Ks_g), V.sum(-1), (V * xhat_g).sum(-1)


def _finish(lead, sv, xv, colmean, w, sigma, F):
    """dz/df contracted with the tangents: (lead - sv colmean - xv w / F) / sigma."""
    return (lead - sv[..., None] * colmean - xv[..., None] * w / F) / sigma


def pooled_tail(hp, zbar, mask, y, smoothing):
    """Loss and g = dL/dzbar, plus the gradients of mlp_in / mlp_out."""
    C = hp["mlp_out"]["bias"].shape[0]
    target = optax.smooth_labels(jax.nn.one_hot(y, C, dtype=zbar.dtype), smoothing)

    def tail(mlp, zb):
        a = jax.nn.gelu(zb @ mlp["mlp_in"]["kernel"] + mlp["mlp_in"]["bias"], approximate=True)
        if mask is not None:
            a = a * mask
        logits = a @ mlp["mlp_out"]["kernel"] + mlp["mlp_out"]["bias"]
        return optax.softmax_cross_entropy(logits, target), logits

    mlp = {k: hp[k] for k in ("mlp_in", "mlp_out")}
    (loss, logits), (g_mlp, g) = jax.value_and_grad(tail, argnums=(0, 1), has_aux=True)(mlp, zbar)
    return loss, logits, g_mlp, g


def readout_grads(hp, g, mean_xhat, g_mlp):
    K = hp["readout_proj"]["kernel"]
    Kg = K @ g
    mean_u = mean_xhat * hp["readout_norm"]["scale"] + hp["readout_norm"]["bias"]
    return dict(g_mlp,
                readout_norm=dict(scale=mean_xhat * Kg, bias=Kg),
                readout_proj=dict(kernel=jnp.outer(mean_u, g), bias=g))


def _prep(hp):
    Ks = hp["readout_norm"]["scale"][:, None] * hp["readout_proj"]["kernel"]   # (F, D)
    return Ks, Ks.mean(0)


# -- transport ---------------------------------------------------------------------

def transport_pooled_grad(params, x, y, cfg, P, rule="online", label_smoothing=0.1,
                          dropout_mask=None, frontend=None):
    """Loss, exact gradient (rule online) or the current-write-only control
    gradient (rule current) of ONE sequence under the pooled objective, and the
    sequence's logits. One forward sweep; nothing indexed by time is stored."""
    if rule not in ("online", "current"):
        raise ValueError("the pooled transport stream implements rules online and current")
    conventional = cfg.get("representation", "polarized") == "conventional"
    if conventional and rule != "online":
        raise ValueError("the conventional comparator's stream is its exact tangent (rule online)")
    registers = 3 if rule == "online" else 2
    theta = params["steering"].astype(x.dtype)
    hp = {k: v for k, v in params.items() if k != "steering"}
    P = P.astype(x.dtype)
    imap, dscale = cfg.get("input_map", "unit_circle"), cfg.get("disc_scale")
    # the fixed projection is applied frame by frame inside the sweep: no
    # (T, U) coordinate or payload buffer exists (x itself is the only
    # time-indexed array)
    proj = lambda xt: [v[0] for v in TL.project(xt[None], P, imap, dscale)]
    T = x.shape[0]
    U = P.shape[0]
    Fdim = U * TL.FEATURES
    src0, src = _source(x, frontend)
    X0, Y0 = proj(src(src0, x[0])[1])
    chi = jnp.arctan2(Y0, X0)
    phi = TL.WIND * theta + chi
    ac, as_ = jnp.cos(phi), jnp.sin(phi)
    beta = cfg.get("clock_scale")
    beta = None if beta is None else jnp.asarray(beta, x.dtype)
    Ks, colmean = _prep(hp)
    D = Ks.shape[1]
    Ks_g = Ks.reshape(U, TL.FEATURES, D)

    def tick(carry, xt):
        field, lx, ly, sc, acc = carry
        sc, vt = src(sc, xt)
        xx, yy = proj(vt)
        px, py = TL.payload(xx), TL.payload(yy)
        q = TL.clock(theta, xx, yy, beta=beta)
        if conventional:                  # field = (payload fields, their tangent)
            F, S, f, r = TL.conventional_tangent_step(field[0], field[1], q, px, py, lx, ly)
            field = (F, S)
        else:
            field, f, r = TL.step(field, q, ac, as_, px, py, lx, ly, registers)
        f = f.reshape(-1)
        xhat, sigma, z = ln_frame(hp, f)
        w = xhat @ Ks
        lead, sv, xv = contract(Ks_g, xhat.reshape(U, TL.FEATURES), r.reshape(U, TL.FEATURES))
        J = _finish(lead, sv, xv, colmean, w, sigma, Fdim)            # (U, D)
        acc = dict(J=acc["J"] + J, xhat=acc["xhat"] + xhat, z=acc["z"] + z)
        return (field, px, py, sc, acc), None

    acc0 = dict(J=jnp.zeros((U, D), x.dtype), xhat=jnp.zeros((Fdim,), x.dtype),
                z=jnp.zeros((D,), x.dtype))
    if conventional:
        field0 = (jnp.zeros((U, TL.NC, 2), x.dtype), jnp.zeros((U, TL.NC, 2), x.dtype))
    else:
        field0 = jnp.zeros((U, TL.NC, registers), x.dtype)
    (_, _, _, _, acc), _ = jax.lax.scan(
        tick, (field0, TL.payload(X0), TL.payload(Y0), src0, acc0), x)
    loss, logits, g_mlp, g = pooled_tail(hp, acc["z"] / T, dropout_mask, y, label_smoothing)
    grads = readout_grads(hp, g, acc["xhat"] / T, g_mlp)
    grads["steering"] = (acc["J"] / T) @ g
    return loss, grads, logits


# -- TSS ---------------------------------------------------------------------------

def tss_pooled_grad(rec, post, x, y, rule="rtrl", label_smoothing=0.1, dropout_mask=None,
                    frontend=None, time_scale=1.0):
    """Loss, gradient and logits of ONE sequence of the TSS layer under the
    pooled objective. rule rtrl: exact (forward sensitivities through the
    recurrence); rule spatial: the one-frame truncation (TSS spatial-only).
    rec = {log_tau, omega, W (P, n, 2)}; post = the readout parameters."""
    from s5.tss import model as TSSM
    if rule not in ("rtrl", "spatial"):
        raise ValueError("rule must be rtrl or spatial")
    coef = lambda r: TSSM.coefficients(r["log_tau"], r["omega"], r["W"], time_scale)
    A, Bbar = coef(rec)
    pole_keys = ("log_tau", "omega")
    dA, dB = {}, {}
    for k in pole_keys:
        _, (dA[k], dB[k]) = jax.jvp(coef, (rec,), (SR._ones_like_key(rec, k),))
    _, (_, dBin) = jax.jvp(coef, (rec,), (SR._ones_like_key(rec, "W", 0),))
    b = dBin[:, 0]
    Pn, n = Bbar.shape
    cdt = Bbar.dtype
    rdt = Bbar.real.dtype
    Fdim = 2 * Pn
    Ks, colmean = _prep(post)
    D = Ks.shape[1]
    Ks_g = Ks.reshape(Pn, 2, D)
    exact = rule == "rtrl"

    src0, src = _source(x, frontend)

    def tick(carry, xt):
        s, q, sig, sc, acc = carry
        sc, vt = src(sc, xt)
        zin = vt.astype(cdt)
        if exact:
            sig = {k: A * sig[k] + dA[k] * s + dB[k] @ zin for k in pole_keys}
            q = A[:, None] * q + zin[None, :]
        else:                       # the carried state is a constant: one-frame credit
            sig = {k: dA[k] * s + dB[k] @ zin for k in pole_keys}
            q = jnp.broadcast_to(zin[None, :], q.shape)
        s = A * s + Bbar @ zin
        f = jnp.stack([s.real, s.imag], -1).reshape(-1).astype(rdt)
        xhat, sigma, z = ln_frame(post, f)
        w = xhat @ Ks
        xg = xhat.reshape(Pn, 2)
        # tangents (re, im) of each cell's two features
        Vp = jnp.stack([jnp.stack([sig[k].real, sig[k].imag], -1) for k in pole_keys])  # (2, P, 2)
        bq = b[:, None] * q                                                            # (P, n)
        Vw = jnp.stack([jnp.stack([bq.real, bq.imag], -1),                             # d/dW_re
                        jnp.stack([-bq.imag, bq.real], -1)], 2)                        # d/dW_im
        Vw = jnp.moveaxis(Vw, 0, -2)                     # (n, 2, P, 2): [j, re/im, p, feat]
        Jp = _finish(*contract(Ks_g, xg, Vp.astype(rdt)),
                     colmean, w, sigma, Fdim)                                         # (2, P, D)
        Jw = _finish(*contract(Ks_g, xg, Vw.astype(rdt)),
                     colmean, w, sigma, Fdim)                                         # (n, 2, P, D)
        acc = dict(Jp=acc["Jp"] + Jp, Jw=acc["Jw"] + Jw,
                   xhat=acc["xhat"] + xhat, z=acc["z"] + z)
        return (s, q, sig, sc, acc), None

    acc0 = dict(Jp=jnp.zeros((2, Pn, D), rdt), Jw=jnp.zeros((n, 2, Pn, D), rdt),
                xhat=jnp.zeros((Fdim,), rdt), z=jnp.zeros((D,), rdt))
    carry0 = (jnp.zeros((Pn,), cdt), jnp.zeros((Pn, n), cdt),
              {k: jnp.zeros((Pn,), cdt) for k in pole_keys}, src0, acc0)
    (_, _, _, _, acc), _ = jax.lax.scan(tick, carry0, x)
    T = x.shape[0]
    loss, logits, g_mlp, g = pooled_tail(post, acc["z"] / T, dropout_mask, y, label_smoothing)
    g_post = readout_grads(post, g, acc["xhat"] / T, g_mlp)
    gp = (acc["Jp"] / T) @ g                                                  # (2, P)
    gw = jnp.moveaxis((acc["Jw"] / T) @ g, (0, 1), (1, 2))                    # (P, n, 2)
    g_rec = dict(log_tau=gp[0], omega=gp[1], W=gw)
    return loss, g_rec, g_post, logits


def pooled_extra_scalars(n_rec_params, F, D=64):
    """Per-sequence real scalars the pooled stream adds to the per-step stream
    (none indexed by time)."""
    return dict(jacobian_accumulators=n_rec_params * D, feature_sum=F, projection_sum=D,
                total=n_rec_params * D + F + D)

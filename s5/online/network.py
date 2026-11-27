"""A small, explicitly causal S5 network written as a single-step map.

Purpose: gradient validation. Every learning rule (full BPTT, exact forward
sensitivities, spatial-only, and later structured RTRL and eligibility
schemes) is evaluated on the SAME function

    carry_t, f_t = step(theta, carry_{t-1}, u_t)

with ``theta`` the trainable parameters, ``carry`` the complete causal state,
``u_t`` the input frame and ``f_t`` the readout feature. Because the network is
one explicit causal map, a gradient computed by any rule can be compared
exactly with BPTT under identical parameters and objective.

Layer (per example; P complex modes with conjugate symmetry, H channels)::

    x_t   = norm(u_t)                                  (pre-norm, causal)
    lam   = min(Re Lambda, -1e-4 if clip) + i Im Lambda    learned poles
    Delta = exp(log_step)                              learned per-mode steps
    B_c   = B~                       (native, "direct")
          = diag(-Re lam) B~         (Rawat alpha-P-S5, "alpha")
    A     = exp(lam Delta),  B_bar = (A - 1)/lam B_c
    s_t   = A s_{t-1} + B_bar x_t                                   native
    s_t   = A s_{t-1} + (B_bar + c Delta A B_c) x_t - c Delta A B_c x_{t-1}
                                                     prospective (c = 5)
    y_t   = 2 Re(C~ s_t) + D x_t
    g_t   = gelu(y_t) * sigmoid(W gelu(y_t) + b)       half_glu1
    out_t = u_t + g_t                                  residual

The delayed input starts at zero and is part of the carry, so the prospective
correction is a genuine state of the online system. Readout:
``f_t = W_r LayerNorm(out^L_t) + b_r``; heads live in ``objectives.py``.

Normalisation: "layer" (per-step LayerNorm) and "frozen_batch" (BatchNorm with
fixed statistics, i.e. eval-mode BN) are causal and per-sequence. Training-mode
BatchNorm over (batch, time), as in the published S5 recipe, is neither: its
statistics use future frames and couple sequences, so it has no per-sequence
online form and is deliberately absent here.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from s5.ssm_init import make_DPLR_HiPPO

PROSPECTIVE = ("none", "direct", "alpha")
NORMS = ("none", "layer", "frozen_batch")


@dataclass(frozen=True)
class NetConfig:
    n_in: int = 3
    d_model: int = 4            # H
    n_modes: int = 4            # P complex modes (conjugate-symmetric, so 2P real states)
    n_layers: int = 2
    readout: int = 5            # feature width R
    n_classes: int = 3
    head_hidden: int = 6
    prospective: str = "alpha"  # none | direct | alpha
    clip_eigs: bool = True
    horizon: float = 5.0        # c: tau = c h, native coefficient c * Delta
    norm: str = "layer"
    eps: float = 1e-5

    def __post_init__(self):
        if self.prospective not in PROSPECTIVE:
            raise ValueError(f"prospective must be one of {PROSPECTIVE}")
        if self.norm not in NORMS:
            raise ValueError(f"norm must be one of {NORMS}")
        if self.prospective == "alpha" and not self.clip_eigs:
            raise ValueError("alpha gain needs clip_eigs so that alpha = -Re(lambda) > 0")


def _normal(key, shape, std, dtype):
    return std * jax.random.normal(key, shape, dtype)


def init_params(key, cfg: NetConfig, dtype=jnp.float64):
    """Random, realistic parameters (HiPPO poles); not the training initialiser."""
    H, P = cfg.d_model, cfg.n_modes
    lam, _, _, _, _ = make_DPLR_HiPPO(2 * P)
    lam = jnp.asarray(lam[:P])
    keys = iter(jax.random.split(key, 8 + 10 * cfg.n_layers))
    layers = []
    for _ in range(cfg.n_layers):
        layer = {
            "Lambda_re": jnp.asarray(lam.real, dtype) * (1 + 0.1 * jax.random.uniform(next(keys), (P,), dtype)),
            "Lambda_im": jnp.asarray(lam.imag, dtype),
            "log_step": jax.random.uniform(next(keys), (P,), dtype, jnp.log(1e-3), jnp.log(1e-1)),
            "B_re": _normal(next(keys), (P, H), H ** -0.5, dtype),
            "B_im": _normal(next(keys), (P, H), H ** -0.5, dtype),
            "C_re": _normal(next(keys), (H, P), P ** -0.5, dtype),
            "C_im": _normal(next(keys), (H, P), P ** -0.5, dtype),
            "D": _normal(next(keys), (H,), 1.0, dtype),
            "glu_W": _normal(next(keys), (H, H), H ** -0.5, dtype),
            "glu_b": _normal(next(keys), (H,), 0.1, dtype),
        }
        if cfg.norm == "layer":
            layer["norm_scale"] = 1 + _normal(next(keys), (H,), 0.1, dtype)
            layer["norm_bias"] = _normal(next(keys), (H,), 0.1, dtype)
        elif cfg.norm == "frozen_batch":
            layer["norm_scale"] = 1 + _normal(next(keys), (H,), 0.1, dtype)
            layer["norm_bias"] = _normal(next(keys), (H,), 0.1, dtype)
        layers.append(layer)
    R, C, K = cfg.readout, cfg.n_classes, cfg.head_hidden
    return {
        "encoder": {"W": _normal(next(keys), (H, cfg.n_in), cfg.n_in ** -0.5, dtype),
                    "b": _normal(next(keys), (H,), 0.1, dtype)},
        "layers": layers,
        "readout": {"ln_scale": jnp.ones((H,), dtype), "ln_bias": jnp.zeros((H,), dtype),
                    "W": _normal(next(keys), (R, H), H ** -0.5, dtype),
                    "b": jnp.zeros((R,), dtype)},
        "head": {"W1": _normal(next(keys), (K, R), R ** -0.5, dtype), "b1": jnp.zeros((K,), dtype),
                 "W2": _normal(next(keys), (C, K), K ** -0.5, dtype), "b2": jnp.zeros((C,), dtype)},
    }


def frozen_batch_stats(key, cfg: NetConfig, dtype=jnp.float64):
    """Fixed BN statistics (constants, never trained) for norm='frozen_batch'."""
    out = []
    for k in jax.random.split(key, cfg.n_layers):
        k1, k2 = jax.random.split(k)
        out.append({"mean": 0.3 * jax.random.normal(k1, (cfg.d_model,), dtype),
                    "var": jnp.exp(0.3 * jax.random.normal(k2, (cfg.d_model,), dtype))})
    return out


def init_carry(cfg: NetConfig, dtype=jnp.float64):
    P, H = cfg.n_modes, cfg.d_model
    return [{"s_re": jnp.zeros((P,), dtype), "s_im": jnp.zeros((P,), dtype),
             "x_prev": jnp.zeros((H,), dtype)} for _ in range(cfg.n_layers)]


def _layer_norm(x, scale, bias, eps):
    mu = x.mean()
    var = ((x - mu) ** 2).mean()
    return (x - mu) / jnp.sqrt(var + eps) * scale + bias


def coefficients(layer, cfg: NetConfig):
    """Discrete (A, B_plus, B_minus); B_minus is None for the native one-tap law."""
    lam_re = layer["Lambda_re"]
    if cfg.clip_eigs:
        lam_re = jnp.minimum(lam_re, -1e-4)
    lam = lam_re + 1j * layer["Lambda_im"]
    delta = jnp.exp(layer["log_step"])
    B = layer["B_re"] + 1j * layer["B_im"]
    if cfg.prospective == "alpha":
        B = (-lam_re)[:, None] * B
    A = jnp.exp(lam * delta)
    B_bar = ((A - 1) / lam)[:, None] * B
    if cfg.prospective == "none":
        return A, B_bar, None
    corr = (cfg.horizon * delta * A)[:, None] * B
    return A, B_bar + corr, -corr


def layer_step(layer, carry, u, cfg: NetConfig, stats=None):
    if cfg.norm == "layer":
        x = _layer_norm(u, layer["norm_scale"], layer["norm_bias"], cfg.eps)
    elif cfg.norm == "frozen_batch":
        x = (u - stats["mean"]) / jnp.sqrt(stats["var"] + cfg.eps) * layer["norm_scale"] + layer["norm_bias"]
    else:
        x = u
    A, Bp, Bm = coefficients(layer, cfg)
    s_prev = carry["s_re"] + 1j * carry["s_im"]
    s = A * s_prev + Bp @ x
    if Bm is not None:
        s = s + Bm @ carry["x_prev"]
    C = layer["C_re"] + 1j * layer["C_im"]
    y = 2 * jnp.real(C @ s) + layer["D"] * x
    g = jax.nn.gelu(y, approximate=False)
    g = g * jax.nn.sigmoid(layer["glu_W"] @ g + layer["glu_b"])
    new = {"s_re": jnp.real(s), "s_im": jnp.imag(s), "x_prev": x}
    return new, u + g


def step(params, carry, u, cfg: NetConfig, stats=None):
    """One causal time step of the whole network: (carry', feature)."""
    h = params["encoder"]["W"] @ u + params["encoder"]["b"]
    new_carry = []
    for i, (layer, c) in enumerate(zip(params["layers"], carry)):
        c2, h = layer_step(layer, c, h, cfg, None if stats is None else stats[i])
        new_carry.append(c2)
    r = params["readout"]
    f = r["W"] @ _layer_norm(h, r["ln_scale"], r["ln_bias"], cfg.eps) + r["b"]
    return new_carry, f


def head(params, f):
    hd = params["head"]
    z = jax.nn.gelu(hd["W1"] @ f + hd["b1"], approximate=False)
    return hd["W2"] @ z + hd["b2"]


def features(params, u_seq, cfg: NetConfig, stats=None, carry=None):
    """All features f_1..f_T by scanning the step map (used by BPTT)."""
    carry = init_carry(cfg, u_seq.dtype) if carry is None else carry

    def body(c, u):
        c, f = step(params, c, u, cfg, stats)
        return c, f
    _, f = jax.lax.scan(body, carry, u_seq)
    return f

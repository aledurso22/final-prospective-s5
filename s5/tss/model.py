"""TSS memory layer (Zucchet et al., Eq. 19) with the S5 study's readout.

Ported from the user's independently validated general-input ("deferred")
implementation, `Codex/2026-11-26/new-chat-3/work/consolidate/tss/deferred.cpp`
(and its quotient specialisation in `transport_tss_cpu/kernels.cpp`), which the
tests execute as an oracle. Per complex cell j, with one frame as the unit of
time:

    a = 1/tau = exp(-log_tau),  d = 1 + i omega,  lambda = -a d
    A = exp(lambda),            B = (1 - A)/d          (ZOH of Eq. 19)
    h_t = A h_{t-1} + B (W x_t),   W complex (cells x n_in), learned

Trainable: log_tau, omega (dimensionless; rotation -omega/tau rad/frame) and
the complex input weights W, as in the archive. Features: (Re h_j, Im h_j)
interleaved, then the shared readout (LayerNorm -> Dense 64 -> Dense 256 ->
GELU -> dropout -> Dense 10), identical to the S5 and transport arms.

Teaching. This is IDEAL SYNCHRONIZED teaching: the readout cotangent at every
frame is the instantaneous exact one (TSS's tracking-manifold limit, Methods
before Eq. 19). The finite, continuously evolving prospective teaching of the
paper (Eq. 17 error neurons with their own time constant) is NOT implemented.

Rules: "rtrl" - the exact gradient. Training differentiates the forward map
(reverse mode); `s5.structured.rtrl` computes the same gradient online with
per-cell forward sensitivities and is verified equal to it. "spatial" - TSS
prospective spatial-only learning: the carried state is a constant in the
gradient (sensitivities restart every frame; reaching.cpp ReducedTSS spatial).

Physical time (`time_scale`, default 1 = every earlier run, unchanged). The
archive's ranges are per FRAME. On a finer clock with `time_scale` ticks per
reference frame (raw audio behind the front end: 16000 / 160 = 100 samples per
MFCC frame) the parameters keep their reference-frame meaning and one tick is
1/time_scale frame:

    a_tick = exp(-log_tau) / time_scale,  A = exp(-a_tick d),  B = (1 - A)/d

so tau (= time_scale exp(log_tau) ticks) and the rotation rate (omega a_tick
rad/tick; omega is the dimensionless rotation per time constant, NOT rescaled)
are the reference ones in physical time; the ZOH form over one tick and the
steady-state gain B/(1 - A) = W/d are unchanged. Initialisation, the clip
`LOG_TAU_BOUNDS` and the optimizer groups act on the same reference-unit
parameters and are therefore unchanged as well.

Equivalence with a native S5 ZOH layer: lambda = -(1 + i omega)/tau, Delta = 1,
B_tilde = W / tau gives exactly A = exp(Lambda Delta), B_bar = (A-1)/Lambda
B_tilde (tests/test_structured.py).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import linen as nn

from s5.norm import layer_norm

from s5.rawat_s5 import diagonal_scan_drive

RULES = ("rtrl", "spatial")
LOG_TAU_BOUNDS = (-2.0, 6.0)       #: the archive's pole clipping (model.adam)


def coefficients(log_tau, omega, W, time_scale=1.0):
    """(A (P,), B_bar (P, n)) of the executed discrete update; time_scale ticks
    per reference frame (see the module docstring)."""
    a = jnp.exp(-log_tau)
    if time_scale != 1.0:                 # 1.0: the original program, untouched
        a = a / time_scale
    d = 1. + 1j * omega
    A = jnp.exp(-a * d)
    B = (1. - A) / d
    return A, B[:, None] * (W[..., 0] + 1j * W[..., 1])


def memory(params, x, rule="rtrl", time_scale=1.0):
    """h (T, P) complex for one sequence x (T, n)."""
    A, Bbar = coefficients(params["log_tau"], params["omega"], params["W"], time_scale)
    drive = x.astype(Bbar.dtype) @ Bbar.T
    hs = diagonal_scan_drive(A, drive)
    if rule == "rtrl":
        return hs
    if rule != "spatial":
        raise ValueError(f"rule must be one of {RULES}")
    prev = jnp.concatenate([jnp.zeros_like(hs[:1]), jax.lax.stop_gradient(hs[:-1])], 0)
    rebuild = A * prev + drive
    return jax.lax.stop_gradient(hs) + rebuild - jax.lax.stop_gradient(rebuild)


def features(h):
    return jnp.stack([h.real, h.imag], -1).reshape(h.shape[0], -1)


def init_memory(key, cells, n_in, dtype=jnp.float32, tau_max=100.0):
    """Archive initialisation ('paper' range): tau log-uniform in [1, tau_max]
    frames, angular rate uniform in [-0.8, 0.8] rad/frame (omega = tau * rate),
    W ~ N(0, tau / n_in) (the archive's sqrt(tau/3) at n_in = 3)."""
    k1, k2, k3 = jax.random.split(key, 3)
    log_tau = jax.random.uniform(k1, (cells,), dtype, 0., jnp.log(tau_max))
    tau = jnp.exp(log_tau)
    omega = tau * jax.random.uniform(k2, (cells,), dtype, -.8, .8)
    W = jax.random.normal(k3, (cells, n_in, 2), dtype) * jnp.sqrt(tau / n_in)[:, None, None]
    return {"log_tau": log_tau, "omega": omega, "W": W}


class TSSClassifier(nn.Module):
    cells: int
    n_in: int = 20
    d_output: int = 10
    readout_width: int = 64
    mlp_hidden: int = 256
    mlp_dropout: float = 0.1
    training: bool = True
    rule: str = "rtrl"
    readout: str = "per_step"
    #: ticks per reference (MFCC) frame; 1.0 = every earlier configuration
    time_scale: float = 1.0

    def setup(self):
        if self.rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}")
        # one dict-valued parameter: the three leaves are initialised jointly
        # (omega and W depend on the sampled tau), as in the archive
        self.tss = self.param("tss", lambda k: init_memory(k, self.cells, self.n_in))
        self.readout_norm = layer_norm()
        self.readout_proj = nn.Dense(self.readout_width)
        self.mlp_in = nn.Dense(self.mlp_hidden)
        self.mlp_out = nn.Dense(self.d_output)
        self.drop = nn.Dropout(self.mlp_dropout, broadcast_dims=[0],
                               deterministic=not self.training)

    def __call__(self, x, integration_timesteps=None, lengths=None):
        if lengths is not None:
            raise ValueError("variable lengths are not used by this study")
        h = memory({k: v.astype(x.dtype) for k, v in self.tss.items()}, x, self.rule,
                   self.time_scale)
        z = self.readout_proj(self.readout_norm(features(h).astype(x.dtype)))
        if self.readout == "per_step":
            return self.mlp_out(self.drop(nn.gelu(self.mlp_in(z))))
        z = jnp.mean(z, axis=0)
        return self.mlp_out(self.drop(nn.gelu(self.mlp_in(z))))


BatchTSSClassifier = nn.vmap(
    TSSClassifier,
    in_axes=(0, 0, 0), out_axes=0,
    variable_axes={"params": None, "dropout": None},
    split_rngs={"params": False, "dropout": True}, axis_name="batch")


def clip_log_tau(params):
    """The archive's post-update pole clipping, applied after every step."""
    if "tss" not in params:
        return params
    t = dict(params["tss"])
    t["log_tau"] = jnp.clip(t["log_tau"], *LOG_TAU_BOUNDS)
    return {**params, "tss": t}

"""Fixed causal acoustic front end for raw 16 kHz waveforms ("envelope20").

Per sample t (no look-ahead, no trainable parameter):

    y_j  = biquad_j(x)              20 band-pass filters, 0 dB peak (RBJ), centres
                                    mel-spaced 100 Hz - 7 kHz, Q from the spacing;
                                    transposed direct form II
    e_j  = (1 - k) e_j + k |y_j|    full-wave rectifier + one-pole low-pass,
                                    k = 1 - exp(-1 / (tau fs)), tau = 10 ms
    v_j  = (log(e_j + 1e-3) - mu_j) / sd_j     per-band standardisation with
                                    TRAINING-split statistics (`fit_stats`)

Output: v_t (20,) at every sample (T = 16000 stays T = 16000). The constants
(filter coefficients, k, mu, sd) are fixed for a run and recorded with it.
Nothing upstream of the learners is trained, so no gradient enters the front
end: for transport this keeps the inputs of the lines parameter-free, the
condition of the validated identity dR/dtheta = b w.

One per-sample function (`step`) is the whole definition. `run` scans it over a
sequence for the accelerated (whole-batch) training path and the streaming
engines call it frame by frame, so both execute the same arithmetic.

Streaming state per sequence: 3 reals per band (z1, z2, e) = 60 reals.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as onp

NAME = "envelope20"
FS = 16000.0
BANDS = 20
F_LO, F_HI = 100.0, 7000.0
TAU = 0.010
FLOOR = 1e-3
STATE = 3                                   #: z1, z2, envelope per band


def _mel(f):
    return 2595.0 * onp.log10(1.0 + f / 700.0)


def _imel(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def design(n=BANDS, lo=F_LO, hi=F_HI, fs=FS, tau=TAU):
    """Filter constants in float64: centres (Hz), Q, b (n, 3), a (n, 2) = (a1, a2), k."""
    cm = onp.linspace(_mel(lo), _mel(hi), n)
    fc = _imel(cm)
    edges = _imel(onp.concatenate([[cm[0] - (cm[1] - cm[0])], cm, [cm[-1] + (cm[-1] - cm[-2])]]))
    bw = (edges[2:] - edges[:-2]) / 2
    Q = fc / bw
    w0 = 2 * onp.pi * fc / fs
    alpha = onp.sin(w0) / (2 * Q)
    a0 = 1 + alpha
    b = onp.stack([alpha, onp.zeros_like(alpha), -alpha], 1) / a0[:, None]
    a = onp.stack([-2 * onp.cos(w0), 1 - alpha], 1) / a0[:, None]
    k = 1.0 - math.exp(-1.0 / (tau * fs))
    return dict(centres_hz=fc, Q=Q, b=b, a=a, k=k)


def constants(mean, std, dtype=jnp.float32):
    """The run's fixed constants as arrays (mean / std: the training statistics)."""
    d = design()
    return dict(b=jnp.asarray(d["b"], dtype), a=jnp.asarray(d["a"], dtype),
                k=jnp.asarray(d["k"], dtype), mean=jnp.asarray(mean, dtype),
                std=jnp.asarray(std, dtype))


def init_state(batch_shape=(), dtype=jnp.float32):
    return jnp.zeros(tuple(batch_shape) + (BANDS, STATE), dtype)


def step(c, state, x):
    """One sample. x (...,) -> (new state (..., 20, 3), v (..., 20))."""
    x = x[..., None]
    z1, z2, e = state[..., 0], state[..., 1], state[..., 2]
    b, a = c["b"], c["a"]
    y = b[:, 0] * x + z1
    z1 = b[:, 1] * x - a[:, 0] * y + z2
    z2 = b[:, 2] * x - a[:, 1] * y
    e = e + c["k"] * (jnp.abs(y) - e)
    v = (jnp.log(e + FLOOR) - c["mean"]) / c["std"]
    return jnp.stack([z1, z2, e], -1), v


def log_envelope(c, x):
    """Unstandardised log envelopes of x (T,) -> (T, 20) (statistics pass)."""
    c0 = dict(c, mean=jnp.zeros_like(c["mean"]), std=jnp.ones_like(c["std"]))
    return run(c0, x)


def run(c, x, unroll=1):
    """x (T,) or (T, 1) one sequence -> v (T, 20). unroll: `lax.scan`
    unrolling, an execution option only (1 = the original program)."""
    x = x.reshape(x.shape[0])

    def body(s, xt):
        return step(c, s, xt)
    _, v = jax.lax.scan(body, init_state((), x.dtype), x, unroll=unroll)
    return v


def run_batch(c, x, unroll=1):
    """x (B, T, 1) or (B, T) -> (B, T, 20); no gradient flows through."""
    x = jax.lax.stop_gradient(x)
    return jax.vmap(lambda s: run(c, s, unroll))(x.reshape(x.shape[0], x.shape[1]))


def fit_stats(X, batch=512):
    """Per-band mean and std of log(e + floor) over every sample of the TRAINING
    array X (N, T, 1) (float32 front end, float64 accumulation)."""
    c = constants(onp.zeros(BANDS), onp.ones(BANDS))
    f = jax.jit(jax.vmap(lambda s: run(c, s)))
    n, s1, s2 = 0, onp.zeros(BANDS), onp.zeros(BANDS)
    for i in range(0, X.shape[0], batch):
        v = onp.asarray(f(jnp.asarray(onp.asarray(X[i:i + batch], onp.float32)[..., 0])), onp.float64)
        n += v.shape[0] * v.shape[1]
        s1 += v.sum((0, 1))
        s2 += (v * v).sum((0, 1))
    mean = s1 / n
    return mean, onp.sqrt(onp.maximum(s2 / n - mean * mean, 0.0))


def map_batches(c, X, fn, batch=512):
    """Apply fn to front-end outputs of X (N, T, 1) in batches; returns the list."""
    f = jax.jit(lambda x: run_batch(c, x))
    return [fn(onp.asarray(f(jnp.asarray(onp.asarray(X[i:i + batch], onp.float32)))))
            for i in range(0, X.shape[0], batch)]


def describe(mean=None, std=None):
    d = design()
    out = dict(name=NAME, fs=FS, bands=BANDS, f_lo=F_LO, f_hi=F_HI, tau_s=TAU, floor=FLOOR,
               centres_hz=[float(v) for v in d["centres_hz"]], Q=[float(v) for v in d["Q"]],
               k=float(d["k"]), trainable_parameters=0,
               fixed_constants=BANDS * 5 + 1 + 2 * BANDS,
               streaming_state_per_sequence=BANDS * STATE,
               flops_per_sample=BANDS * 16,
               definition="20 RBJ band-pass biquads (DF2T) -> |.| -> one-pole low-pass "
                          "(tau 10 ms) -> log(. + 1e-3) -> training-split standardisation")
    if mean is not None:
        out.update(mean=[float(v) for v in mean], std=[float(v) for v in std],
                   statistics="every sample of the training split")
    return out


class WithFrontend:
    """A learner preceded by the fixed front end. Forwards `init`, `apply` and
    every attribute to the wrapped flax module, so its parameter tree, its
    objective and every caller stay unchanged; only the first positional input
    (the raw waveform, (B, T, 1) batched or (T, 1) single) is replaced by the
    front-end output before the module sees it."""

    def __init__(self, inner, consts, batched, unroll=1):
        self.__dict__.update(inner=inner, frontend=consts, batched=batched, unroll=unroll)

    def _fe(self, x):
        if self.batched:
            return run_batch(self.frontend, x, self.unroll)
        return run(self.frontend, x, self.unroll)

    def init(self, rngs, *args, **kw):
        if args:
            args = (self._fe(args[0]),) + args[1:]
        return self.inner.init(rngs, *args, **kw)

    def apply(self, variables, *args, **kw):
        if args:
            args = (self._fe(args[0]),) + args[1:]
        return self.inner.apply(variables, *args, **kw)

    def __getattr__(self, name):
        return getattr(self.__dict__["inner"], name)


def unwrap(model):
    """(inner module, front-end constants or None)."""
    if isinstance(model, WithFrontend):
        return model.inner, model.frontend
    return model, None

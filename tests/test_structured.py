"""Exact structured forward sensitivities (TSS and single-layer native S5) against
reverse-mode differentiation of the SAME flax forward computations.

    JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -m pytest tests/test_structured.py -q
    JAX_ENABLE_X64=0 JAX_PLATFORMS=cpu python -m pytest tests/test_structured.py -q
"""
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.gp import rawat_benchmark as RB
from s5.ssm import discretize_zoh
from s5.structured import rtrl as SR
from s5.tss import model as TM

X64 = jax.config.read("jax_enable_x64")
DT = jnp.float64 if X64 else jnp.float32
# float64 is the exactness gate. In float32 the sequential stream and XLA's
# parallel associative scan round slow poles (|A| ~ 1, tau up to 100 frames)
# differently over 161 frames: measured 5.2e-4 relative (TSS, 32 cells, real
# MFCC, 2026-12-01); recorded in docs/TRANSPORT_SPEECH.md, not a defect.
EXACT = 1e-11 if X64 else 2e-3
f64 = pytest.mark.skipif(not X64, reason="float64 exactness gate")
CACHE = os.environ.get("SC_CACHE")


def _rel(a, b):
    fa, fb = (jax.flatten_util.ravel_pytree(t)[0] for t in (a, b))
    return float(jnp.linalg.norm(fa - fb) / jnp.linalg.norm(fb))


def _data(B=3, T=161, seed=0, real=False):
    if real and CACHE:
        X = np.load(os.path.join(CACHE, "train_x.npy"), mmap_mode="r")
        Y = np.load(os.path.join(CACHE, "train_y.npy"), mmap_mode="r")
        return jnp.asarray(np.asarray(X[:B]), DT), jnp.asarray(np.asarray(Y[:B]))
    return (jax.random.normal(jax.random.PRNGKey(seed), (B, T, 20), DT),
            jnp.arange(B) % 10)


def _cast(t):
    return jax.tree_util.tree_map(lambda a: a.astype(DT), t)


def _ad_loss(model, params, x, y):
    logits = model.apply({"params": params}, x, jnp.ones(x.shape[:2]), None)
    return RB.objective_loss(logits, y, "per_step", 0.1)[0]


# -- TSS ---------------------------------------------------------------------------

def _tss(cells, x):
    m = TM.BatchTSSClassifier(cells=cells, training=False)
    v = m.init({"params": jax.random.PRNGKey(cells)}, x[:1], jnp.ones(x[:1].shape[:2]), None)
    return m, _cast(v["params"])


@pytest.mark.parametrize("cells,real", [(1, False), (8, False), (32, True)])
def test_tss_structured_rtrl_equals_reverse_mode(cells, real):
    x, y = _data(real=real)
    m, p = _tss(cells, x)
    l_ad, g_ad = jax.value_and_grad(lambda q: _ad_loss(m, q, x, y))(p)
    l, gr, gp = SR.batch_grad(SR.tss_problem(), SR.tss_split, p, x, y)
    g = SR.tss_join(gr, gp)
    assert abs(float(l - l_ad)) < EXACT * abs(float(l_ad))
    assert _rel(g, g_ad) < EXACT
    for k in ("log_tau", "omega", "W"):
        assert _rel(g["tss"][k], g_ad["tss"][k]) < EXACT * 10, k


def test_tss_spatial_is_a_genuine_truncation():
    x, y = _data(T=60)
    m, p = _tss(6, x)
    ms = TM.BatchTSSClassifier(cells=6, training=False, rule="spatial")
    g = jax.grad(lambda q: _ad_loss(m, q, x, y))(p)
    gs = jax.grad(lambda q: _ad_loss(ms, q, x, y))(p)
    assert _rel({k: v for k, v in gs.items() if k != "tss"},
                {k: v for k, v in g.items() if k != "tss"}) < EXACT
    assert _rel(gs["tss"], g["tss"]) > 1e-2


@f64
def test_tss_spatial_equals_one_step_sensitivities():
    """Spatial = sensitivities restarted every frame (ReducedTSS spatial)."""
    x, y = _data(B=1, T=40)
    m, p = _tss(4, x)
    ms = TM.BatchTSSClassifier(cells=4, training=False, rule="spatial")
    gs = jax.grad(lambda q: _ad_loss(ms, q, x, y))(p)["tss"]
    # one-step sensitivities by hand: d s_t = dA s_{t-1} + dB z_t, contracted
    prob = SR.tss_problem()
    rec, post = SR.tss_split(p)
    A, Bbar = prob["coef"](rec)
    h = TM.memory(rec, x[0])
    prev = jnp.concatenate([jnp.zeros_like(h[:1]), h[:-1]])

    def loss_from_states(hh):
        f = jnp.stack([hh.real, hh.imag], -1).reshape(hh.shape[0], -1)
        lg = jax.vmap(lambda v: SR.readout_logits(post, v))(f)
        return RB.objective_loss(lg[None], y, "per_step", 0.1)[0]
    gh = jax.grad(lambda hr, hi: loss_from_states(hr + 1j * hi), argnums=(0, 1))(h.real, h.imag)
    for k in ("log_tau", "omega"):
        _, (dA, dB) = jax.jvp(prob["coef"], (rec,), (SR._ones_like_key(rec, k),))
        sig = dA * prev + x[0].astype(dB.dtype) @ dB.T
        mine = (gh[0] * sig.real + gh[1] * sig.imag).sum(0)
        np.testing.assert_allclose(mine, gs[k], rtol=1e-10, atol=1e-13)


@f64
def test_tss_memory_is_an_s5_zoh_layer():
    """lambda = -(1 + i omega)/tau, Delta = 1, B_tilde = W/tau reproduce the TSS map."""
    p = TM.init_memory(jax.random.PRNGKey(4), 7, 5, jnp.float64)
    A, Bbar = TM.coefficients(p["log_tau"], p["omega"], p["W"])
    tau = jnp.exp(p["log_tau"])
    Lam = -(1 + 1j * p["omega"]) / tau
    Wc = p["W"][..., 0] + 1j * p["W"][..., 1]
    A2, B2 = discretize_zoh(Lam, Wc / tau[:, None], jnp.ones(7))
    np.testing.assert_allclose(A, A2, rtol=1e-13)
    np.testing.assert_allclose(Bbar, B2, rtol=1e-12)


def test_coefficients_are_diagonal_in_the_modes():
    """The premise of per-mode sensitivities: mode p depends only on its own
    pole parameters (and its own input row)."""
    p = TM.init_memory(jax.random.PRNGKey(2), 5, 3, DT)
    JA = jax.jacfwd(lambda lt: TM.coefficients(lt, p["omega"], p["W"])[0], holomorphic=False)(
        p["log_tau"].astype(DT))
    off = JA - jnp.diag(jnp.diag(JA))
    assert float(jnp.abs(off).max()) == 0.0


# -- single-layer native S5 with a fixed input projection --------------------------

def _s5(x, d=16, P=16):
    kw = dict(learning="full", objective="per_step", norm="layer", final_norm="layer")
    m = RB.build_model("native_s5", d, P, 1, False, **kw)
    v = m.init({"params": jax.random.PRNGKey(1), "dropout": jax.random.PRNGKey(2)},
               x[:1], jnp.ones(x[:1].shape[:2]), None)
    return m, _cast(v["params"])


@pytest.mark.parametrize("d,P,real", [(16, 16, False), (16, 32, False), (64, 64, True)])
def test_s5_structured_rtrl_equals_reverse_mode(d, P, real):
    x, y = _data(real=real)
    m, p = _s5(x, d, P)
    l_ad, g_ad = jax.value_and_grad(lambda q: _ad_loss(m, q, x, y))(p)
    l, gr, gp = SR.batch_grad(SR.s5_native_problem(p), SR.s5_split, p, x, y)
    assert abs(float(l - l_ad)) < EXACT * abs(float(l_ad))
    seq = g_ad["encoder"]["layers_0"]["seq"]
    for k in ("Lambda_re", "Lambda_im", "log_step", "B"):
        assert _rel(gr[k], seq[k]) < EXACT * 10, k
    for k in ("C", "D"):
        assert _rel(gp[k], seq[k]) < EXACT, k
    assert _rel(gp["out2"], g_ad["encoder"]["layers_0"]["out2"]) < EXACT
    for k in SR.READOUT:
        assert _rel(gp[k], g_ad[k]) < EXACT, k


def test_streaming_engine_keeps_no_time_indexed_buffer():
    """Compiled temporary memory per FRAME (the slope over T = 161, 322, 644), so
    fixed, backend-dependent compiler allocations cancel. The stream may grow by
    copies of the input sequence (at most 2.5 input frames per frame); reverse
    mode must keep at least the complex state of every frame (B x P x 2 reals),
    and does. A ratio test (first version) is backend-dependent: on the RTX 4090
    a fixed allocation made BPTT grow only 2.3x for 4x T (gate 2026-12-02)."""
    B, P = 4, 16

    def temp(T, which):
        x, y = _data(B=4, T=T)
        if which == "tss":
            m, p = _tss(16, x)
            f = lambda q: SR.batch_grad(SR.tss_problem(), SR.tss_split, q, x, y)
        else:
            m, p = _tss(16, x)
            f = jax.grad(lambda q: _ad_loss(m, q, x, y))
        ma = jax.jit(f).lower(p).compile().memory_analysis()
        return None if ma is None else ma.temp_size_in_bytes
    Ts = (161, 322, 644)
    s = [temp(T, "tss") for T in Ts]
    b = [temp(T, "bptt") for T in Ts]
    if None in s + b:
        pytest.skip("backend has no memory analysis")
    item = jnp.dtype(DT).itemsize
    slope = lambda m: (m[2] - m[0]) / (Ts[2] - Ts[0])            # bytes per frame
    input_frame = B * 20 * item
    state_frame = B * P * 2 * item
    assert slope(s) <= 2.5 * input_frame, (s, slope(s), input_frame)
    assert slope(b) >= state_frame, (b, slope(b), state_frame)
    assert slope(b) >= 10 * slope(s) + state_frame, (s, b)

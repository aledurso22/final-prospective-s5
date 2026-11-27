"""Exact forward sensitivities vs BPTT on small causal S5 networks.

    JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -m pytest tests/test_online_gradients.py -q
    JAX_ENABLE_X64=0 JAX_PLATFORMS=cpu python -m pytest tests/test_online_gradients.py -q

Float64 tests are the exactness gate (machine precision). The float32 run checks
that the same code is usable at training precision and records its tolerance.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from s5.online import estimators as E
from s5.online import metrics as M
from s5.online import network as N
from s5.online import objectives as O

X64 = jax.config.read("jax_enable_x64")
DT = jnp.float64 if X64 else jnp.float32
EXACT = 1e-12 if X64 else 2e-4
f64 = pytest.mark.skipif(not X64, reason="float64 exactness gate")

CASES = [(p, n) for p in ("none", "alpha", "direct") for n in ("layer", "frozen_batch", "none")]


def _setup(prospective="alpha", norm="layer", T=12, seed=0, **kw):
    cfg = N.NetConfig(prospective=prospective, norm=norm, clip_eigs=True, **kw)
    th = N.init_params(jax.random.PRNGKey(seed), cfg, DT)
    st = N.frozen_batch_stats(jax.random.PRNGKey(seed + 1), cfg, DT) if norm == "frozen_batch" else None
    u = jax.random.normal(jax.random.PRNGKey(seed + 2), (T, cfg.n_in), DT)
    return cfg, th, st, u


@pytest.mark.parametrize("prospective,norm", CASES)
@pytest.mark.parametrize("objective", O.OBJECTIVES)
def test_exact_online_sensitivities_equal_bptt(prospective, norm, objective):
    cfg, th, st, u = _setup(prospective, norm)
    obj = O.make(objective, cfg.n_classes)
    ref = E.bptt(th, u, 1, cfg, obj, st)
    for name in ("forward_mode", "rtrl"):
        rep = M.compare(E.ESTIMATORS[name](th, u, 1, cfg, obj, st), ref)
        assert rep["all"]["rel_err"] < EXACT, (name, rep["all"])
        # learned poles and the prospective input path are covered explicitly
        assert rep["poles"]["rel_err"] < EXACT and rep["poles"]["ref_norm"] > 0
        assert rep["input_B"]["rel_err"] < EXACT


@pytest.mark.parametrize("prospective,norm", CASES)
@pytest.mark.parametrize("objective", O.OBJECTIVES)
def test_spatial_online_equals_stopgrad_surrogate(prospective, norm, objective):
    cfg, th, st, u = _setup(prospective, norm)
    obj = O.make(objective, cfg.n_classes)
    rep = M.compare(E.ESTIMATORS["spatial_online"](th, u, 1, cfg, obj, st),
                    E.spatial_stopgrad(th, u, 1, cfg, obj, st))
    assert rep["all"]["rel_err"] < EXACT


@f64
def test_spatial_only_is_a_genuine_truncation():
    cfg, th, st, u = _setup("alpha", "layer", T=20)
    obj = O.make("per_step", cfg.n_classes)
    rep = M.compare(E.spatial_stopgrad(th, u, 1, cfg, obj, st), E.bptt(th, u, 1, cfg, obj, st))
    assert rep["poles"]["rel_err"] > 1e-3          # temporal credit is really missing
    # the head sees no recurrence of its own, so its gradient is exact under truncation
    assert rep["readout_head"]["rel_err"] < 1e-12


@f64
def test_bptt_matches_finite_differences():
    cfg, th, st, u = _setup("alpha", "layer", T=8)
    obj = O.make("pooled_features", cfg.n_classes)
    flat, unravel = jax.flatten_util.ravel_pytree(th)
    loss = lambda v: obj.loss(unravel(v), N.features(unravel(v), u, cfg, st), 1)
    g = jax.flatten_util.ravel_pytree(E.bptt(th, u, 1, cfg, obj, st))[0]
    rng = np.random.default_rng(0)
    for _ in range(4):
        d = jnp.asarray(rng.standard_normal(flat.size))
        eps = 1e-6
        fd = (loss(flat + eps * d) - loss(flat - eps * d)) / (2 * eps)
        assert abs(float(fd - g @ d)) < 1e-7 * max(1.0, abs(float(fd)))


@f64
def test_prospective_layer_equals_explicit_two_tap_law():
    """The carried delayed input reproduces h_t = A h + B+ x_t + B- x_{t-1}, x_{-1} = 0."""
    cfg = N.NetConfig(prospective="alpha", norm="none", n_layers=1)
    th = N.init_params(jax.random.PRNGKey(3), cfg)
    layer = th["layers"][0]
    x = jax.random.normal(jax.random.PRNGKey(4), (9, cfg.d_model))
    A, Bp, Bm = N.coefficients(layer, cfg)
    lam = jnp.minimum(layer["Lambda_re"], -1e-4) + 1j * layer["Lambda_im"]
    delta = jnp.exp(layer["log_step"])
    Bc = (-lam.real)[:, None] * (layer["B_re"] + 1j * layer["B_im"])
    np.testing.assert_allclose(Bp, ((A - 1) / lam)[:, None] * Bc + (5 * delta * A)[:, None] * Bc, rtol=1e-13)
    np.testing.assert_allclose(Bm, -(5 * delta * A)[:, None] * Bc, rtol=1e-13)
    carry, h, prev = N.init_carry(cfg)[0], jnp.zeros(cfg.n_modes, complex), jnp.zeros(cfg.d_model)
    for t in range(x.shape[0]):
        carry, _ = N.layer_step(layer, carry, x[t], cfg)
        h = A * h + Bp @ x[t] + Bm @ prev
        prev = x[t]
        np.testing.assert_allclose(carry["s_re"] + 1j * carry["s_im"], h, rtol=1e-12, atol=1e-14)


@f64
def test_alpha_gain_ties_input_to_learned_pole():
    """d/dRe(Lambda) of the alpha-P input path is nonzero and differs from native."""
    cfg_a, th, st, u = _setup("alpha", "none")
    cfg_n = N.NetConfig(prospective="none", norm="none", clip_eigs=True)
    obj = O.make("per_step", cfg_a.n_classes)
    ga = E.ESTIMATORS["rtrl"](th, u, 1, cfg_a, obj, st)["layers"][0]["Lambda_re"]
    gn = E.ESTIMATORS["rtrl"](th, u, 1, cfg_n, obj, st)["layers"][0]["Lambda_re"]
    assert float(jnp.linalg.norm(ga - gn)) > 1e-6 * float(jnp.linalg.norm(gn))


def test_batch_gradient_is_mean_of_sequences():
    cfg, th, st, _ = _setup("alpha", "layer")
    u = jax.random.normal(jax.random.PRNGKey(9), (3, 7, cfg.n_in), DT)
    y = jnp.array([0, 2, 1])
    obj = O.make("per_step", cfg.n_classes)
    gb = E.batch_gradient("rtrl", th, u, y, cfg, obj, st)
    ref = jax.tree_util.tree_map(lambda *g: sum(g) / 3,
                                 *[E.bptt(th, u[i], y[i], cfg, obj, st) for i in range(3)])
    assert M.compare(gb, ref)["all"]["rel_err"] < EXACT


def test_unknown_options_are_refused():
    with pytest.raises(ValueError):
        N.NetConfig(prospective="alpha", clip_eigs=False)
    with pytest.raises(ValueError):
        N.NetConfig(norm="batch")          # training-mode BN has no causal online form
    with pytest.raises(ValueError):
        O.make("mean_features_typo", 3)

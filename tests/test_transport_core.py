"""Transport lines inside the Speech Commands classifier: exactness without the oracle.

    JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -m pytest tests/test_transport_core.py -q
    JAX_ENABLE_X64=0 JAX_PLATFORMS=cpu python -m pytest tests/test_transport_core.py -q

Float64 is the exactness gate; float32 records the training-precision agreement.
Set SC_CACHE to a speaker-disjoint MFCC cache to include the real-data checks.
"""
import os

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from s5.transport import line as TL
from s5.transport import model as TM

X64 = jax.config.read("jax_enable_x64")
DT = jnp.float64 if X64 else jnp.float32
EXACT = 1e-11 if X64 else 2e-4
f64 = pytest.mark.skipif(not X64, reason="float64 exactness gate")
CACHE = os.environ.get("SC_CACHE")


def _inputs(U, T=161, n_in=20, seed=0, scale=1.0):
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)
    x = scale * jax.random.normal(k1, (T, n_in), DT)
    P = TL.init_projection(k2, U, n_in, DT)
    theta = TL.init_theta(k3, U, DT)
    return x, P, theta


@f64
@pytest.mark.parametrize("U", [1, 3])
def test_registers_are_the_steering_derivatives(U):
    """l = h_theta / K and w = K h + h_thetatheta / K, recovered from R and b w."""
    x, P, theta = _inputs(U, T=60)
    X, Y = TL.project(x, P)
    chi = jnp.arctan2(Y[0], X[0])

    def fields(th):
        feat, resp = TL.run(th, X, Y, registers=3)
        phi = TL.WIND * th + chi
        a, s = jnp.cos(phi)[None, :, None], jnp.sin(phi)[None, :, None]
        R0, R1 = feat[..., 0::2], feat[..., 1::2]
        h, l = a * R0 + s * R1, -s * R0 + a * R1
        w = -s * resp[..., 0::2] + a * resp[..., 1::2]
        return h, l, w
    h, l, w = fields(theta)
    h_t = jnp.einsum("tukv,uv->tuk", jax.jacfwd(lambda th: fields(th)[0])(theta), jnp.eye(U))
    h_tt = jnp.einsum("tukvz,uv,uz->tuk",
                      jax.jacfwd(jax.jacfwd(lambda th: fields(th)[0]))(theta), jnp.eye(U), jnp.eye(U))
    np.testing.assert_allclose(l, h_t / TL.WIND, atol=1e-12)
    np.testing.assert_allclose(w, TL.WIND * h + h_tt / TL.WIND, atol=1e-11)
    assert float(jnp.abs(h_t).max()) > 1e-2


def _model(U, rule, readout="per_step", dropout=0.1):
    return TM.BatchTransportClassifier(lines=U, rule=rule, readout=readout, training=True,
                                       mlp_dropout=dropout, projection_seed=5)


def _loss(model, params, x, y, rng, objective):
    from experiments.gp.rawat_benchmark import objective_loss
    logits = model.apply({"params": params}, x, jnp.ones(x.shape[:2]), None, rngs={"dropout": rng})
    return objective_loss(logits, y, objective, 0.1)[0]


def _init(U, B=3, T=161, seed=0):
    x = jax.random.normal(jax.random.PRNGKey(seed), (B, T, 20), DT)
    y = jnp.arange(B) % 10
    v = _model(U, "full").init({"params": jax.random.PRNGKey(1), "dropout": jax.random.PRNGKey(2)},
                               x, jnp.ones(x.shape[:2]), None)
    params = jax.tree_util.tree_map(lambda a: a.astype(DT), v["params"])
    return params, x, y


def _rel(a, b):
    fa, fb = (jax.flatten_util.ravel_pytree(t)[0] for t in (a, b))
    return float(jnp.linalg.norm(fa - fb) / jnp.linalg.norm(fb))


@pytest.mark.parametrize("U", [1, 4, 16])
@pytest.mark.parametrize("objective", ["per_step", "pooled_features", "pooled_logits"])
def test_exact_online_equals_bptt_in_the_classifier(U, objective):
    params, x, y = _init(U)
    readout = "pooled_features" if objective == "pooled_features" else "per_step"
    rng = jax.random.PRNGKey(9)
    g = {r: jax.grad(lambda p: _loss(_model(U, r, readout), p, x, y, rng, objective))(params)
         for r in TL.RULES}
    assert _rel(g["online"], g["full"]) < EXACT
    assert _rel(g["online"]["steering"], g["full"]["steering"]) < EXACT
    # the readout gradients are identical because the forward values are identical
    assert _rel({k: v for k, v in g["current"].items() if k != "steering"},
                {k: v for k, v in g["full"].items() if k != "steering"}) < EXACT
    # current-write-only is a genuine approximation of the steering gradient
    assert _rel(g["current"]["steering"], g["full"]["steering"]) > 1e-3


@f64
def test_bptt_matches_finite_differences_on_steering():
    params, x, y = _init(4, B=2, T=80)
    rng = jax.random.PRNGKey(3)
    m = _model(4, "full")
    f = lambda th: _loss(m, dict(params, steering=th), x, y, rng, "per_step")
    g = jax.grad(f)(params["steering"])
    for i in range(4):
        e = jnp.zeros(4).at[i].set(1e-6)
        fd = (f(params["steering"] + e) - f(params["steering"] - e)) / 2e-6
        assert abs(float(fd - g[i])) < 1e-7 * max(1., abs(float(fd)))


@pytest.mark.parametrize("U", [2, 8])
def test_streaming_rule_equals_custom_vjp(U):
    """The O(1)-in-time implementation gives the same loss and gradient."""
    params, x, y = _init(U, B=2)
    m = _model(U, "online", dropout=0.0)
    ref_l, ref_g = jax.value_and_grad(
        lambda p: _loss(m, p, x, y, jax.random.PRNGKey(0), "per_step"))(params)
    P = TL.init_projection(jax.random.PRNGKey(5), U, 20, DT)
    lg = [TM.streaming_grad(params, x[i], y[i], {}, P) for i in range(x.shape[0])]
    loss = sum(l for l, _ in lg) / len(lg)
    grads = jax.tree_util.tree_map(lambda *a: sum(a) / len(a), *[g for _, g in lg])
    assert abs(float(loss - ref_l)) < EXACT * abs(float(ref_l))
    assert _rel(grads, ref_g) < EXACT


def test_unit_circle_map_keeps_the_courant_number_admissible():
    """Any input magnitude lands on the validated domain c in [0.48/1.52, 1]."""
    for scale in (1e-3, 1., 50.):
        x, P, theta = _inputs(6, scale=scale, seed=int(scale * 7) + 1)
        X, Y = TL.project(x, P)
        np.testing.assert_allclose(X ** 2 + Y ** 2, 1., atol=1e-5)
        c = TL.clock(theta[None, :], X, Y)[0]
        assert float(c.min()) >= .48 / 1.52 - 1e-6 and float(c.max()) <= 1 + 1e-6


def test_projection_is_constant_and_only_steering_and_readout_train():
    params, x, _ = _init(4)
    names = set(params)
    assert names == {"steering", "readout_norm", "readout_proj", "mlp_in", "mlp_out"}
    counts = TM.count_params(params)
    assert counts["steering"] == 4
    assert counts["total"] == 4 + 2 * 96 + 96 * 64 + 64 + 64 * 256 + 256 + 256 * 10 + 10


@pytest.mark.skipif(not CACHE, reason="SC_CACHE not set")
def test_real_mfcc_sequences_stay_bounded():
    """161-frame standardised MFCC sequences: bounded registers, exact credit."""
    X = np.load(os.path.join(CACHE, "train_x.npy"), mmap_mode="r")
    x = jnp.asarray(np.asarray(X[:16]), DT)
    U = 16
    P = TL.init_projection(jax.random.PRNGKey(0), U, 20, DT)
    theta = TL.init_theta(jax.random.PRNGKey(1), U, DT)
    feat, resp = jax.vmap(lambda s: TL.run(theta, *TL.project(s, P)))(x)
    assert bool(jnp.all(jnp.isfinite(feat))) and bool(jnp.all(jnp.isfinite(resp)))
    assert float(jnp.abs(feat).max()) < 5 and float(jnp.abs(resp).max()) < 100

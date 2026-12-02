"""Fixed per-line clock multipliers beta (c = beta c_original) in the transport lines.

    JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -m pytest tests/test_transport_clock_scale.py -q
    JAX_ENABLE_X64=0 JAX_PLATFORMS=cpu python -m pytest tests/test_transport_clock_scale.py -q

beta is a constant, not a parameter: the three registers must remain the exact
steering derivatives, the exact online rule must equal BPTT through the
two-register program, the streaming implementation must equal both, and
beta = None must be the original learner bit for bit. Float64 is the exactness
gate; float32 records the training-precision agreement (same tolerances as
tests/test_transport_core.py and tests/test_streaming_training.py).
"""
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.gp import rawat_benchmark as RB
from s5 import streaming_training as ST
from s5.transport import line as TL
from s5.transport import model as TM

X64 = jax.config.read("jax_enable_x64")
DT = jnp.float64 if X64 else jnp.float32
EXACT = 1e-11 if X64 else 2e-4
STREAM = 1e-10 if X64 else 3e-3
f64 = pytest.mark.skipif(not X64, reason="float64 exactness gate")

#: the four prepared configurations (runner --clock_scale specs)
SPECS = ["1/2", "1/4", "1/8", "1,1/2,1/4,1/8"]


def _rel(a, b):
    fa, fb = (jax.flatten_util.ravel_pytree(t)[0] for t in (a, b))
    return float(jnp.linalg.norm(fa - fb) / jnp.linalg.norm(fb))


def _inputs(U, T=161, seed=0):
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)
    x = jax.random.normal(k1, (T, 20), DT)
    P = TL.init_projection(k2, U, 20, DT)
    return x, P, TL.init_theta(k3, U, DT)


def test_parse_clock_scale():
    assert TL.parse_clock_scale(None, 20) is None
    assert TL.parse_clock_scale("1/4", 3) == (0.25,) * 3
    b = TL.parse_clock_scale("1,1/2,1/4,1/8", 20)
    assert len(b) == 20 and b[:5] == (1.0, 0.5, 0.25, 0.125, 1.0)
    assert all(b.count(v) == 5 for v in (1.0, 0.5, 0.25, 0.125))
    for bad in ("0", "2", "-1/2", "1,1/2,1/4"):
        with pytest.raises(ValueError):
            TL.parse_clock_scale(bad, 20)


def test_beta_one_reproduces_the_original_clock():
    """beta = None executes the original program (no multiplication; the C++
    oracle suite covers it). beta = 1 multiplies by one: the clock coefficients
    are bitwise identical, and the compiled scan differs only by XLA's operand
    fusion (a few ulp of the feature scale)."""
    x, P, theta = _inputs(5)
    X, Y = TL.project(x, P)
    q0, q1 = TL.clock(theta, X[3], Y[3]), TL.clock(theta, X[3], Y[3], beta=jnp.ones(5, DT))
    assert all(bool(jnp.all(a == b)) for a, b in zip(q0, q1))
    f0, r0 = TL.run(theta, X, Y, 3)
    f1, r1 = TL.run(theta, X, Y, 3, beta=jnp.ones(5, DT))
    ulp = float(jnp.finfo(DT).eps)
    assert float(jnp.abs(f0 - f1).max()) <= 8 * ulp * float(jnp.abs(f0).max())
    assert float(jnp.abs(r0 - r1).max()) <= 8 * ulp * float(jnp.abs(r0).max())


@pytest.mark.parametrize("spec", SPECS)
def test_courant_number_is_scaled_inside_the_admissible_range(spec):
    U = 4
    x, P, theta = _inputs(U, seed=3)
    X, Y = TL.project(x, P)                      # unit circle: the extreme |a| = 1 case
    beta = jnp.asarray(TL.parse_clock_scale(spec, U), DT)
    c0, d0, dd0 = (TL.clock(theta[None], X, Y)[i] for i in (0, 3, 6))
    c, d, dd = (TL.clock(theta[None], X, Y, beta=beta[None])[i] for i in (0, 3, 6))
    np.testing.assert_allclose(c, beta * c0, rtol=1e-6)
    np.testing.assert_allclose(d, beta * d0, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(dd, beta * dd0, rtol=1e-6, atol=1e-7)
    lo, hi = beta * .48 / 1.52, beta
    assert bool(jnp.all(c >= lo - 1e-6)) and bool(jnp.all(c <= hi + 1e-6))


@f64
@pytest.mark.parametrize("beta", [0.5, 0.125])
def test_registers_remain_the_steering_derivatives(beta):
    """l = h_theta / K and w = K h + h_thetatheta / K with the scaled clock."""
    U = 3
    x, P, theta = _inputs(U, T=80)
    X, Y = TL.project(x, P)
    b = jnp.full((U,), beta, DT)
    chi = jnp.arctan2(Y[0], X[0])

    def fields(th):
        feat, resp = TL.run(th, X, Y, registers=3, beta=b)
        phi = TL.WIND * th + chi
        a, s = jnp.cos(phi)[None, :, None], jnp.sin(phi)[None, :, None]
        R0, R1 = feat[..., 0::2], feat[..., 1::2]
        return a * R0 + s * R1, -s * R0 + a * R1, -s * resp[..., 0::2] + a * resp[..., 1::2]
    h, l, w = fields(theta)
    h_t = jnp.einsum("tukv,uv->tuk", jax.jacfwd(lambda th: fields(th)[0])(theta), jnp.eye(U))
    h_tt = jnp.einsum("tukvz,uv,uz->tuk",
                      jax.jacfwd(jax.jacfwd(lambda th: fields(th)[0]))(theta), jnp.eye(U), jnp.eye(U))
    np.testing.assert_allclose(l, h_t / TL.WIND, atol=1e-12)
    np.testing.assert_allclose(w, TL.WIND * h + h_tt / TL.WIND, atol=1e-11)
    assert float(jnp.abs(h_t).max()) > 1e-3


def _model(U, rule, spec, dropout=0.1, batched=True):
    cls = TM.BatchTransportClassifier if batched else TM.TransportClassifier
    return cls(lines=U, rule=rule, readout="per_step", training=True, mlp_dropout=dropout,
               projection_seed=5, clock_scale=TL.parse_clock_scale(spec, U))


def _loss(model, p, x, y, rng):
    logits = model.apply({"params": p}, x, jnp.ones(x.shape[:2]), None, rngs={"dropout": rng})
    return RB.objective_loss(logits, y, "per_step", 0.1)[0]


def _init(U, spec, B=3, T=161):
    x = jax.random.normal(jax.random.PRNGKey(0), (B, T, 20), DT)
    y = jnp.arange(B) % 10
    v = _model(U, "full", spec).init({"params": jax.random.PRNGKey(1),
                                      "dropout": jax.random.PRNGKey(2)}, x, jnp.ones((B, T)), None)
    return jax.tree_util.tree_map(lambda a: a.astype(DT), v["params"]), x, y


@pytest.mark.parametrize("spec", SPECS)
def test_exact_online_equals_bptt(spec):
    U = 8
    params, x, y = _init(U, spec)
    rng = jax.random.PRNGKey(9)
    g = {r: jax.grad(lambda p: _loss(_model(U, r, spec), p, x, y, rng))(params) for r in TL.RULES}
    assert _rel(g["online"], g["full"]) < EXACT
    assert _rel(g["online"]["steering"], g["full"]["steering"]) < EXACT
    assert _rel(g["current"]["steering"], g["full"]["steering"]) > 1e-3


@f64
@pytest.mark.parametrize("spec", ["1/8", "1,1/2,1/4,1/8"])
def test_bptt_matches_finite_differences(spec):
    U = 4
    params, x, y = _init(U, spec, B=2, T=120)
    m = _model(U, "full", spec)
    f = lambda th: _loss(m, dict(params, steering=th), x, y, jax.random.PRNGKey(3))
    g = jax.grad(f)(params["steering"])
    for i in range(U):
        e = jnp.zeros(U).at[i].set(1e-6)
        fd = (f(params["steering"] + e) - f(params["steering"] - e)) / 2e-6
        assert abs(float(fd - g[i])) < 1e-7 * max(1., abs(float(fd)))


@pytest.mark.parametrize("spec", SPECS)
def test_streaming_equals_custom_vjp_and_bptt(spec):
    """What `--grad_impl streaming` executes, against both reverse-mode programs."""
    U, B = 8, 2
    params, x, y = _init(U, spec, B=B)
    single = _model(U, "online", spec, batched=False)
    masks = ST.dropout_masks(jax.random.PRNGKey(5), B, 256, 0.1, DT)
    l1, g1, lg1 = ST.grad_fn("transport", single)(params, x, y, masks, 0.1)
    l2, g2, lg2 = ST.reference_grads(single, params, x, y, masks, 0.1)
    full = _model(U, "full", spec, batched=False)
    l3, g3, _ = ST.reference_grads(full, params, x, y, masks, 0.1)
    assert abs(float(l1 - l2)) < STREAM * abs(float(l2))
    assert _rel(g1, g2) < STREAM and _rel(lg1, lg2) < STREAM
    assert _rel(g1, g3) < STREAM and _rel(g1["steering"], g3["steering"]) < STREAM


def test_parameter_and_storage_counts_do_not_change():
    U = 20
    base = _model(U, "online", None).init({"params": jax.random.PRNGKey(1)},
                                          jnp.zeros((1, 161, 20), DT), jnp.ones((1, 161)), None)
    for spec in SPECS:
        v = _model(U, "online", spec).init({"params": jax.random.PRNGKey(1)},
                                           jnp.zeros((1, 161, 20), DT), jnp.ones((1, 161)), None)
        assert TM.count_params(v["params"]) == TM.count_params(base["params"])
        assert jax.tree_util.tree_structure(v["params"]) == jax.tree_util.tree_structure(base["params"])


@f64
@pytest.mark.parametrize("beta", [1.0, 0.5, 0.25, 0.125])
def test_frozen_coefficient_line_map_is_stable(beta):
    """Spectral radius < 1 and no transient growth of the 12-cell, three-register
    homogeneous map at every Courant number the scaled clock can reach."""
    for a in np.linspace(-1, 1, 9):
        for b in (-1., 0., 1.):
            M = line_map(beta, a, b)
            rho = max(abs(np.linalg.eigvals(M)))
            assert rho < 1.0
            Mk, worst = np.eye(M.shape[0]), 0.0
            for _ in range(161):
                Mk = M @ Mk
                worst = max(worst, np.linalg.norm(Mk[:12, :12], 2))
            assert worst <= 1.0 + 1e-9          # the h register never amplifies


def line_map(beta, a, b):
    """The (36 x 36) homogeneous map of one line (zero payload) at a frozen clock:
    ax = a, bx = b at theta = 0, i.e. X = a, Y = b."""
    q = TL.clock(jnp.zeros(()), jnp.asarray(a, DT), jnp.asarray(b, DT), beta=jnp.asarray(beta, DT))
    one = jnp.ones((), DT)
    cols = []
    for j in range(36):
        F = jnp.zeros(36, DT).at[j].set(1.).reshape(3, 12).T          # (12, 3)
        new, _, _ = TL.step(F, q, one, 0 * one, 0 * one, 0 * one, 0 * one, 0 * one, 3)
        cols.append(np.asarray(new.T.reshape(-1)))
    return np.stack(cols, 1)


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    from tests import synthetic_sc10_cache as SYN
    root = tmp_path_factory.mktemp("clock")
    SYN.build(str(root / "cache"), n_train=48, n_val=24, n_test=24)
    import os
    m = os.path.join(root, "cache", "manifest.json")
    d = json.load(open(m))
    d.setdefault("split_scheme", "speaker_disjoint")
    json.dump(d, open(m, "w"))
    return root


@pytest.mark.skipif(X64, reason="runner path: float32 as trained")
def test_runner_records_and_uses_the_clock_scale(cache, tmp_path):
    from experiments.transport import arms
    spec = "transport:online:4:beta=1,1/2,1/4,1/8"
    flags = arms.parse(spec)["flags"]
    run = tmp_path / "b"
    RB.main(["--mode", "train", "--data_cache", str(cache / "cache"), "--run_dir", str(run),
             "--batch", "8", "--epochs", "1", "--allow_cpu", *flags])
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["config"]["clock_scale"] == "1,1/2,1/4,1/8"
    assert cfg["extra"]["arm_definition"]["clock_scale"]["beta"] == [1.0, .5, .25, .125]
    assert cfg["extra"]["params"]["steering"] == 4
    assert cfg["extra"]["executed_storage"]["time_indexed"] == 0
    with pytest.raises(SystemExit):
        RB.main(["--mode", "train", "--data_cache", str(cache / "cache"), "--run_dir",
                 str(tmp_path / "bad"), "--arm", "tss", "--cells", "3", "--learning", "rtrl",
                 "--objective", "per_step", "--norm", "layer", "--final_norm", "layer",
                 "--clock_scale", "1/2", "--allow_cpu"])

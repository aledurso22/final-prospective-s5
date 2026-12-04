"""Formation mode log_clock_gain of the transport lines (s5/transport/line.py):
the per-line parameter is a log clock gain delta on the frozen initial angle,

    c = beta e^delta (1 + .52 (X cos alpha + Y sin alpha)) / 1.52,  c' = c'' = c,
    phi = K (alpha + delta) + chi.

Targeted checks only: the clock and its derivatives, the three registers as the
exact delta-derivatives, online == full BPTT, the bounds, the model/runner wiring.

    JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -m pytest tests/test_log_clock_gain.py -q
    JAX_ENABLE_X64=0 ...   (float32: the existing 3e-3)
"""
import json
import math

import jax
import jax.numpy as jnp
import numpy as onp
import pytest

from experiments.gp import rawat_benchmark as RB
from experiments.transport import arms as AR
from s5.transport import line as TL
from s5.transport import model as TM
from tests.test_raw_audio_pilot import _small_raw_cache
from tests.test_raw_campaign import DT, EXACT, X64, _small, rel

U, T = 4, 48
SPEC = "raw:transport:online:20:pooled:fe:unroll=8:lcg"


def inputs(seed=0, T=T):
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    r = jax.random.uniform(k1, (T, U), DT, 0.2, 0.95)
    a = jax.random.uniform(k2, (T, U), DT, -math.pi, math.pi)
    return r * jnp.cos(a), r * jnp.sin(a)                   # inside the unit disc


ALPHA = TL.init_theta(jax.random.PRNGKey(3), U, DT)
DELTA = jnp.asarray([-0.4, -0.1, 0.0, -0.7], DT)            # beta = 1: delta <= 0
BETA = jnp.asarray([1.0, 0.5, 1.0, 0.25], DT)


def test_gain_clock_derivatives_and_value_at_zero():
    X, Y = inputs()
    q = TL.gain_clock(DELTA, ALPHA, X[0], Y[0], BETA)
    c_of = lambda d: TL.gain_clock(d, ALPHA, X[0], Y[0], BETA)[0]
    _, dc = jax.jvp(c_of, (DELTA,), (jnp.ones_like(DELTA),))
    _, ddc = jax.jvp(lambda d: jax.jvp(c_of, (d,), (jnp.ones_like(d),))[1],
                     (DELTA,), (jnp.ones_like(DELTA),))
    assert rel(q[3], dc) <= EXACT and rel(q[6], ddc) <= EXACT and rel(q[3], q[0]) == 0
    # (wa, wc) -> their first and second delta-derivatives (dwa, dwc), (ddwa, ddwc)
    for i, j in ((1, 4), (2, 5), (4, 7), (5, 8)):
        _, dv = jax.jvp(lambda d: TL.gain_clock(d, ALPHA, X[0], Y[0], BETA)[i],
                        (DELTA,), (jnp.ones_like(DELTA),))
        assert rel(q[j], dv) <= EXACT
    # delta = 0: the original clock value at theta = alpha (the gain is a no-op)
    z = jnp.zeros_like(DELTA)
    assert rel(TL.gain_clock(z, ALPHA, X[0], Y[0], BETA)[0],
               TL.clock(ALPHA, X[0], Y[0], beta=BETA)[0]) <= (1e-15 if X64 else 1e-7)
    assert float(jnp.max(TL.gain_clock(z, ALPHA, X, Y, BETA)[0])) <= 1.0


def test_three_registers_are_the_exact_delta_derivatives():
    """h, l = h_delta / K and w = K h + h_deltadelta / K, through the whole
    sequence (forward-mode derivatives of the 2-register program)."""
    X, Y = inputs()
    k = jnp.ones_like(DELTA)
    feat3, resp3 = TL.run(DELTA, X, Y, 3, beta=BETA, alpha=ALPHA)
    # h from the 2-register program, as a function of delta
    phi = TL.WIND * (ALPHA + DELTA) + jnp.arctan2(Y[0], X[0])
    ac, as_ = jnp.cos(phi), jnp.sin(phi)

    def h(d):
        f = TL.run(d, X, Y, 2, beta=BETA, alpha=ALPHA)[0].reshape(T, U, TL.NC, 2)
        p = TL.WIND * (ALPHA + d) + jnp.arctan2(Y[0], X[0])
        return jnp.cos(p)[:, None] * f[..., 0] + jnp.sin(p)[:, None] * f[..., 1]
    h0, h1 = jax.jvp(h, (DELTA,), (k,))
    _, h2 = jax.jvp(lambda d: jax.jvp(h, (d,), (k,))[1], (DELTA,), (k,))
    f3 = feat3.reshape(T, U, TL.NC, 2)
    l = -as_[:, None] * f3[..., 0] + ac[:, None] * f3[..., 1]
    w = resp3.reshape(T, U, TL.NC, 2)
    w = -as_[:, None] * w[..., 0] + ac[:, None] * w[..., 1]
    assert rel(l, h1 / TL.WIND) <= EXACT
    assert rel(w, TL.WIND * h0 + h2 / TL.WIND) <= EXACT
    assert float(jnp.abs(h1).max()) > 0


@pytest.mark.parametrize("unroll", [1, 8])
def test_online_equals_full_bptt_and_current_differs(unroll):
    X, Y = inputs(1)
    G = jax.random.normal(jax.random.PRNGKey(9), (T, U, TL.FEATURES), DT)
    grad = {r: jax.grad(lambda d: jnp.sum(G * TL.bank(d, X, Y, r, beta=BETA, unroll=unroll,
                                                       alpha=ALPHA)))(DELTA)
            for r in TL.RULES}
    assert rel(grad["online"], grad["full"]) <= EXACT
    assert rel(grad["current"], grad["full"]) > 10 * EXACT
    # forward of every rule = the 2-register program
    f = TL.bank(DELTA, X, Y, "online", beta=BETA, unroll=unroll, alpha=ALPHA)
    assert rel(f, TL.run(DELTA, X, Y, 2, beta=BETA, alpha=ALPHA)[0]) <= EXACT


def test_payload_register_at_init_is_the_original_but_the_representation_is_not():
    X, Y = inputs(2)
    z = jnp.zeros_like(DELTA)
    new = TL.run(z, X, Y, 2, beta=BETA, alpha=ALPHA)[0]
    old = TL.run(ALPHA, X, Y, 2, beta=BETA)[0]
    phi = TL.WIND * ALPHA + jnp.arctan2(Y[0], X[0])
    hh = lambda f: (jnp.cos(phi)[:, None] * f.reshape(T, U, TL.NC, 2)[..., 0]
                    + jnp.sin(phi)[:, None] * f.reshape(T, U, TL.NC, 2)[..., 1])
    assert rel(hh(new), hh(old)) <= EXACT                  # same clock, same transport
    assert rel(new, old) > 1e-3                            # l = h_delta/K != h_theta/K


def test_bounds_and_projection():
    b = TL.log_gain_bounds((1 / 200,) * 3, 16000)
    lo, hi = b[0]
    assert math.isclose(hi, math.log(200)) and math.isclose(math.exp(lo) / 200, 12 * 1.52 / 16000)
    assert lo < 0 < hi                                       # delta = 0 inside
    with pytest.raises(ValueError):
        TL.log_gain_bounds((1.0,), 12)
    m = TM.TransportClassifier(lines=3, formation="log_clock_gain",
                               formation_alpha=(0., 1., 2.), formation_bounds=b)
    p = {"steering": jnp.asarray([-9., 0.3, 9.]), "mlp_out": {"bias": jnp.zeros(2)}}
    q = TM.project_formation(p, m)
    assert onp.allclose(q["steering"], [lo, 0.3, hi]) and q["mlp_out"] is p["mlp_out"]
    assert TM.project_formation(p, TM.TransportClassifier(lines=3)) is p
    nom, short, long_ = TL.memory_ticks(jnp.zeros(1), 1 / 200)
    assert math.isclose(float(nom[0]), 12 * 1.52 * 200, rel_tol=1e-6)
    assert float(short[0]) < float(nom[0]) < float(long_[0])


def test_grammar_one_arm_and_existing_specs_unchanged():
    p, base = AR.parse(SPEC), AR.parse(SPEC.replace(":lcg", ""))
    assert p["flags"] == base["flags"] + ["--formation", "log_clock_gain"]
    assert p["name"] == base["name"] + "-lcg"
    for bad in ("raw:transport:online:20:pooled:fe:lcg:streaming",
                "raw:transport:conventional_online:20:pooled:fe:lcg"):
        with pytest.raises(ValueError):
            AR.parse(bad)
    for spec in ("raw:transport:online:20:pooled:fe", "raw:transport:full:20:pooled:fe:unroll=8",
                 "raw:transport:conventional_online:20:pooled:fe:unroll=8", "transport:online:20"):
        assert "--formation" not in AR.parse(spec)["flags"]


def _base(tmp_path, out):
    return ["--mode", "integration", "--data_cache", str(tmp_path / "c"), "--batch", "4",
            "--allow_cpu", "--outdir", str(tmp_path / out)]


def test_runner_trains_one_arm_and_records_memory(tmp_path):
    _small_raw_cache(tmp_path / "c", T=40)
    rec = RB.main(_base(tmp_path, "r") + _small(SPEC))
    assert onp.isfinite(rec["loss"]) and rec["grad_norm"] > 0
    fr = rec["formation"]
    assert len(fr["memory_ms"]) == 3 and fr["memory_ms_median"] > 0
    cfg = json.load(open(next((tmp_path / "r").rglob("config.json"))))
    assert cfg["config"]["formation"] == "log_clock_gain" and cfg["config"]["scan_unroll"] == 8
    # alpha = the steering formation's initial theta for the same flags and seed
    flat = json.dumps(cfg)
    args = RB.argparse.Namespace(**cfg["config"])
    m0 = RB.build_model(args.arm, args.d_model, args.ssm_size, args.n_layers, True,
                        **dict(RB.model_options(RB.argparse.Namespace(
                            **dict(vars(args), formation="steering")))))
    p0 = m0.init({"params": jax.random.PRNGKey(args.seed),
                  "dropout": jax.random.PRNGKey(args.seed + 1)},
                 jnp.zeros((2, 40, 1)), jnp.ones((2, 40)), None)["params"]
    alpha = RB.original_steering(args)
    assert onp.array_equal(onp.asarray(alpha, onp.float32), onp.asarray(p0["steering"], onp.float32))
    assert '"log_clock_gain"' in flat
    # 20 formation parameters -> the same parameter count as the steering arm
    r0 = RB.main(_base(tmp_path, "s") + _small(SPEC.replace(":lcg", "")))
    assert r0["params"] == rec["params"]


@pytest.mark.parametrize("extra", [["--grad_impl", "streaming"], ["--fused_frontend"],
                                   ["--init_from", "/nonexistent"],
                                   ["--representation", "conventional"]])
def test_runner_refuses(tmp_path, extra):
    _small_raw_cache(tmp_path / "c", T=40)
    with pytest.raises(SystemExit):
        RB.main(_base(tmp_path, "r") + _small(SPEC) + extra)

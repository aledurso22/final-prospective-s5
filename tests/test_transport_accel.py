"""Accelerated EXECUTION of the transport arms: scan unrolling and the front end
fused into the line scan (s5/transport/fused.py). Same model, initialization,
objective and learning rules as the original program, which stays the default.

    JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -m pytest tests/test_transport_accel.py -q
    JAX_ENABLE_X64=0 ...   (float32: the existing 3e-3)
"""
import json

import jax
import jax.numpy as jnp
import numpy as onp
import pytest

from experiments.gp import rawat_benchmark as RB
from s5 import acoustic_frontend as FE
from s5.transport import fused as TF
from s5.transport import line as TL
from s5.transport import model as TM
from tests.test_raw_audio_pilot import _small_raw_cache
from tests.test_raw_campaign import DT, EXACT, _small, consts, rel, wave

LINES = 4
F32 = 3e-3              #: the existing float32 tolerance (campaign_check TOL_F32)
#: name: (learning, representation)
RULES = {"online": ("online", "polarized"), "current": ("current", "polarized"),
         "full": ("full", "polarized"), "conventional_online": ("online", "conventional"),
         "conventional_full": ("full", "conventional")}


def model(rule, x, unroll=1, fused=False, training=True, beta="1/200"):
    learning, rep = RULES[rule]
    c = consts()
    V = onp.asarray(FE.run_batch(c, x), onp.float32)
    P = TM.make_projection("disc", 0, LINES, FE.BANDS, jnp.float32)
    scale = [float(v) for v in TL.disc_scale(V, onp.asarray(P))]
    return RB.build_model("transport", 8, 8, 1, training,
                          learning=learning if training else "full",
                          objective="pooled_features", norm="layer", final_norm="layer",
                          lines=LINES, input_map="disc", disc_scale=scale, n_in=1,
                          clock_scale=beta, frontend=c, representation=rep,
                          scan_unroll=unroll, fused_frontend=fused)


def init(m, x):
    p = m.init({"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)},
               x, jnp.ones(x.shape[:2]), None)["params"]
    return jax.tree_util.tree_map(lambda v: v.astype(DT), p)


def train_eval(m, me, p, x, y):
    """The runner's own training loss (dropout on, fixed rng): loss, logits,
    gradient; and its evaluation logits."""
    f = lambda q: RB.loss_and_logits(q, None, m, x, y, jax.random.PRNGKey(5), True, 0.1,
                                      "pooled_features")
    (l, (lg, _)), g = jax.jit(jax.value_and_grad(f, has_aux=True))(p)
    ev = jax.jit(lambda q: RB.loss_and_logits(q, None, me, x, y, None, False, 0.0,
                                              "pooled_features")[1][0])(p)
    return l, lg, g, ev


@pytest.mark.parametrize("rule", list(RULES))
@pytest.mark.parametrize("unroll,fused", [(1, True), (5, False), (4, True)])
def test_accelerated_equals_original(rule, unroll, fused):
    x, y, _ = wave(B=3, T=64)
    ref_m, ref_e = model(rule, x), model(rule, x, training=False)
    new_m, new_e = (model(rule, x, unroll, fused),
                    model(rule, x, unroll, fused, training=False))
    p = init(ref_m, x)
    p_new = init(new_m, x)
    # the same parameter tree and the same initial values, bit for bit
    assert jax.tree_util.tree_structure(p_new) == jax.tree_util.tree_structure(p)
    assert all(bool(jnp.array_equal(a, b)) for a, b in
               zip(jax.tree_util.tree_leaves(p_new), jax.tree_util.tree_leaves(p)))
    l0, lg0, g0, ev0 = train_eval(ref_m, ref_e, p, x, y)
    l1, lg1, g1, ev1 = train_eval(new_m, new_e, p, x, y)
    assert abs(float(l1 - l0)) <= EXACT * abs(float(l0))
    assert rel(lg1, lg0) <= EXACT and rel(ev1, ev0) <= EXACT
    assert rel(g1, g0) <= EXACT and rel(g1["steering"], g0["steering"]) <= EXACT
    assert float(jnp.abs(g0["steering"]).max()) > 0


@pytest.mark.parametrize("kind", TF.KINDS)
def test_fused_sweep_equals_frontend_then_lines(kind):
    """The fused tick reproduces front end -> projection -> line scan, features
    and responses, including a ragged unroll (T = 64 not a multiple of 5)."""
    x = wave(B=1, T=64)[0][0]
    c = consts()
    P = TM.make_projection("disc", 0, LINES, FE.BANDS, DT)
    V = FE.run(c, x)
    scale = jnp.asarray([float(v) for v in TL.disc_scale(onp.asarray(V)[None], onp.asarray(P))], DT)
    beta = jnp.full((LINES,), 0.5, DT)
    theta = jax.random.normal(jax.random.PRNGKey(2), (LINES,), DT)
    X, Y = TL.project(V, P, "disc", scale)
    ref = {"polarized2": lambda: TL.run(theta, X, Y, 2, beta=beta),
           "polarized3": lambda: TL.run(theta, X, Y, 3, beta=beta),
           "conventional": lambda: (TL.conventional_run(theta, X, Y, beta), None),
           "conventional_tangent": lambda: TL.conventional_run_tangent(theta, X, Y, beta)}[kind]()
    aux = dict(P=P, fe=c, scale=scale, beta=beta)
    for unroll in (1, 5):
        out = TF.sweep(theta, x, aux, "disc", kind, unroll)
        for a, b in zip(out, ref):
            if b is None:
                assert a is None
            else:
                assert a.shape == b.shape and rel(a, b) <= EXACT


def test_defaults_are_the_original_program():
    x = wave(B=1, T=16)[0]
    m = model("online", x)
    assert isinstance(m, FE.WithFrontend) and m.unroll == 1
    assert m.inner.scan_unroll == 1 and m.inner.frontend_stats is None
    f = model("online", x, unroll=3, fused=True)
    assert not isinstance(f, FE.WithFrontend) and f.scan_unroll == 3
    assert len(f.frontend_stats[0]) == FE.BANDS and f.frontend_stats[2] == str(jnp.dtype(DT))
    with pytest.raises(ValueError, match="fused_frontend"):
        RB.build_model("transport", 8, 8, 1, True, learning="online", objective="pooled_features",
                       norm="layer", final_norm="layer", lines=LINES, n_in=1,
                       fused_frontend=True)                     # no front end


@pytest.mark.parametrize("spec", ["raw:transport:online:20:pooled:fe",
                                  "raw:transport:conventional_online:20:pooled:fe"])
def test_runner_execution_flags(tmp_path, spec):
    _small_raw_cache(tmp_path / "c", T=40)
    base = ["--mode", "integration", "--data_cache", str(tmp_path / "c"), "--batch", "4",
            "--allow_cpu"] + _small(spec)
    r0 = RB.main(base + ["--outdir", str(tmp_path / "a")])
    r1 = RB.main(base + ["--outdir", str(tmp_path / "b"), "--fused_frontend", "--scan_unroll", "3"])
    assert onp.isfinite(r1["loss"]) and r1["grad_norm"] > 0
    # the runner's front end is float32 in both modes (float32 cache and
    # constants), and unrolling changes its float32 rounding: the float32
    # tolerance applies. Full-precision parity: test_accelerated_equals_original.
    assert abs(r1["loss"] - r0["loss"]) <= F32 * abs(r0["loss"])
    assert abs(r1["grad_norm"] - r0["grad_norm"]) <= F32 * r0["grad_norm"]
    assert r0["executed_storage"]["frontend_output_buffer"] == 20 * 40
    assert r1["executed_storage"]["frontend_output_buffer"] == 0
    cfg = json.load(open(next((tmp_path / "b").rglob("config.json"))))
    flat = json.dumps(cfg)
    assert '"fused_frontend": true' in flat and '"scan_unroll": 3' in flat


@pytest.mark.parametrize("extra", [["--fused_frontend", "--grad_impl", "streaming"],
                                   ["--scan_unroll", "0"]])
def test_runner_refuses_bad_execution_flags(tmp_path, extra):
    _small_raw_cache(tmp_path / "c", T=40)
    with pytest.raises(SystemExit):
        RB.main(["--mode", "integration", "--data_cache", str(tmp_path / "c"), "--outdir",
                 str(tmp_path / "r"), "--batch", "4", "--allow_cpu"]
                + _small("raw:transport:online:20:pooled:fe") + extra)


def test_grammar_unroll_is_an_execution_option_of_the_reverse_path():
    from experiments.transport import arms as AR
    for spec in ("raw:transport:full:20:pooled:fe:unroll=8",
                 "raw:transport:conventional_online:20:pooled:fe:unroll=8"):
        p, base = AR.parse(spec), AR.parse(spec.replace(":unroll=8", ""))
        assert p["flags"] == base["flags"] + ["--scan_unroll", "8"]
        assert p["name"] == base["name"] + "-u8"
    assert "--scan_unroll" not in AR.parse("raw:transport:online:20:pooled:fe")["flags"]   # raw-c1
    with pytest.raises(ValueError, match="execution option"):
        AR.parse("raw:transport:online:20:pooled:fe:unroll=8:streaming")


@pytest.mark.parametrize("spec", ["raw:transport:full:20:pooled:fe:unroll=8",
                                  "raw:transport:conventional_online:20:pooled:fe:unroll=8"])
def test_runner_executes_the_raw_c2_unrolled_arms(tmp_path, spec):
    _small_raw_cache(tmp_path / "c", T=40)
    base = ["--mode", "integration", "--data_cache", str(tmp_path / "c"), "--batch", "4",
            "--allow_cpu"]
    r0 = RB.main(base + ["--outdir", str(tmp_path / "a")] + _small(spec.replace(":unroll=8", "")))
    r1 = RB.main(base + ["--outdir", str(tmp_path / "b")] + _small(spec))
    assert onp.isfinite(r1["loss"]) and r1["grad_norm"] > 0
    assert abs(r1["loss"] - r0["loss"]) <= F32 * abs(r0["loss"])       # float32 front end
    assert abs(r1["grad_norm"] - r0["grad_norm"]) <= F32 * r0["grad_norm"]
    cfg = json.load(open(next((tmp_path / "b").rglob("config.json"))))
    assert cfg["config"]["scan_unroll"] == 8 and not cfg["config"]["fused_frontend"]

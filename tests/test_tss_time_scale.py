"""TSS behind the 16 kHz front end keeps its MFCC physical time scales
(s5/tss/model.py `time_scale`; experiments/transport/arms.RAW_TSS_TIME_SCALE).

    JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -m pytest tests/test_tss_time_scale.py -q
    JAX_ENABLE_X64=0 ...   (float32: the existing 3e-3)
"""
import json

import jax
import jax.numpy as jnp
import numpy as onp
import pytest

from experiments.gp import rawat_benchmark as RB
from experiments.transport import arms as AR
from s5 import acoustic_frontend as FE
from s5 import streaming_training as ST
from s5.tss import model as TSSM
from tests.test_raw_audio_pilot import _small_raw_cache
from tests.test_raw_campaign import DT, EXACT, LS, X64, _small, consts, init, rel, reverse, wave

S = 100                      #: samples per MFCC frame
TIGHT = 1e-10 if X64 else 1e-4


def params(cells=6, n_in=3, seed=0):
    return TSSM.init_memory(jax.random.PRNGKey(seed), cells, n_in, DT)


def test_time_scale_one_is_the_original_program():
    p = params()
    a = jnp.exp(-p["log_tau"]); d = 1. + 1j * p["omega"]
    A = jnp.exp(-a * d)
    B = ((1. - A) / d)[:, None] * (p["W"][..., 0] + 1j * p["W"][..., 1])
    A1, B1 = TSSM.coefficients(p["log_tau"], p["omega"], p["W"])
    assert bool(jnp.array_equal(A1, A)) and bool(jnp.array_equal(B1, B))
    m = RB.build_model("tss", 8, 8, 1, True, learning="rtrl", objective="pooled_features",
                       norm="layer", final_norm="layer", cells=5)
    assert m.time_scale == 1.0


def test_poles_keep_physical_time_rotation_and_gain():
    """s ticks of the scaled pole = one reference frame: decay exp(-a) and
    rotation -a omega (omega NOT rescaled a second time); steady-state gain W/d."""
    p = params()
    A1, B1 = TSSM.coefficients(p["log_tau"], p["omega"], p["W"])
    As, Bs = TSSM.coefficients(p["log_tau"], p["omega"], p["W"], float(S))
    a = jnp.exp(-p["log_tau"])
    assert rel(jnp.abs(As) ** S, jnp.abs(A1)) <= TIGHT
    assert rel(jnp.angle(As) * S, -a * p["omega"]) <= TIGHT        # |a omega| < pi here
    assert rel(jnp.log(jnp.abs(As)), -a / S) <= TIGHT
    gain = lambda A, B: B / (1. - A)[:, None]
    Wc = (p["W"][..., 0] + 1j * p["W"][..., 1]) / (1. + 1j * p["omega"])[:, None]
    assert rel(gain(As, Bs), Wc) <= TIGHT and rel(gain(A1, B1), Wc) <= TIGHT


def test_held_input_reproduces_the_reference_frames_exactly():
    """ZOH is exact for an input held over each frame: the time-scaled layer on
    every frame repeated s times, read once per frame, equals the original
    layer on the frames (discretisation, gain, decay and rotation all preserved)."""
    s = 20
    p = params(cells=5, n_in=3, seed=1)
    x = jax.random.normal(jax.random.PRNGKey(2), (12, 3), DT)
    h_ref = TSSM.memory(p, x, "rtrl")
    h_fine = TSSM.memory(p, jnp.repeat(x, s, axis=0), "rtrl", float(s))
    assert rel(h_fine[s - 1::s], h_ref) <= (1e-9 if X64 else 2e-4)


def test_initialisation_and_bounds_are_unchanged():
    x = wave(B=1, T=32)[0][0]
    m1, ms = (RB.build_model("tss", 8, 8, 1, True, learning="rtrl", objective="pooled_features",
                             norm="layer", final_norm="layer", cells=7, batched=False, n_in=1,
                             frontend=consts(), tss_time_scale=t) for t in (1.0, float(S)))
    p1, ps = init(m1, x[None]), init(ms, x[None])
    assert all(bool(jnp.array_equal(a, b)) for a, b in
               zip(jax.tree_util.tree_leaves(p1), jax.tree_util.tree_leaves(ps)))
    assert TSSM.LOG_TAU_BOUNDS == (-2.0, 6.0)     # reference frames: 0.84 ms .. 2.52 s at 160/s


@pytest.mark.parametrize("rule", ["rtrl", "spatial"])
def test_rules_unchanged_and_exact_at_the_scaled_clock(rule):
    """The pooled stream (forward sensitivities through the scaled coefficients)
    equals reverse mode; rtrl and spatial still differ."""
    x, y, mk = wave(B=2, T=80)
    m = RB.build_model("tss", 8, 8, 1, True, learning=rule, objective="pooled_features",
                       norm="layer", final_norm="layer", cells=5, batched=False, n_in=1,
                       frontend=consts(), tss_time_scale=float(S))
    p = init(m, x)
    l0, g0, lg0 = reverse(m, p, x, y, mk)
    inner, fc = FE.unwrap(m)
    assert inner.time_scale == float(S)
    l1, g1, lg1 = ST.grad_fn("tss", inner, frontend=fc)(p, x, y, mk, LS)
    assert abs(float(l1 - l0)) <= EXACT * abs(float(l0))
    assert rel(g1, g0) <= EXACT and rel(lg1, lg0) <= EXACT
    assert float(jnp.abs(g0["tss"]["log_tau"]).max()) > 0


def test_grammar_scales_only_the_front_end_tss_arms():
    for spec in ("raw:tss:rtrl:170:pooled:fe", "raw:tss:spatial:170:pooled:fe",
                 "raw:tss:rtrl:170:pooled:fe:streaming", "raw:tss:spatial:170:pooled:fe:streaming"):
        f = AR.parse(spec)["flags"]
        assert f[f.index("--tss_time_scale") + 1] == "100" and "--frontend" in f
        assert "-fe-ts100" in AR.parse(spec)["name"]
    # unchanged: the raw-c1 unadapted baseline and every MFCC TSS configuration
    assert AR.parse("raw:tss:rtrl:218:pooled")["name"] == "raw-tss-rtrl-P218-pooled"
    for spec in ("raw:tss:rtrl:218:pooled", "raw:tss:spatial:218:pooled",
                 "raw:tss:rtrl:218:pooled:streaming", "tss:rtrl:177", "tss:rtrl:109",
                 "tss:spatial:109", "tss:rtrl:10"):
        assert "--tss_time_scale" not in AR.parse(spec)["flags"]
    assert AR.parse("tss:rtrl:177")["name"] == "tss-rtrl-P177"
    assert int(AR.RAW_TSS_TIME_SCALE) == 16000 // 160         # samples per MFCC frame (hop)


@pytest.mark.parametrize("spec", ["raw:tss:rtrl:170:pooled:fe",
                                  "raw:tss:spatial:170:pooled:fe:streaming"])
def test_runner_records_the_time_scale(tmp_path, spec):
    _small_raw_cache(tmp_path / "c", T=40)
    rec = RB.main(["--mode", "integration", "--data_cache", str(tmp_path / "c"), "--outdir",
                   str(tmp_path / "runs"), "--batch", "4", "--allow_cpu"] + _small(spec))
    assert onp.isfinite(rec["loss"]) and rec["grad_norm"] > 0
    cfg = json.load(open(next((tmp_path / "runs").rglob("config.json"))))
    assert cfg["config"]["tss_time_scale"] == 100.0


def test_runner_refuses_time_scale_outside_tss(tmp_path):
    _small_raw_cache(tmp_path / "c", T=40)
    with pytest.raises(SystemExit):
        RB.main(["--mode", "integration", "--data_cache", str(tmp_path / "c"), "--outdir",
                 str(tmp_path / "r"), "--batch", "4", "--allow_cpu"]
                + _small("raw:transport:online:20:pooled:fe") + ["--tss_time_scale", "100"])

"""The streaming gradient implementations that the training loop EXECUTES
(`--grad_impl streaming`) against the existing reverse-mode implementations.

    JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -m pytest tests/test_streaming_training.py -q
    JAX_ENABLE_X64=0 ...   (float32: sequential stream vs parallel scan, looser)

Covered: per-sequence dropout masks, every readout parameter, the recurrent
parameters (steering; log tau / omega / W; Lambda, B, C, D, log_step through the
coefficient pullback), boundary frames (T = 1, an exact-zero first frame), the
full optimizer update through the EXISTING train_step code (global-norm clipping
active and inactive, AdamW groups, TSS pole clipping), the absence of
time-indexed buffers, and the runner end to end.
"""
import json
from argparse import Namespace

import jax
import jax.numpy as jnp
import numpy as onp
import pytest
from flax import linen as nn

from experiments.gp import rawat_benchmark as RB
from s5 import streaming_training as ST
from s5.transport import line as TL
from s5.transport import model as TM
from tests import synthetic_sc10_cache as SYN

X64 = jax.config.jax_enable_x64
DT = jnp.float64 if X64 else jnp.float32
EXACT = 1e-10 if X64 else 3e-3
LS = 0.1

ARMS = {
    "transport": dict(learning="online", lines=4, input_map="disc"),
    "tss": dict(learning="rtrl", cells=6),
    "alpha_p_s5": dict(learning="spatial", d_model=16, ssm_size=16, n_layers=2),
    "native_s5": dict(learning="spatial", d_model=16, ssm_size=16, n_layers=2),
}


def _data(B=3, T=30, seed=1):
    x = jax.random.normal(jax.random.PRNGKey(seed), (B, T, 20), DT)
    x = x.at[0, 0].set(0.0)                 # exact-zero first frame (launch angle 0)
    y = jnp.arange(B) * 3 % 10
    return x, y


def _models(arm, x):
    o = dict(ARMS[arm])
    learning = o.pop("learning")
    d, p, L = o.pop("d_model", 8), o.pop("ssm_size", 8), o.pop("n_layers", 1)
    if arm == "transport":
        P = TM.make_projection("disc", 0, o["lines"], 20, jnp.float32)
        o["disc_scale"] = [float(v) for v in TL.disc_scale(onp.asarray(x, onp.float32),
                                                           onp.asarray(P))]
    kw = dict(learning=learning, objective="per_step", norm="layer", final_norm="layer", **o)
    return (RB.build_model(arm, d, p, L, True, batched=False, **kw),
            RB.build_model(arm, d, p, L, True, batched=True, **kw))


def _params(single, x):
    p = single.init({"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)},
                    x[0], jnp.ones(x.shape[1]), None)["params"]
    return jax.tree_util.tree_map(lambda v: v.astype(DT) if v.dtype == jnp.float32 else v, p)


def _rel(a, b):
    out = 0.0
    for u, v in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        out = max(out, float(jnp.max(jnp.abs(u - v)) / (jnp.max(jnp.abs(v)) + 1e-30)))
    return out


@pytest.mark.parametrize("T", [1, 30])
@pytest.mark.parametrize("arm", list(ARMS))
def test_streaming_gradient_equals_existing_reverse_mode(arm, T):
    x, y = _data(T=T)
    single, _ = _models(arm, x)
    p = _params(single, x)
    masks = ST.dropout_masks(jax.random.PRNGKey(5), x.shape[0], 256, 0.1, DT)
    assert not bool(jnp.all(masks[0] == masks[1]))          # one mask per sequence
    l1, g1, lg1 = ST.grad_fn(arm, single)(p, x, y, masks, LS)
    l2, g2, lg2 = ST.reference_grads(single, p, x, y, masks, LS)
    assert abs(float(l1 - l2)) <= EXACT * abs(float(l2))
    assert _rel(lg1, lg2) <= EXACT
    assert jax.tree_util.tree_structure(g1) == jax.tree_util.tree_structure(p)
    assert _rel(g1, g2) <= EXACT, (arm, _rel(g1, g2))
    # every parameter group receives a gradient (none silently dropped)
    for path, v in jax.tree_util.tree_leaves_with_path(g1):
        assert bool(jnp.any(v != 0)), jax.tree_util.keystr(path)


@pytest.mark.parametrize("clip", [1.0, 1e-3])
@pytest.mark.parametrize("arm", list(ARMS))
def test_optimizer_update_equals_existing_train_step(arm, clip):
    """One complete update: the streaming step vs the EXISTING train_step code
    (batched module, reverse mode) with the same dropout mask. clip=1e-3 makes
    the global-norm clipping active."""
    x, y = _data(T=20)
    single, batched = _models(arm, x)
    p = _params(single, x)
    args = Namespace(arm=arm, learning=ARMS[arm]["learning"], lr=1e-3, lr_final=1e-6,
                     epochs=3, weight_decay=1e-4, ssm_weight_decay=None, grad_clip=clip)
    tx, _, _ = RB.make_optimizer(args, 5)
    state = RB.canonical_state(RB.TrainState.create(apply_fn=batched.apply, params=p, tx=tx))
    m = ST.dropout_masks(jax.random.PRNGKey(7), 1, 256, 0.1, DT)[0]
    with nn.intercept_methods(ST._mask_interceptor(m)):
        ref, l_ref, a_ref, gn_ref = RB.train_step.__wrapped__(
            state, x, y, jax.random.PRNGKey(0), batched, LS, "per_step")
    masks = jnp.broadcast_to(m, (x.shape[0], 256))
    l, grads, pooled = ST.grad_fn(arm, single)(state.params, x, y, masks, LS)
    new = RB.apply_update(state, grads)
    assert abs(float(l - l_ref)) <= EXACT * abs(float(l_ref))
    assert abs(float(jax.numpy.linalg.norm(jnp.concatenate(
        [v.ravel() for v in jax.tree_util.tree_leaves(grads)])) - gn_ref)) <= EXACT * float(gn_ref)
    assert float(jnp.mean(jnp.argmax(pooled, -1) == y)) == float(a_ref)
    assert int(new.step) == int(ref.step) == 1
    delta_ref = jax.tree_util.tree_map(lambda a, b: a - b, ref.params, state.params)
    delta = jax.tree_util.tree_map(lambda a, b: a - b, new.params, state.params)
    assert _rel(delta, delta_ref) <= (1e-7 if X64 else 2e-2), _rel(delta, delta_ref)
    assert _rel(new.opt_state, ref.opt_state) <= (1e-7 if X64 else 2e-2)


def test_tss_pole_clipping_applies_after_a_streaming_update():
    x, y = _data(T=10)
    single, batched = _models("tss", x)
    p = _params(single, x)
    p["tss"]["log_tau"] = p["tss"]["log_tau"].at[0].set(6.0)
    args = Namespace(arm="tss", learning="rtrl", lr=10.0, lr_final=1e-6, epochs=3,
                     weight_decay=1e-4, ssm_weight_decay=None, grad_clip=1.0)
    tx, _, _ = RB.make_optimizer(args, 5)
    state = RB.canonical_state(RB.TrainState.create(apply_fn=batched.apply, params=p, tx=tx))
    masks = ST.dropout_masks(jax.random.PRNGKey(1), x.shape[0], 256, 0.1, DT)
    _, g, _ = ST.grad_fn("tss", single)(p, x, y, masks, LS)
    new = RB.apply_update(state, g)
    assert float(new.params["tss"]["log_tau"].max()) <= 6.0
    assert float(new.params["tss"]["log_tau"].min()) >= -2.0


def test_dropout_masks():
    m = ST.dropout_masks(jax.random.PRNGKey(0), 4000, 256, 0.1, jnp.float32)
    vals = set(onp.unique(onp.asarray(m)).tolist())
    assert vals <= {0.0, float(jnp.float32(1 / 0.9))}
    assert abs(float((m > 0).mean()) - 0.9) < 0.005
    assert bool(jnp.all(ST.dropout_masks(jax.random.PRNGKey(0), 3, 8, 0.0) == 1.0))


@pytest.mark.parametrize("arm", list(ARMS))
def test_streaming_memory_has_no_time_indexed_tape(arm):
    """Compiled temporary memory vs T: the streaming gradient grows only by
    copies of the INPUT sequence (XLA transposes it for the time loop; bounded
    here by 2.5 input-sizes), the existing reverse-mode gradient by its tape."""
    temps = {}
    for T in (40, 320):
        x, y = _data(B=4, T=T)
        single, _ = _models(arm, x)
        p = _params(single, x)
        m = ST.dropout_masks(jax.random.PRNGKey(0), 4, 256, 0.1, DT)
        for impl, f in (("streaming", ST.grad_fn(arm, single)),
                        ("reverse", lambda *a: ST.reference_grads(single, *a))):
            c = jax.jit(lambda p_, x_, y_, m_: f(p_, x_, y_, m_, LS)).lower(p, x, y, m).compile()
            temps[impl, T] = c.memory_analysis().temp_size_in_bytes
    d_input = 4 * (320 - 40) * 20 * jnp.dtype(DT).itemsize
    s = (temps["streaming", 320] - temps["streaming", 40]) / d_input
    r = (temps["reverse", 320] - temps["reverse", 40]) / d_input
    assert s <= 2.5, (arm, s, temps)
    assert r >= 10.0, (arm, r, temps)


# -- the runner (float32, as training runs; the x64 suite covers the numerics) -----

runner = pytest.mark.skipif(X64, reason="the runner trains in float32")

@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    root = tmp_path_factory.mktemp("stream")
    SYN.build(str(root / "cache"), n_train=48, n_val=24, n_test=24)
    return root


RUNNER = {
    "transport": ["--arm", "transport", "--lines", "3", "--learning", "online"],
    "tss": ["--arm", "tss", "--cells", "5", "--learning", "rtrl"],
    "alpha_p_s5": ["--arm", "alpha_p_s5", "--learning", "spatial", "--d_model", "16",
                   "--ssm_size", "16", "--n_layers", "2"],
}


def _run(cache, run, *flags, mode="train"):
    return RB.main(["--mode", mode, "--data_cache", str(cache / "cache"), "--run_dir", str(run),
                    "--objective", "per_step", "--norm", "layer", "--final_norm", "layer",
                    "--batch", "8", "--epochs", "1", "--allow_cpu", *flags])


@runner
@pytest.mark.parametrize("arm", list(RUNNER))
def test_runner_trains_with_the_streaming_implementation(cache, tmp_path, arm):
    run = tmp_path / arm
    s = _run(cache, run, *RUNNER[arm], "--grad_impl", "streaming")
    assert s["epochs_run"] == 1
    cfg = json.loads((run / "config.json").read_text())["extra"]
    assert cfg["grad_impl"] == "streaming"
    assert cfg["executed_storage"]["time_indexed"] == 0
    recs = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
    start = [r for r in recs if r["mode"] == "startup"][0]
    assert start["compiled_step"]["temp_bytes"] > 0 and start["grad_impl"] == "streaming"
    ep = [r for r in recs if r["mode"] == "train"][0]
    for k in ("train_s", "wall_since_start_s", "updates", "val_accuracy", "grad_impl"):
        assert k in ep, k
    assert ep["updates"] == 6
    from experiments.transport import summarize as SUM
    row = SUM.main([str(tmp_path)])[0]
    assert row["grad_impl"] == "streaming" and row["compiled_step_temp_bytes"] > 0
    assert row["wall_seconds_total"] >= row["train_seconds_total"] > 0
    assert set(row["equal_wall_clock"]) and row["executed_storage"]["time_indexed"] == 0


@runner
def test_runner_full_bptt_arm_is_unchanged(cache, tmp_path):
    run = tmp_path / "full"
    _run(cache, run, "--arm", "alpha_p_s5", "--learning", "full", "--d_model", "16",
         "--ssm_size", "16", "--n_layers", "2")
    cfg = json.loads((run / "config.json").read_text())["extra"]
    assert cfg["grad_impl"] == "reverse" and cfg["executed_storage"]["time_indexed"] > 0


@runner
@pytest.mark.parametrize("flags", [
    ["--arm", "transport", "--lines", "3", "--learning", "full"],
    ["--arm", "transport", "--lines", "3", "--learning", "current"],
    ["--arm", "tss", "--cells", "5", "--learning", "spatial"],
    ["--arm", "alpha_p_s5", "--learning", "full"],
    ["--arm", "gain_clip_s5", "--learning", "spatial"],
])
def test_streaming_is_refused_where_it_does_not_exist(cache, tmp_path, flags):
    with pytest.raises(SystemExit):
        _run(cache, tmp_path / "x", *flags, "--grad_impl", "streaming", mode="integration")


@runner
def test_streaming_refuses_batchnorm(cache, tmp_path):
    with pytest.raises(SystemExit):
        RB.main(["--mode", "integration", "--data_cache", str(cache / "cache"),
                 "--arm", "alpha_p_s5", "--learning", "spatial", "--objective", "per_step",
                 "--norm", "batch", "--grad_impl", "streaming", "--allow_cpu"])

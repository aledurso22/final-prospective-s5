"""Exact online gradients of the pooled objective (s5.pooled_online) against the
existing reverse-mode implementations of the same rules.

    JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -m pytest tests/test_pooled_online.py -q
    JAX_ENABLE_X64=0 ...   (float32, the existing 3e-3)

Covered: transport online (vs its custom VJP AND vs full BPTT of the same
network), transport current (vs its custom VJP), TSS rtrl and spatial (vs
autodiff through the scan / the stop-gradient surrogate), raw (n_in = 1) and
MFCC-shaped inputs, a fixed clock multiplier, dropout masks, T = 1, every
readout parameter, the training loop's streaming dispatch and its storage
accounting, the runner's support table.
"""
from argparse import Namespace

import jax
import jax.numpy as jnp
import numpy as onp
import optax
import pytest
from flax import linen as nn

from experiments.gp import rawat_benchmark as RB
from s5 import pooled_online as PO
from s5 import streaming_training as ST
from s5.structured import rtrl as SR
from s5.transport import line as TL
from s5.transport import model as TM

X64 = jax.config.jax_enable_x64
DT = jnp.float64 if X64 else jnp.float32
EXACT = 1e-10 if X64 else 3e-3
LS = 0.1


def rel(a, b):
    out = 0.0
    for u, v in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        out = max(out, float(jnp.max(jnp.abs(u - v)) / (jnp.max(jnp.abs(v)) + 1e-30)))
    return out


def reverse(m, params, x, y, masks):
    def one(xs, ys, mk):
        def loss(p):
            with nn.intercept_methods(ST._mask_interceptor(mk)):
                lg = m.apply({"params": p}, xs, None, None, rngs={"dropout": jax.random.PRNGKey(0)})
            return optax.softmax_cross_entropy(
                lg, optax.smooth_labels(jax.nn.one_hot(ys, 10, dtype=lg.dtype), LS)), lg
        (l, lg), g = jax.value_and_grad(loss, has_aux=True)(params)
        return l, g, lg
    l, g, lg = jax.vmap(one)(x, y, masks)
    return l.mean(), jax.tree_util.tree_map(lambda v: v.mean(0), g), lg


def data(B=3, T=40, n_in=20, seed=1):
    x = jax.random.normal(jax.random.PRNGKey(seed), (B, T, n_in), DT)
    return x, jnp.arange(B) * 3 % 10, ST.dropout_masks(jax.random.PRNGKey(7), B, 256, 0.1, DT)


def cast(t):
    return jax.tree_util.tree_map(lambda v: v.astype(DT), t)


def transport(rule, x, beta=None, lines=4):
    n_in = x.shape[-1]
    P = TM.make_projection("disc", 0, lines, n_in, jnp.float32)
    scale = [float(v) for v in TL.disc_scale(onp.asarray(x, onp.float32), onp.asarray(P))]
    return RB.build_model("transport", 8, 8, 1, True, learning=rule, objective="pooled_features",
                          norm="layer", final_norm="layer", lines=lines, input_map="disc",
                          disc_scale=scale, batched=False, n_in=n_in, clock_scale=beta)


def tss(rule, n_in, cells=6):
    return RB.build_model("tss", 8, 8, 1, True, learning=rule, objective="pooled_features",
                          norm="layer", final_norm="layer", cells=cells, batched=False, n_in=n_in)


def init(m, x):
    return cast(m.init({"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)},
                       x[0], None, None)["params"])


@pytest.mark.parametrize("rule", ["online", "current"])
@pytest.mark.parametrize("n_in,beta", [(20, None), (1, None), (20, "1/320")])
def test_transport_pooled_stream_equals_reverse(rule, n_in, beta):
    x, y, mk = data(n_in=n_in)
    m = transport(rule, x, beta)
    p = init(m, x)
    l0, g0, lg0 = reverse(m, p, x, y, mk)
    l1, g1, lg1 = ST.transport_grads(m, p, x, y, mk, LS)
    assert abs(float(l1 - l0)) <= EXACT * abs(float(l0))
    assert rel(g1, g0) <= EXACT
    assert rel(lg1, lg0) <= EXACT


def test_transport_online_pooled_stream_equals_full_bptt():
    x, y, mk = data(T=60)
    m = transport("online", x)
    p = init(m, x)
    _, g_full, _ = reverse(transport("full", x), p, x, y, mk)
    _, g1, _ = ST.transport_grads(m, p, x, y, mk, LS)
    assert rel(g1, g_full) <= EXACT
    _, g_cur, _ = ST.transport_grads(transport("current", x), p, x, y, mk, LS)
    assert float(jnp.linalg.norm(g_cur["steering"] - g_full["steering"])) > 1e-3 * float(
        jnp.linalg.norm(g_full["steering"]))


@pytest.mark.parametrize("rule", ["rtrl", "spatial"])
@pytest.mark.parametrize("n_in", [20, 1])
def test_tss_pooled_stream_equals_reverse(rule, n_in):
    x, y, mk = data(n_in=n_in)
    m = tss(rule, n_in)
    p = init(m, x)
    l0, g0, lg0 = reverse(m, p, x, y, mk)
    l1, g1, lg1 = ST.tss_grads(m, p, x, y, mk, LS)
    assert abs(float(l1 - l0)) <= EXACT * abs(float(l0))
    assert rel(g1, g0) <= EXACT
    assert rel(lg1, lg0) <= EXACT


def test_tss_spatial_is_a_truncation():
    x, y, mk = data(n_in=1, T=60)
    p = init(tss("rtrl", 1), x)
    _, g_r, _ = ST.tss_grads(tss("rtrl", 1), p, x, y, mk, LS)
    _, g_s, _ = ST.tss_grads(tss("spatial", 1), p, x, y, mk, LS)
    d = float(optax.global_norm(jax.tree_util.tree_map(jnp.subtract, g_s["tss"], g_r["tss"])))
    assert d > 1e-3 * float(optax.global_norm(g_r["tss"]))
    assert rel({k: g_s[k] for k in SR.READOUT}, {k: g_r[k] for k in SR.READOUT}) <= EXACT


def test_single_frame_sequence():
    x, y, mk = data(T=1, n_in=1)
    for m, f in ((transport("online", x), ST.transport_grads), (tss("rtrl", 1), ST.tss_grads)):
        p = init(m, x)
        _, g0, _ = reverse(m, p, x, y, mk)
        _, g1, _ = f(m, p, x, y, mk, LS)
        assert rel(g1, g0) <= EXACT


def test_storage_accounting_and_support_table():
    s = ST.persistent_scalars("tss", tss("rtrl", 1, cells=218), n_in=1)
    assert s["time_indexed"] == 0
    assert s["pooled_objective"] == dict(jacobian_accumulators=218 * 4 * 64, feature_sum=436,
                                         projection_sum=64, total=218 * 4 * 64 + 500)
    x, _, _ = data(n_in=20)
    t = ST.persistent_scalars("transport", transport("online", x, lines=20))
    assert t["pooled_objective"]["jacobian_accumulators"] == 20 * 64
    ok = lambda **kw: RB.streaming_supported(Namespace(norm="layer", final_norm="layer", **kw))
    assert ok(arm="transport", learning="current", objective="pooled_features") is None
    assert ok(arm="tss", learning="spatial", objective="pooled_features") is None
    assert ok(arm="transport", learning="full", objective="pooled_features") is not None
    assert ok(arm="tss", learning="spatial", objective="per_step") is not None
    assert ok(arm="transport", learning="online", objective="pooled_logits") is not None


def test_runner_step_uses_pooled_stream():
    """The jitted streaming training step of the runner, pooled objective, raw input."""
    a = Namespace(arm="tss", d_model=8, ssm_size=8, n_layers=1, learning="rtrl",
                  objective="pooled_features", norm="layer", final_norm="layer",
                  grad_impl="streaming", seed=0, lr=1e-3, lr_final=1e-6, epochs=3,
                  weight_decay=1e-4, ssm_weight_decay=None, grad_clip=1.0, label_smoothing=LS,
                  exact_groups="none", seq_len=30, n_in=1, batch=4, cells=5)
    model, _, state, _ = RB.init_everything(a, 10)
    step = RB.make_step(a, model)
    x = jax.random.normal(jax.random.PRNGKey(3), (4, 30, 1), jnp.float32)
    s2, loss, acc, gn = step(RB.canonical_state(state), x, jnp.arange(4), jax.random.PRNGKey(4))
    assert bool(jnp.isfinite(loss)) and float(gn) > 0
    assert int(s2.step) == 1

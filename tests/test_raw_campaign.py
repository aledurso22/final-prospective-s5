"""Raw-waveform campaign: the fixed acoustic front end, transport behind it, the
conventional two-payload comparator, and the streaming accounting.

    JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -m pytest tests/test_raw_campaign.py -q
    JAX_ENABLE_X64=0 ...   (float32: the existing 3e-3)
"""
from argparse import Namespace

import jax
import jax.numpy as jnp
import numpy as onp
import optax
import pytest
from flax import linen as nn
from scipy.signal import lfilter

from experiments.gp import rawat_benchmark as RB
from experiments.transport import arms as AR
from s5 import acoustic_frontend as FE
from s5 import streaming_training as ST
from s5.transport import line as TL
from s5.transport import model as TM
from tests.test_raw_audio_pilot import _small_raw_cache

X64 = jax.config.jax_enable_x64
DT = jnp.float64 if X64 else jnp.float32
EXACT = 1e-10 if X64 else 3e-3
LS = 0.1


def rel(a, b):
    out = 0.0
    for u, v in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        out = max(out, float(jnp.max(jnp.abs(u - v)) / (jnp.max(jnp.abs(v)) + 1e-30)))
    return out


def wave(B=3, T=64, seed=1):
    x = jax.random.normal(jax.random.PRNGKey(seed), (B, T, 1), DT)
    return x, jnp.arange(B) * 3 % 10, ST.dropout_masks(jax.random.PRNGKey(7), B, 256, 0.1, DT)


def consts():
    r = onp.random.RandomState(3)
    return FE.constants(r.randn(FE.BANDS) - 3.0, 0.5 + r.rand(FE.BANDS), DT)


# -- the front end -------------------------------------------------------------------

def test_frontend_matches_scipy_and_is_causal():
    x = onp.asarray(wave(B=2, T=400)[0])[..., 0].astype(onp.float64)
    d = FE.design()
    ref = onp.empty(x.shape + (FE.BANDS,))
    for j in range(FE.BANDS):
        y = lfilter(d["b"][j], onp.concatenate([[1.], d["a"][j]]), x, axis=-1)
        ref[..., j] = onp.log(lfilter([d["k"]], [1., -(1 - d["k"])], onp.abs(y), axis=-1) + FE.FLOOR)
    c0 = FE.constants(onp.zeros(FE.BANDS), onp.ones(FE.BANDS), DT)
    out = onp.asarray(FE.run_batch(c0, jnp.asarray(x, DT)), onp.float64)
    assert onp.abs(out - ref).max() <= (1e-10 if X64 else 1e-4) * onp.abs(ref).max()
    # causal: changing sample 200 leaves outputs 0..199 unchanged
    x2 = x.copy(); x2[:, 200] += 1.0
    out2 = onp.asarray(FE.run_batch(c0, jnp.asarray(x2, DT)), onp.float64)
    assert onp.array_equal(out[:, :200], out2[:, :200]) and not onp.allclose(out[:, 200:], out2[:, 200:])


def test_frontend_step_equals_run_and_carries_no_gradient():
    c = consts()
    x = wave(B=1, T=50)[0][0, :, 0]
    s = FE.init_state((), DT)
    vs = []
    for t in range(x.shape[0]):
        s, v = FE.step(c, s, x[t])
        vs.append(v)
    a, b = onp.asarray(jnp.stack(vs)), onp.asarray(FE.run(c, x))     # eager loop vs compiled scan
    assert onp.abs(a - b).max() <= EXACT * onp.abs(b).max()
    g = jax.grad(lambda z: FE.run_batch(c, z).sum())(x[None, :, None])
    assert float(jnp.abs(g).max()) == 0.0
    assert s.shape == (FE.BANDS, FE.STATE) and FE.describe()["trainable_parameters"] == 0


def test_fit_stats_standardise_the_training_array():
    X = onp.asarray(wave(B=4, T=300)[0], onp.float32)
    mu, sd = FE.fit_stats(X, batch=3)
    v = onp.asarray(FE.run_batch(FE.constants(mu, sd), jnp.asarray(X)), onp.float64)
    assert onp.abs(v.mean((0, 1))).max() < 1e-4 and onp.abs(v.std((0, 1)) - 1).max() < 1e-4


# -- learners behind the front end ---------------------------------------------------

def transport(rule, x, representation="polarized", lines=4, beta="1/200"):
    c = consts()
    V = onp.asarray(FE.run_batch(c, x), onp.float32)
    P = TM.make_projection("disc", 0, lines, FE.BANDS, jnp.float32)
    scale = [float(v) for v in TL.disc_scale(V, onp.asarray(P))]
    return RB.build_model("transport", 8, 8, 1, True, learning=rule, objective="pooled_features",
                          norm="layer", final_norm="layer", lines=lines, input_map="disc",
                          disc_scale=scale, batched=False, n_in=1, clock_scale=beta,
                          frontend=c, representation=representation)


def tss(rule, cells=5):
    return RB.build_model("tss", 8, 8, 1, True, learning=rule, objective="pooled_features",
                          norm="layer", final_norm="layer", cells=cells, batched=False, n_in=1,
                          frontend=consts())


def init(m, x):
    p = m.init({"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)}, x[0], None, None)
    return jax.tree_util.tree_map(lambda v: v.astype(DT), p["params"])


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


@pytest.mark.parametrize("rule", ["online", "current"])
def test_transport_stream_with_frontend_equals_reverse(rule):
    x, y, mk = wave()
    m = transport(rule, x)
    p = init(m, x)
    l0, g0, lg0 = reverse(m, p, x, y, mk)
    inner, fc = FE.unwrap(m)
    l1, g1, lg1 = ST.grad_fn("transport", inner, frontend=fc)(p, x, y, mk, LS)
    assert abs(float(l1 - l0)) <= EXACT * abs(float(l0))
    assert rel(g1, g0) <= EXACT and rel(lg1, lg0) <= EXACT


def test_transport_online_with_frontend_equals_full_bptt():
    x, y, mk = wave(T=80)
    p = init(transport("online", x), x)
    _, g_full, _ = reverse(transport("full", x), p, x, y, mk)
    inner, fc = FE.unwrap(transport("online", x))
    _, g1, _ = ST.grad_fn("transport", inner, frontend=fc)(p, x, y, mk, LS)
    assert rel(g1, g_full) <= EXACT


@pytest.mark.parametrize("rule", ["rtrl", "spatial"])
def test_tss_stream_with_frontend_equals_reverse(rule):
    x, y, mk = wave()
    m = tss(rule)
    p = init(m, x)
    assert p["tss"]["W"].shape == (5, FE.BANDS, 2)
    l0, g0, lg0 = reverse(m, p, x, y, mk)
    inner, fc = FE.unwrap(m)
    l1, g1, lg1 = ST.grad_fn("tss", inner, frontend=fc)(p, x, y, mk, LS)
    assert abs(float(l1 - l0)) <= EXACT * abs(float(l0))
    assert rel(g1, g0) <= EXACT and rel(lg1, lg0) <= EXACT


# -- the conventional two-payload comparator -------------------------------------------

def test_conventional_equals_polarized_without_orientation_and_sensitivity():
    """With the payload along the steering axis (bx = 0, so the sensitivity
    coupling d vanishes) and phi = 0, the conventional fields equal the
    polarized (h, l) registers exactly."""
    U, T = 3, 60
    theta = jnp.asarray([0.3, -1.1, 2.0], DT)
    r = jax.random.uniform(jax.random.PRNGKey(2), (T, U), DT, -.9, .9)
    X, Y = r * jnp.cos(theta), r * jnp.sin(theta)
    conv = TL.conventional_run(theta, X, Y, jnp.full((U,), .5, DT))
    PX, PY = TL.payload(X), TL.payload(Y)
    one, zero = jnp.ones((U,), DT), jnp.zeros((U,), DT)

    def body(carry, inp):
        f, lx, ly = carry
        x, y, px, py = inp
        f, feat, _ = TL.step(f, TL.clock(theta, x, y, beta=jnp.full((U,), .5, DT)), one, zero,
                             px, py, lx, ly, 2)
        return (f, px, py), feat
    _, pol = jax.lax.scan(body, (jnp.zeros((U, TL.NC, 2), DT), PX[0], PY[0]), (X, Y, PX, PY))
    assert float(jnp.abs(conv - pol).max()) <= (1e-14 if X64 else 1e-6)


def test_conventional_comparator_is_matched_and_its_gradient_is_exact():
    x, y, mk = wave(T=50)
    mc, mp = transport("full", x, "conventional"), transport("full", x)
    pc, pp = init(mc, x), init(mp, x)
    assert jax.tree_util.tree_structure(pc) == jax.tree_util.tree_structure(pp)
    assert TM.count_params(pc) == TM.count_params(pp)
    _, g, _ = reverse(mc, pc, x, y, mk)
    _, gp_, _ = reverse(mp, pc, x, y, mk)
    assert float(jnp.abs(g["steering"] - gp_["steering"]).max()) > 0     # a different representation
    if X64:
        lf = lambda p: reverse(mc, p, x, y, mk)[0]
        v = jax.tree_util.tree_map(lambda a: jax.random.normal(jax.random.PRNGKey(9), a.shape, DT), pc)
        eps = 1e-6
        fd = (lf(jax.tree_util.tree_map(lambda a, b: a + eps * b, pc, v))
              - lf(jax.tree_util.tree_map(lambda a, b: a - eps * b, pc, v))) / (2 * eps)
        an = sum(jnp.vdot(a, b) for a, b in zip(jax.tree_util.tree_leaves(g), jax.tree_util.tree_leaves(v)))
        assert abs(float(fd - an)) <= 1e-6 * abs(float(an))
    with pytest.raises(ValueError, match="rules full"):
        init(transport("current", x, "conventional"), x)


# -- the conventional comparator's exact streaming differentiation ------------------------

@pytest.mark.parametrize("beta", [None, 0.2])
def test_conventional_tangent_is_the_exact_jvp(beta):
    """The forward-mode register equals jax.jvp of the conventional forward,
    line by line; the forward itself is unchanged (bit-identical)."""
    U, T = 4, 90
    k = jax.random.split(jax.random.PRNGKey(4), 3)
    X = .7 * jnp.tanh(jax.random.normal(k[0], (T, U), DT))
    Y = .7 * jnp.tanh(jax.random.normal(k[1], (T, U), DT))
    th = TL.init_theta(k[2], U, DT)
    b = None if beta is None else jnp.full((U,), beta, DT)
    feat, resp = TL.conventional_run_tangent(th, X, Y, b)
    assert bool(jnp.array_equal(feat, TL.conventional_run(th, X, Y, b)))
    jv = jnp.stack([jax.jvp(lambda t: TL.conventional_run(t, X, Y, b), (th,),
                            (jnp.eye(U, dtype=DT)[u],))[1][:, u] for u in range(U)], 1)
    assert rel(resp, jv) <= EXACT
    g = jax.random.normal(k[0], feat.shape, DT)
    full = jax.grad(lambda t: jnp.vdot(g, TL.conventional_bank(t, X, Y, "full", b)))(th)
    online = jax.grad(lambda t: jnp.vdot(g, TL.conventional_bank(t, X, Y, "online", b)))(th)
    assert rel(online, full) <= EXACT


def test_conventional_online_custom_vjp_and_stream_equal_full_bptt():
    """Model level, behind the front end: the custom VJP (accelerated) and the
    genuinely streaming pooled engine give the full-BPTT gradient."""
    x, y, mk = wave(T=80)
    mf, mo = transport("full", x, "conventional"), transport("online", x, "conventional")
    p = init(mf, x)
    l0, g0, lg0 = reverse(mf, p, x, y, mk)
    l1, g1, lg1 = reverse(mo, p, x, y, mk)
    assert abs(float(l1 - l0)) <= EXACT * abs(float(l0)) and rel(g1, g0) <= EXACT
    inner, fc = FE.unwrap(mo)
    l2, g2, lg2 = ST.grad_fn("transport", inner, frontend=fc)(p, x, y, mk, LS)
    assert abs(float(l2 - l0)) <= EXACT * abs(float(l0))
    assert rel(g2, g0) <= EXACT and rel(lg2, lg0) <= EXACT
    inner_f, _ = FE.unwrap(mf)
    with pytest.raises(ValueError, match="rule online"):
        ST.grad_fn("transport", inner_f, frontend=fc)(p, x, y, mk, LS)


def test_conventional_stream_storage():
    x, _, _ = wave()
    inner, _ = FE.unwrap(transport("online", x, "conventional", lines=4))
    st = ST.persistent_scalars("transport", inner, FE.BANDS)
    assert st["recurrent"] == 4 * (24 + 2) and st["credit"] == 4 * 24
    pol, _ = FE.unwrap(transport("online", x, lines=4))
    sp = ST.persistent_scalars("transport", pol, FE.BANDS)
    assert sp["recurrent"] == 4 * (24 + 4) and sp["credit"] == 4 * 12
    assert st["pooled_objective"] == sp["pooled_objective"]


# -- grammar, runner, accounting ---------------------------------------------------------

def test_grammar():
    p = AR.parse("raw:transport:online:20:pooled:fe")
    assert p["name"] == "raw-transport-online-U20-pooled-fe-b1_200" and p["input"] == "raw"
    f = p["flags"]
    assert f[f.index("--clock_scale") + 1] == "1/200" and f[f.index("--frontend") + 1] == FE.NAME
    c = AR.parse("raw:transport:conventional:20:pooled:fe")["flags"]
    assert c[c.index("--learning") + 1] == "full" and c[c.index("--representation") + 1] == "conventional"
    o = AR.parse("raw:transport:conventional_online:16:pooled:fe:streaming")
    assert o["name"] == "raw-transport-conventional_online-U16-pooled-fe-b1_200-streaming"
    f = o["flags"]
    assert f[f.index("--learning") + 1] == "online" and f[f.index("--representation") + 1] == "conventional"
    assert f[f.index("--grad_impl") + 1] == "streaming"
    assert AR.parse("raw:tss:rtrl:170:pooled:fe")["name"] == "raw-tss-rtrl-P170-pooled-fe-ts100"
    assert AR.parse("raw:alpha_p_s5:full:pooled:fe")["name"] == "raw-alpha_p_s5-full-L2-pooled-fe"
    for bad in ("raw:transport:online:20:pooled", "raw:transport:full:20:pooled:fe:streaming",
                "raw:transport:conventional:20:pooled:fe:streaming",
                "raw:transport:conventional_online:20:per_step:fe",
                "raw:alpha_p_s5:spatial:per_step:fe:streaming", "raw:tss:rtrl:5:per_step:fe:streaming"):
        with pytest.raises(ValueError):
            AR.parse(bad)


def _small(spec):
    f = AR.parse(spec)["flags"]
    for k, v in (("--lines", "3"), ("--cells", "4"), ("--d_model", "8"), ("--ssm_size", "16")):
        if k in f:
            f[f.index(k) + 1] = v
    return f


@pytest.mark.parametrize("spec", ["raw:transport:online:20:pooled:fe",
                                  "raw:transport:online:20:pooled:fe:streaming",
                                  "raw:transport:current:20:pooled:fe:streaming",
                                  "raw:transport:conventional:20:pooled:fe",
                                  "raw:transport:conventional_online:20:pooled:fe",
                                  "raw:transport:conventional_online:20:pooled:fe:streaming",
                                  "raw:tss:rtrl:170:pooled:fe:streaming",
                                  "raw:alpha_p_s5:full:pooled:fe"])
def test_runner_end_to_end(tmp_path, spec):
    _small_raw_cache(tmp_path / "c", T=40)
    rec = RB.main(["--mode", "integration", "--data_cache", str(tmp_path / "c"), "--outdir",
                   str(tmp_path / "runs"), "--batch", "4", "--allow_cpu"] + _small(spec))
    assert onp.isfinite(rec["loss"]) and rec["grad_norm"] > 0
    st = rec["executed_storage"]
    assert st["frontend"] == FE.NAME and st["input_held"] == 40 and st["input_required_online"] == 1
    if spec.endswith(":streaming"):
        assert st["implementation"] == "streaming" and st["time_indexed"] == 0
        assert st["frontend_state"] == 60 and st["frontend_output_buffer"] == 0
        assert st["pooled_objective"]["total"] > 0
    else:
        assert st["implementation"] == "reverse" and st["frontend_output_buffer"] == 20 * 40
    if "tss" in spec:
        assert rec["params"]["total"] == 4 * (2 + 2 * 20) + 2 * 8 + 8 * 64 + 64 + 64 * 256 + 256 + 2570


def test_runner_refuses_transport_on_raw_without_the_frontend(tmp_path):
    _small_raw_cache(tmp_path / "c", T=40)
    f = [x for x in AR.parse("raw:transport:online:20:pooled:fe")["flags"]]
    i = f.index("--frontend"); del f[i:i + 2]
    with pytest.raises(SystemExit, match="without --frontend"):
        RB.main(["--mode", "integration", "--data_cache", str(tmp_path / "c"), "--outdir",
                 str(tmp_path / "runs"), "--batch", "4", "--allow_cpu"] + f)

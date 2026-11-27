"""The four-arm training path: native S5 / Rawat alpha-P-S5 x full BPTT / spatial-only.

    JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -m pytest tests/test_online_training.py -q
    JAX_ENABLE_X64=0 JAX_PLATFORMS=cpu python -m pytest tests/test_online_training.py -q

Links the Flax training substrate (s5/rawat_s5.py) to the validated reference
recurrence (s5/online, itself checked against the official PyTorch layer):
forward values, full-BPTT gradients and spatial-only gradients.
"""
import json

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from dataloaders import speech_commands10 as SC
from experiments.gp import rawat_benchmark as RB
from s5 import rawat_s5 as RS
from s5.online import network as N
from tests import synthetic_sc10_cache as SYN

X64 = jax.config.read("jax_enable_x64")
TOL = 1e-11 if X64 else 3e-5
ARMS = {"native_s5": "none", "alpha_p_s5": "alpha"}


def _substrate(arm, mode):
    ssm = RS.init_substrate_ssm(arm, **RB.ssm_kwargs(4, 16, blocks=2), scan_grad_mode=mode)
    return ssm(step_rescale=1.0)


def _reference(params, x, w, arm, spatial):
    """Sequential recurrence from the validated reference coefficients."""
    layer = {"Lambda_re": params["Lambda_re"], "Lambda_im": params["Lambda_im"],
             "B_re": params["B"][..., 0], "B_im": params["B"][..., 1],
             "log_step": params["log_step"][:, 0]}
    cfg = N.NetConfig(prospective=ARMS[arm], clip_eigs=RS.ARMS[arm]["clip_eigs"], norm="none")
    A, Bp, Bm = N.coefficients(layer, cfg)
    C = params["C"][..., 0] + 1j * params["C"][..., 1]
    sg = jax.lax.stop_gradient if spatial else (lambda v: v)

    def body(carry, xt):
        s, xp = carry
        s2 = A * sg(s) + Bp @ xt + (0 if Bm is None else Bm @ sg(xp))
        return (s2, xt), 2 * jnp.real(C @ s2) + params["D"] * xt
    s0 = jnp.zeros(A.shape, A.dtype)
    _, ys = jax.lax.scan(body, (s0, jnp.zeros_like(x[0])), x)
    return (ys * w).sum(), ys


@pytest.mark.parametrize("arm", list(ARMS))
@pytest.mark.parametrize("mode", ["full", "spatial"])
def test_substrate_matches_validated_reference(arm, mode):
    m = _substrate(arm, mode)
    x = jax.random.normal(jax.random.PRNGKey(1), (13, 4))
    w = jax.random.normal(jax.random.PRNGKey(2), (13, 4))
    params = m.init(jax.random.PRNGKey(0), x)["params"]
    if RS.ARMS[arm]["clip_eigs"]:            # keep away from the clip kink
        assert float(params["Lambda_re"].max()) < -1e-3

    def flax_loss(p):
        y = m.apply({"params": p}, x)
        return (y * w).sum(), y
    (l1, y1), g1 = jax.value_and_grad(flax_loss, has_aux=True)(params)
    (l2, y2), g2 = jax.value_and_grad(_reference, has_aux=True)(params, x, w, arm, mode == "spatial")
    np.testing.assert_allclose(y1, y2, rtol=TOL, atol=TOL)
    for k in ("Lambda_re", "Lambda_im", "B", "C", "D", "log_step"):
        a, b = np.asarray(g1[k]), np.asarray(g2[k])
        assert np.linalg.norm(a - b) <= TOL * max(1.0, np.linalg.norm(b)), (arm, mode, k)


def test_spatial_forward_is_unchanged_and_gradient_is_not():
    x = jax.random.normal(jax.random.PRNGKey(1), (20, 4))
    w = jax.random.normal(jax.random.PRNGKey(2), (20, 4))
    full, spat = _substrate("alpha_p_s5", "full"), _substrate("alpha_p_s5", "spatial")
    p = full.init(jax.random.PRNGKey(0), x)["params"]
    np.testing.assert_array_equal(full.apply({"params": p}, x), spat.apply({"params": p}, x))
    gf = jax.grad(lambda q: (full.apply({"params": q}, x) * w).sum())(p)["Lambda_re"]
    gs = jax.grad(lambda q: (spat.apply({"params": q}, x) * w).sum())(p)["Lambda_re"]
    assert float(jnp.linalg.norm(gf - gs)) > 1e-3 * float(jnp.linalg.norm(gf))


def test_spatial_mode_refuses_other_responses():
    ssm = RS.init_substrate_ssm("gp_fixed_m0", **RB.ssm_kwargs(4, 16, blocks=2),
                                scan_grad_mode="spatial")(step_rescale=1.0)
    with pytest.raises(ValueError, match="spatial"):
        ssm.init(jax.random.PRNGKey(0), jnp.zeros((5, 4)))


def test_objectives():
    logits = jax.random.normal(jax.random.PRNGKey(0), (3, 7, RB.D_OUTPUT))
    y = jnp.array([1, 4, 9])
    q = optax.smooth_labels(jax.nn.one_hot(y, RB.D_OUTPUT), 0.1)
    l, ev = RB.objective_loss(logits, y, "per_step", 0.1)
    want = np.mean([optax.softmax_cross_entropy(logits[:, t], q) for t in range(7)])
    np.testing.assert_allclose(l, want, rtol=1e-6)
    np.testing.assert_allclose(ev, logits.mean(1), rtol=1e-6)
    l, _ = RB.objective_loss(logits, y, "pooled_logits", 0.1)
    np.testing.assert_allclose(l, optax.softmax_cross_entropy(logits.mean(1), q).mean(), rtol=1e-6)
    l, ev = RB.objective_loss(logits[:, 0], y, "pooled_features", 0.1)
    np.testing.assert_allclose(l, optax.softmax_cross_entropy(logits[:, 0], q).mean(), rtol=1e-6)


@pytest.mark.parametrize("objective", RB.OBJECTIVES)
def test_parameter_counts_match_across_the_four_arms(objective):
    counts = set()
    for arm in ARMS:
        for learning in ("full", "spatial"):
            m = RB.build_model(arm, 8, 16, 2, True, learning, objective, "layer", "layer")
            v = m.init({"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)},
                       jnp.zeros((2, 11, SC.N_MFCC)), jnp.ones((2, 11)), None)
            counts.add(sum(x.size for x in jax.tree_util.tree_leaves(v["params"])))
    assert len(counts) == 1


@pytest.fixture
def cache(tmp_path):
    SYN.build(str(tmp_path / "cache"), n_train=64, n_val=32, n_test=32)
    return tmp_path


@pytest.mark.parametrize("arm", list(ARMS))
@pytest.mark.parametrize("learning", ["full", "spatial"])
def test_runner_integration_for_each_arm(cache, arm, learning):
    rec = RB.main(["--mode", "integration", "--arm", arm, "--learning", learning,
                   "--data_cache", str(cache / "cache"), "--outdir", str(cache / "runs"),
                   "--d_model", "8", "--ssm_size", "16", "--n_layers", "2", "--batch", "8",
                   "--norm", "layer", "--final_norm", "layer", "--allow_cpu"])
    assert np.isfinite(rec["loss"]) and np.isfinite(rec["grad_norm"])
    cfg = json.loads(next((cache / "runs").rglob("config.json")).read_text())
    want = RB.PUBLISHED_OBJECTIVE[learning]
    assert cfg["extra"]["objective"] == want and cfg["extra"]["learning"] == learning


def test_runner_refuses_wrong_split(cache):
    with pytest.raises(SystemExit, match="split scheme"):
        RB.main(["--mode", "integration", "--data_cache", str(cache / "cache"),
                 "--outdir", str(cache / "runs"), "--expect_split_scheme", "speaker_disjoint",
                 "--allow_cpu"])


def test_split_schemes_on_a_synthetic_tree(tmp_path):
    root = tmp_path / "sc"
    for w in SC.WORDS:
        (root / w).mkdir(parents=True)
        for spk in range(6):
            for k in range(2):
                (root / w / f"{spk:08x}_nohash_{k}.wav").write_bytes(b"")
    val = [f"{w}/{0:08x}_nohash_{k}.wav" for w in SC.WORDS for k in range(2)]
    test = [f"{w}/{1:08x}_nohash_{k}.wav" for w in SC.WORDS for k in range(2)]
    (root / "validation_list.txt").write_text("\n".join(val))
    (root / "testing_list.txt").write_text("\n".join(test))
    sd = SC.build_splits(str(root), scheme="speaker_disjoint")
    assert SC.speaker_overlap(sd) == {"train&val": 0, "train&test": 0, "val&test": 0}
    assert len(sd["val"]) == 20 and len(sd["test"]) == 20 and len(sd["train"]) == 80
    pub = SC.build_splits(str(root), scheme="published")
    assert sum(len(v) for v in pub.values()) == 120
    assert {k: len(v) for k, v in pub.items()} == {"train": 80, "val": 10, "test": 30}
    with pytest.raises(ValueError):
        SC.build_splits(str(root), scheme="random")

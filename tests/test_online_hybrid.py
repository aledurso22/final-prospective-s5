"""Selective temporal credit (hybrid rule), continuation from a checkpoint, packaging.

    JAX_PLATFORMS=cpu python -m pytest tests/test_online_hybrid.py -q
"""
import hashlib
import json
import os

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import serialization

from experiments.gp import rawat_benchmark as RB
from experiments.s5_online import package_checkpoint as PK
from tests import synthetic_sc10_cache as SYN

SHAPE = dict(d_model=8, ssm_size=16, n_layers=2)


def _models(arm="alpha_p_s5", objective="per_step"):
    kw = dict(objective=objective, norm="layer", final_norm="layer")
    full = RB.build_model(arm, *SHAPE.values(), True, learning="full", **kw)
    sp = RB.build_model(arm, *SHAPE.values(), True, learning="spatial", **kw)
    return full, sp


def _state(model, T=17):
    x = jax.random.normal(jax.random.PRNGKey(3), (4, T, 20))
    y = jnp.array([0, 3, 5, 9])
    v = model.init({"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)},
                   x, jnp.ones(x.shape[:2]), None)
    st = RB.TrainState.create(apply_fn=model.apply, params=v["params"], tx=optax.sgd(1e3),
                              batch_stats=v.get("batch_stats"))
    return st, x, y


def _grads(model, st, x, y):
    return jax.grad(lambda p: RB.loss_and_logits(p, st.batch_stats, model, x, y,
                                                 jax.random.PRNGKey(7), True, 0.1, "per_step")[0])(st.params)


def test_mask_grammar():
    full, _ = _models()
    st, _, _ = _state(full)
    leaves = lambda spec: {jax.tree_util.keystr(k): v for k, v in
                           jax.tree_util.tree_flatten_with_path(RB.exact_group_mask(st.params, spec))[0]}
    assert all(leaves("all").values()) and not any(leaves("none").values())
    poles = {k for k, v in leaves("poles").items() if v}
    assert poles and all(any(n in k for n in ("Lambda_re", "Lambda_im", "log_step")) for k in poles)
    assert len(poles) == 3 * SHAPE["n_layers"]
    l1b = [k for k, v in leaves("L1.B").items() if v]
    assert l1b == ["['encoder']['layers_1']['seq']['B']"]
    assert sum(leaves("poles+B+readout").values()) == 3 * 2 + 2 + 8   # readout: norm, proj, mlp_in, mlp_out
    for bad in ("lambda", "L9.poles", "Lx.B", "poles+nonsense"):
        with pytest.raises(ValueError):
            RB.exact_group_mask(st.params, bad)


@pytest.mark.parametrize("spec", ["all", "none", "poles", "L0.B+L1.poles+readout"])
def test_hybrid_step_uses_exact_gradient_exactly_where_selected(spec):
    full, sp = _models()
    st, x, y = _state(full)
    rng = jax.random.PRNGKey(7)
    new, *_ = RB.hybrid_train_step(st, x, y, rng, full, sp, 0.1, "per_step", spec)
    g_used = jax.tree_util.tree_map(lambda a, b: (a - b) / 1e3, st.params, new.params)   # sgd(1e3): no float32 loss
    g_full, g_sp = _grads(full, st, x, y), _grads(sp, st, x, y)
    mask = RB.exact_group_mask(st.params, spec)
    for m, u, f, s in zip(*(jax.tree_util.tree_leaves(t) for t in (mask, g_used, g_full, g_sp))):
        np.testing.assert_allclose(u, f if m else s, rtol=1e-5, atol=1e-7)
    if spec not in ("all", "none"):          # the two rules really differ on these groups
        diff = [float(jnp.abs(f - s).max()) for m, f, s in zip(*(jax.tree_util.tree_leaves(t)
                for t in (mask, g_full, g_sp))) if m]
        assert max(diff) > 1e-6


@pytest.fixture
def cache(tmp_path):
    SYN.build(str(tmp_path / "cache"), n_train=64, n_val=32, n_test=32)
    return tmp_path


def _train(cache, run, *extra):
    return RB.main(["--mode", "train", "--data_cache", str(cache / "cache"), "--run_dir", str(run),
                    "--d_model", "8", "--ssm_size", "16", "--n_layers", "2", "--batch", "8",
                    "--epochs", "2", "--norm", "layer", "--final_norm", "layer",
                    "--allow_cpu", *extra])


def test_spatial_run_then_hybrid_continuation_then_package(cache, tmp_path):
    sp_run = tmp_path / "native-spatial"
    s = _train(cache, sp_run, "--arm", "native_s5", "--learning", "spatial")
    assert s["best"]["epoch"] >= 0 and (sp_run / "best.msgpack").exists()
    hy_run = tmp_path / "native-hybrid"
    h = _train(cache, hy_run, "--arm", "native_s5", "--learning", "hybrid", "--objective",
               "per_step", "--exact_groups", "poles", "--init_from", f"{sp_run}:best")
    cfg = json.loads((hy_run / "config.json").read_text())
    assert cfg["extra"]["exact_groups"] == "poles" and cfg["extra"]["init_from"].endswith(":best")
    assert h["epochs_run"] == 2

    pkg = tmp_path / "pkg"
    ref = PK.package(str(sp_run), str(pkg), n_val=16)
    files = set(os.listdir(pkg))
    assert {"weights.msgpack", "architecture.json", "preprocessing.json", "val_batch.npz",
            "reference_grads.msgpack", "reference.json", "README.md", "SHA256SUMS"} <= files
    for line in (pkg / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((pkg / name).read_bytes()).hexdigest() == digest
    arch = json.loads((pkg / "architecture.json").read_text())
    assert arch["learning"] == "spatial" and arch["objective"] == "per_step" and arch["n_params"] > 0
    assert "test" not in json.dumps(json.loads((pkg / "reference.json").read_text())["split"])

    # an independent reload reproduces the packaged evaluation logits exactly
    import argparse
    c = json.loads((pkg / "run_config.json").read_text())["config"]
    args = argparse.Namespace(**c)
    _, eval_model, state, _ = RB.init_everything(args, 8)
    target = dict(params=state.params, opt_state=state.opt_state, step=np.asarray(state.step))
    restored = serialization.from_bytes(target, (pkg / "weights.msgpack").read_bytes())
    vb = np.load(pkg / "val_batch.npz")
    _, (logits, _) = RB.loss_and_logits(restored["params"], None, eval_model, jnp.asarray(vb["x"]),
                                        jnp.asarray(vb["y"]), None, False, 0.0, "per_step")
    np.testing.assert_array_equal(np.asarray(logits), vb["reference_eval_logits"])
    assert ref["cosine_spatial_vs_full"]["readout"] == pytest.approx(1.0, abs=1e-5)
    with pytest.raises(SystemExit, match="overwrite"):
        PK.package(str(sp_run), str(pkg))


def test_hybrid_requires_explicit_objective_and_groups_need_hybrid(cache):
    with pytest.raises(SystemExit):
        RB.main(["--mode", "integration", "--data_cache", str(cache / "cache"), "--learning",
                 "hybrid", "--allow_cpu"])
    with pytest.raises(SystemExit):
        RB.main(["--mode", "integration", "--data_cache", str(cache / "cache"),
                 "--exact_groups", "poles", "--allow_cpu"])

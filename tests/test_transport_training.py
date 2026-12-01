"""The transport arm inside the existing Speech Commands runner (synthetic cache).

    JAX_PLATFORMS=cpu python -m pytest tests/test_transport_training.py -q
"""
import json

import jax
import numpy as np
import pytest

from experiments.gp import rawat_benchmark as RB
from experiments.s5_online import package_checkpoint as PK
from tests import synthetic_sc10_cache as SYN


@pytest.fixture
def cache(tmp_path):
    SYN.build(str(tmp_path / "cache"), n_train=48, n_val=24, n_test=24)
    return tmp_path


def _run(cache, run, *extra, mode="train"):
    return RB.main(["--mode", mode, "--data_cache", str(cache / "cache"), "--run_dir", str(run),
                    "--arm", "transport", "--lines", "3", "--objective", "per_step",
                    "--norm", "layer", "--final_norm", "layer", "--batch", "8",
                    "--epochs", "2", "--allow_cpu", *extra])


@pytest.mark.parametrize("rule", ["online", "full", "current"])
def test_transport_trains_under_each_rule(cache, tmp_path, rule):
    s = _run(cache, tmp_path / rule, "--learning", rule)
    assert s["epochs_run"] == 2 and s["best"]["epoch"] >= 0
    cfg = json.loads((tmp_path / rule / "config.json").read_text())
    assert cfg["extra"]["learning"] == rule and cfg["extra"]["arm_definition"]["lines"] == 3
    assert cfg["extra"]["params"]["steering"] == 3
    assert "steering angles wd=0" in cfg["extra"]["optimizer_groups"]


def test_online_and_full_take_identical_first_updates(cache, tmp_path):
    """Same init, batch and dropout key: exact online == BPTT to float32 accuracy."""
    recs = {r: _run(cache, tmp_path / f"i-{r}", "--learning", r, mode="integration")
            for r in ("online", "full")}
    assert abs(recs["online"]["loss"] - recs["full"]["loss"]) < 1e-5 * abs(recs["full"]["loss"])
    assert abs(recs["online"]["grad_norm"] - recs["full"]["grad_norm"]) < 1e-4 * recs["full"]["grad_norm"]


def test_rule_and_arm_combinations_are_refused(cache, tmp_path):
    for extra in (["--learning", "spatial"], ["--learning", "hybrid"]):
        with pytest.raises(SystemExit):
            _run(cache, tmp_path / "bad", *extra)
    with pytest.raises(SystemExit):        # S5 arms never accept the transport rules
        RB.main(["--mode", "integration", "--data_cache", str(cache / "cache"),
                 "--arm", "native_s5", "--learning", "online", "--objective", "per_step",
                 "--allow_cpu"])
    with pytest.raises(SystemExit):        # LayerNorm readout is required
        RB.main(["--mode", "integration", "--data_cache", str(cache / "cache"),
                 "--arm", "transport", "--lines", "2", "--learning", "online",
                 "--objective", "per_step", "--allow_cpu"])


def test_transport_checkpoint_packages_with_online_reference(cache, tmp_path):
    run = tmp_path / "pkg-run"
    _run(cache, run, "--learning", "online")
    ref = PK.package(str(run), str(tmp_path / "pkg"), n_val=8)
    assert ref["local_rule"] == "current"
    cos = ref["cosine_online_vs_full"]
    assert all(v is None or v > 1 - 1e-5 for v in cos.values()), cos


def _main(cache, run, *extra, mode="train"):
    return RB.main(["--mode", mode, "--data_cache", str(cache / "cache"), "--run_dir", str(run),
                    "--objective", "per_step", "--norm", "layer", "--final_norm", "layer",
                    "--batch", "8", "--epochs", "2", "--allow_cpu", *extra])


def test_transport_disc_map_records_its_training_scale(cache, tmp_path):
    s = _main(cache, tmp_path / "disc", "--arm", "transport", "--lines", "3",
              "--learning", "online", "--input_map", "disc")
    cfg = json.loads((tmp_path / "disc" / "config.json").read_text())
    d = cfg["extra"]["arm_definition"]
    assert d["input_map"] == "disc" and len(d["disc"]["scale"]) == 3
    assert cfg["config"]["disc_scale"] == d["disc"]["scale"]
    assert 0 <= d["disc"]["val_saturation_fraction"] < 0.05
    assert s["epochs_run"] == 2


@pytest.mark.parametrize("rule", ["rtrl", "spatial"])
def test_tss_trains_and_clips_log_tau(cache, tmp_path, rule):
    s = _main(cache, tmp_path / rule, "--arm", "tss", "--cells", "6", "--learning", rule)
    cfg = json.loads((tmp_path / rule / "config.json").read_text())
    assert cfg["extra"]["arm_definition"]["cells"] == 6
    assert "log_tau/omega wd=0" in cfg["extra"]["optimizer_groups"]
    assert s["epochs_run"] == 2


def test_structured_s5_freezes_the_input_projection(cache, tmp_path):
    from s5.checkpointing import restore_checkpoint
    run = tmp_path / "structured"
    _main(cache, run, "--arm", "native_s5", "--learning", "structured", "--n_layers", "1",
          "--d_model", "16", "--ssm_size", "16")
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["extra"]["params"]["fixed_input_projection"] == 20 * 16 + 16 + 2 * 16
    import argparse
    args = argparse.Namespace(**cfg["config"])
    _, _, state0, _ = RB.init_everything(args, 6)
    state, _, _ = restore_checkpoint(str(run), "last", state0, None)
    for path in (("encoder", "encoder"), ("encoder", "layers_0", "norm")):
        a, b = state0.params, state.params
        for k in path:
            a, b = a[k], b[k]
        assert all(np.array_equal(u, v) for u, v in zip(jax.tree_util.tree_leaves(a),
                                                        jax.tree_util.tree_leaves(b)))
    a = state0.params["encoder"]["layers_0"]["seq"]["Lambda_re"]
    assert not np.array_equal(a, state.params["encoder"]["layers_0"]["seq"]["Lambda_re"])


def test_new_rule_combinations_are_refused(cache, tmp_path):
    bad = [["--arm", "tss", "--cells", "4", "--learning", "full"],
           ["--arm", "tss", "--learning", "rtrl"],
           ["--arm", "native_s5", "--learning", "structured", "--n_layers", "2"],
           ["--arm", "alpha_p_s5", "--learning", "structured", "--n_layers", "1"],
           ["--arm", "native_s5", "--learning", "rtrl"]]
    for extra in bad:
        with pytest.raises(SystemExit):
            _main(cache, tmp_path / "bad", *extra, mode="integration")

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

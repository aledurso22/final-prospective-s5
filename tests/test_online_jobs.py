"""Cache preparation, gate bookkeeping and cluster scripts of the four-arm study.

    JAX_PLATFORMS=cpu python -m pytest tests/test_online_jobs.py -q
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np
import pytest

from dataloaders import speech_commands10 as SC
from experiments.s5_online import prepare_caches as PC
from experiments.s5_online import report as REP

ROOT = Path(__file__).resolve().parents[1]


def _wav_tree(root: Path, speakers=5, per=2):
    rng = np.random.default_rng(0)
    for w in SC.WORDS:
        (root / w).mkdir(parents=True)
        for s in range(speakers):
            for k in range(per):
                with wave.open(str(root / w / f"{s:08x}_nohash_{k}.wav"), "wb") as fh:
                    fh.setnchannels(1); fh.setsampwidth(2); fh.setframerate(16000)
                    fh.writeframes((rng.standard_normal(16000) * 3000).astype("<i2").tobytes())
    (root / "validation_list.txt").write_text("\n".join(f"{w}/{0:08x}_nohash_{k}.wav" for w in SC.WORDS for k in range(per)))
    (root / "testing_list.txt").write_text("\n".join(f"{w}/{1:08x}_nohash_{k}.wav" for w in SC.WORDS for k in range(per)))
    return root


def test_prepare_caches_both_schemes_and_idempotence(tmp_path):
    pytest.importorskip("torchaudio")
    data = _wav_tree(tmp_path / "sc")
    rep = PC.main(["--data_root", str(data), "--out_root", str(tmp_path / "caches")])
    assert rep["published"]["status"] == rep["speaker_disjoint"]["status"] == "prepared"
    assert rep["speaker_disjoint"]["speaker_overlap"] == {"train&val": 0, "train&test": 0, "val&test": 0}
    assert sum(rep["published"]["counts"].values()) == 100
    again = PC.main(["--data_root", str(data), "--out_root", str(tmp_path / "caches")])
    assert again["published"]["status"] == "verified"
    _, m = SC.load_splits(rep["published"]["cache"], ("train",))
    assert m["split_scheme"] == "published"
    # a cache recorded under another scheme is refused, never overwritten
    mpath = Path(rep["published"]["cache"]) / "manifest.json"
    man = json.loads(mpath.read_text()); man["split_scheme"] = "legacy"; mpath.write_text(json.dumps(man))
    with pytest.raises(SystemExit, match="split"):
        PC.ensure(str(data), str(tmp_path / "caches"), "published")


def _gate_root(tmp_path, status="PASS", commit="abc"):
    root = tmp_path / "gate"
    (root / "probe").mkdir(parents=True)
    (root / "GATE").write_text(status + "\n")
    (root / "run_metadata.txt").write_text(f"commit={commit}\njob=1\n")
    return root


def test_check_gate(tmp_path):
    assert "PASS" in REP.check_gate(_gate_root(tmp_path), "abc")
    with pytest.raises(SystemExit, match="another commit"):
        REP.check_gate(_gate_root(tmp_path / "b"), "def")
    with pytest.raises(SystemExit, match="FAIL"):
        REP.check_gate(_gate_root(tmp_path / "c", "FAIL"), "abc")
    with pytest.raises(SystemExit):
        REP.check_gate(tmp_path / "missing", "abc")


def test_reports_tolerate_missing_and_partial_files(tmp_path):
    root = _gate_root(tmp_path)
    (root / "probe" / "gradcheck_x64.json").write_text("{broken")
    (root / "probe" / "scaling_published_L2.json").write_text(json.dumps({"rows": [
        {"T": 161, "arm": "native_s5", "learning": "full", "step_s_median": 0.01, "seq_per_s": 3200.0,
         "peak_bytes": None}, {"T": 2576, "arm": "native_s5", "learning": "full", "error": "OOM"}]}))
    text = REP.gate(root)
    assert "gate: PASS" in text and "ERROR OOM" in text and "peak n/a GiB" in text
    assert "No test number" in REP.train(tmp_path / "nothing-here")


def _clean_sha():
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True).strip():
        pytest.skip("scripts refuse a modified checkout; run after committing")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


@pytest.mark.parametrize("name,tokens,wrong", [("gate", "0", "0,1"), ("train", "0,1,2,3", "0,1,1,2")])
def test_scripts_syntax_dryrun_and_gpu_count(tmp_path, name, tokens, wrong):
    path = ROOT / f"bin/run_experiments/cluster_s5_online_{name}.sh"
    subprocess.run(["bash", "-n", str(path)], check=True)
    sha = _clean_sha()
    env = {**os.environ, "EXPECTED_COMMIT": sha, "DRY_RUN": "1", "SLURM_JOB_ID": "4242",
           "CUDA_VISIBLE_DEVICES": tokens, "PROSPECTIVE_VENV": sys.prefix,
           "PROSPECTIVE_RUNS": str(tmp_path), "GATE_ROOT": str(tmp_path / "gate"),
           "PROTOCOL": "controlled", "SEED": "0"}
    done = subprocess.run(["bash", str(path)], cwd=ROOT, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "DRY_RUN" in done.stdout
    assert not (tmp_path / "s5-online").exists()
    bad = subprocess.run(["bash", str(path)], cwd=ROOT, env={**env, "CUDA_VISIBLE_DEVICES": wrong},
                         capture_output=True, text=True)
    assert bad.returncode != 0 and "exactly" in bad.stderr


def test_train_script_protocol_guards(tmp_path):
    path = ROOT / "bin/run_experiments/cluster_s5_online_train.sh"
    sha = _clean_sha()
    env = {**os.environ, "EXPECTED_COMMIT": sha, "DRY_RUN": "1", "SLURM_JOB_ID": "4242",
           "CUDA_VISIBLE_DEVICES": "0,1,2,3", "PROSPECTIVE_VENV": sys.prefix,
           "PROSPECTIVE_RUNS": str(tmp_path), "GATE_ROOT": str(tmp_path / "gate"), "SEED": "0"}
    run = lambda **kw: subprocess.run(["bash", str(path)], cwd=ROOT, env={**env, **kw},
                                      capture_output=True, text=True)
    assert run().returncode != 0                                   # PROTOCOL required
    assert run(PROTOCOL="published", OBJECTIVE="per_step").returncode != 0
    pub = run(PROTOCOL="published")
    assert pub.returncode == 0 and "pooled_features" in pub.stdout and "per_step" in pub.stdout
    ctl = run(PROTOCOL="controlled", OBJECTIVE="pooled_features")
    assert ctl.returncode == 0 and ctl.stdout.count("objective=pooled_features") == 4
    assert "sc10_mfcc_speaker_disjoint" in ctl.stdout


def test_train_script_arm_lists_and_hybrid_guards(tmp_path):
    path = ROOT / "bin/run_experiments/cluster_s5_online_train.sh"
    sha = _clean_sha()
    env = {**os.environ, "EXPECTED_COMMIT": sha, "DRY_RUN": "1", "SLURM_JOB_ID": "4242",
           "PROSPECTIVE_VENV": sys.prefix, "PROSPECTIVE_RUNS": str(tmp_path),
           "GATE_ROOT": str(tmp_path / "gate"), "SEED": "0", "PROTOCOL": "controlled"}
    run = lambda **kw: subprocess.run(["bash", str(path)], cwd=ROOT, env={**env, **kw},
                                      capture_output=True, text=True)
    pair = run(ARMS="native_s5:full native_s5:spatial", CUDA_VISIBLE_DEVICES="0,1")
    assert pair.returncode == 0 and "2 train workers" in pair.stdout
    assert run(ARMS="native_s5:full native_s5:spatial", CUDA_VISIBLE_DEVICES="0,1,2,3").returncode != 0
    hyb = run(ARMS="native_s5:hybrid:poles native_s5:hybrid:L1.B+readout", CUDA_VISIBLE_DEVICES="0,1",
              INIT_FROM="/some/run:best")
    assert hyb.returncode == 0 and "exact=L1.B+readout" in hyb.stdout and "/some/run:best" in hyb.stdout
    for bad in ("native_s5:hybrid", "native_s5:full:poles", "gp_rho:full", "native_s5:tbptt"):
        assert run(ARMS=bad, CUDA_VISIBLE_DEVICES="0").returncode != 0, bad
    assert run(ARMS="native_s5:hybrid:poles", CUDA_VISIBLE_DEVICES="0",
               PROTOCOL="published").returncode != 0


def test_train_script_transport_arms(tmp_path):
    path = ROOT / "bin/run_experiments/cluster_s5_online_train.sh"
    sha = _clean_sha()
    env = {**os.environ, "EXPECTED_COMMIT": sha, "DRY_RUN": "1", "SLURM_JOB_ID": "4242",
           "PROSPECTIVE_VENV": sys.prefix, "PROSPECTIVE_RUNS": str(tmp_path),
           "GATE_ROOT": str(tmp_path / "gate"), "SEED": "0", "PROTOCOL": "controlled"}
    run = lambda **kw: subprocess.run(["bash", str(path)], cwd=ROOT, env={**env, **kw},
                                      capture_output=True, text=True)
    ok = run(ARMS="transport:online:20 transport:full:20 native_s5:full", CUDA_VISIBLE_DEVICES="0,1,2")
    assert ok.returncode == 0 and "3 train workers" in ok.stdout
    assert "transport online" in ok.stdout and "objective=per_step" in ok.stdout
    for bad in ("transport:spatial:20", "transport:hybrid:20", "transport:online",
                "transport:online:0", "native_s5:online", "native_s5:current"):
        assert run(ARMS=bad, CUDA_VISIBLE_DEVICES="0").returncode != 0, bad
    assert run(ARMS="transport:online:20", CUDA_VISIBLE_DEVICES="0",
               PROTOCOL="published").returncode != 0


def test_gate_dry_run_lists_transport_steps(tmp_path):
    path = ROOT / "bin/run_experiments/cluster_s5_online_gate.sh"
    env = {**os.environ, "EXPECTED_COMMIT": _clean_sha(), "DRY_RUN": "1", "SLURM_JOB_ID": "4242",
           "CUDA_VISIBLE_DEVICES": "0", "PROSPECTIVE_VENV": sys.prefix,
           "PROSPECTIVE_RUNS": str(tmp_path)}
    done = subprocess.run(["bash", str(path)], cwd=ROOT, env=env, capture_output=True, text=True)
    assert done.returncode == 0 and "transport-validate-x64" in done.stdout
    assert "transport-resources" in done.stdout

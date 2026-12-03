"""Raw-waveform alpha-P-S5 pilot: cache, runner plumbing, arm grammar, chain.

    JAX_PLATFORMS=cpu python -m pytest tests/test_raw_audio_pilot.py -q

Structural checks on tiny synthetic data (nothing here is evidence about
accuracy). The T = 16000 gradient, memory and runtime validation is
experiments/raw_audio/pilot_check.py, run by the gate with GATE_RAW=1.
"""
import json
import os
import subprocess
import wave
from argparse import Namespace
from pathlib import Path

import jax
import numpy as np
import pytest

from dataloaders import speech_commands10 as SC
from dataloaders import speech_commands_raw as RAW
from experiments.gp import rawat_benchmark as RB
from experiments.raw_audio import prepare_cache as PREP
from experiments.transport import arms as AR

ROOT = Path(__file__).resolve().parents[1]
PILOT = ["raw:alpha_p_s5:full:per_step", "raw:alpha_p_s5:spatial:per_step",
         "raw:alpha_p_s5:full:pooled", "raw:alpha_p_s5:spatial:pooled"]


def _wav(path, n, seed):
    s = (np.random.RandomState(seed).randn(n) * 3000).clip(-32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(s.tobytes())
    return s


def _tree(root):
    """Speaker-disjoint synthetic tree; TEST files are not valid WAVs, so any
    attempt to decode one raises."""
    val, test = [], []
    for li, wd in enumerate(SC.WORDS):
        (root / wd).mkdir(parents=True)
        for spk in range(4):
            name = f"{spk:08x}_nohash_0.wav"
            rel = f"{wd}/{name}"
            if spk == 3:
                (root / rel).write_bytes(b"NOT A WAV")
                test.append(rel)
            else:
                _wav(root / rel, 12000 if spk == 0 else 17000, 10 * li + spk)
                if spk == 2:
                    val.append(rel)
    (root / "validation_list.txt").write_text("\n".join(val))
    (root / "testing_list.txt").write_text("\n".join(test))


@pytest.fixture(scope="module")
def raw_cache(tmp_path_factory):
    t = tmp_path_factory.mktemp("raw")
    _tree(t / "sc")
    cache, m, status = PREP.ensure(str(t / "sc"), str(t / "caches"))
    return t, cache, m, status


def test_cache_never_decodes_test_and_records_the_input(raw_cache):
    t, cache, m, status = raw_cache
    assert status == "prepared"
    assert RAW.input_spec(m) == (16000, 1, "raw")
    assert m["counts"] == {"train": 20, "val": 10, "test": 10}
    assert sorted(os.listdir(cache)) == ["manifest.json", "train_x.npy", "train_y.npy",
                                         "val_x.npy", "val_y.npy"]
    assert "test" not in m["feature_sha256"]
    # the same split digests as the MFCC pipeline would record
    sp = SC.build_splits(str(t / "sc"), scheme="speaker_disjoint")
    assert m["file_list_sha256"]["test"] == SC._sha256_bytes(
        "\n".join(f"{p}\t{y}" for p, y in sp["test"]).encode())
    data, _ = SC.load_splits(cache, ("train", "val"))
    X = np.asarray(data["train"][0], np.float64)
    assert X.shape == (20, 16000, 1)
    assert abs(X.mean()) < 1e-6 and abs(X.std() - 1) < 1e-5     # training standardization
    with pytest.raises((KeyError, FileNotFoundError)):            # test was never built
        SC.load(cache)
    # second call verifies, never rebuilds
    assert PREP.ensure(str(t / "sc"), str(t / "caches"))[2] == "verified"
    assert PREP.ensure(str(t / "sc"), str(t / "caches"), verify_only=True)[2] == "verified"
    with pytest.raises(SystemExit):
        PREP.ensure(str(t / "sc"), str(t / "elsewhere"), verify_only=True)


def test_padding_and_truncation_match_the_mfcc_front_end(raw_cache):
    t, cache, m, _ = raw_cache
    mu, sd = m["standardization"]["mean"][0], m["standardization"]["std"][0]
    data, _ = SC.load_splits(cache, ("train",))
    X, Y = data["train"]
    sp = SC.build_splits(str(t / "sc"), scheme="speaker_disjoint")["train"]
    for i, (rel, y) in enumerate(sp[:4]):
        w = SC._decode_wav(str(t / "sc" / rel))
        want = np.zeros(16000, np.float32)
        want[:min(16000, len(w))] = w[:16000]
        np.testing.assert_allclose(X[i, :, 0], (want - mu) / sd, rtol=1e-6, atol=1e-6)
        assert Y[i] == y


def _small_raw_cache(path, T=48, n=(16, 8)):
    """Raw-format manifest with a short T, for fast runner checks."""
    os.makedirs(path)
    rs = np.random.RandomState(0)
    m = dict(words=list(SC.WORDS), split_seed=0, split_scheme="speaker_disjoint",
             input=dict(RAW.INPUT, seq_len=T), counts={}, file_list_sha256={},
             feature_sha256={}, standardization=dict(mean=[0.0], std=[1.0]))
    for name, k in zip(("train", "val"), n):
        np.save(os.path.join(path, f"{name}_x.npy"), rs.randn(k, T, 1).astype(np.float32))
        np.save(os.path.join(path, f"{name}_y.npy"), (np.arange(k) % 10).astype(np.int32))
        m["counts"][name] = k
        m["file_list_sha256"][name] = "SYNTHETIC"
        m["feature_sha256"][name] = dict(x=SC._sha256_file(os.path.join(path, f"{name}_x.npy")),
                                         y=SC._sha256_file(os.path.join(path, f"{name}_y.npy")))
    with open(os.path.join(path, "manifest.json"), "w") as fh:
        json.dump(m, fh)


def _flags(spec):
    f = AR.parse(spec)["flags"]
    i = f.index("--d_model"); f[i + 1] = "8"
    i = f.index("--ssm_size"); f[i + 1] = "16"
    return f


@pytest.mark.parametrize("spec", PILOT + ["raw:alpha_p_s5:spatial:per_step:streaming"])
def test_runner_trains_every_pilot_configuration_on_raw_input(tmp_path, spec):
    _small_raw_cache(tmp_path / "c")
    rec = RB.main(["--mode", "integration", "--data_cache", str(tmp_path / "c"),
                   "--outdir", str(tmp_path / "runs"), "--batch", "4", "--allow_cpu"] + _flags(spec))
    assert np.isfinite(rec["loss"]) and np.isfinite(rec["grad_norm"])
    cfg = json.loads(next((tmp_path / "runs").rglob("config.json")).read_text())
    assert cfg["config"]["seq_len"] == 48 and cfg["config"]["n_in"] == 1
    assert cfg["config"]["input_kind"] == "raw"
    assert cfg["extra"]["data_manifest"]["input"]["kind"] == "raw_waveform"
    want = "pooled_features" if spec.split(":")[3] == "pooled" else "per_step"
    assert cfg["extra"]["objective"] == want
    assert cfg["extra"]["grad_impl"] == ("streaming" if spec.endswith("streaming") else "reverse")


def test_the_four_configurations_have_identical_parameters(tmp_path):
    counts = set()
    for spec in PILOT:
        a = AR.parse(spec)["flags"]
        args = Namespace(arm="alpha_p_s5", d_model=64, ssm_size=64, n_layers=2,
                         learning=a[a.index("--learning") + 1],
                         objective=a[a.index("--objective") + 1], norm="layer",
                         final_norm="layer", seed=0, lr=1e-3, lr_final=1e-6, epochs=3,
                         weight_decay=1e-4, ssm_weight_decay=None, grad_clip=1.0,
                         seq_len=40, n_in=1)
        _, _, st, _ = RB.init_everything(args, 10)
        counts.add((sum(int(v.size) for v in jax.tree_util.tree_leaves(st.params)),
                    str(jax.tree_util.tree_structure(st.params))))
    assert len(counts) == 1 and next(iter(counts))[0] == 48906


def test_runner_refuses_mismatched_input_and_the_transport_learner(tmp_path):
    _small_raw_cache(tmp_path / "c")
    base = ["--mode", "integration", "--data_cache", str(tmp_path / "c"), "--outdir",
            str(tmp_path / "runs"), "--batch", "4", "--allow_cpu"]
    with pytest.raises(SystemExit, match="cache input is 'raw'"):
        RB.main(base + _flags("raw:alpha_p_s5:full:per_step")[:-2] + ["--expect_input", "mfcc"])
    with pytest.raises(SystemExit, match="not enabled"):
        RB.main(base + AR.parse("transport:online:4")["flags"][:-2])
    # TSS is enabled on the raw sample (raw campaign, docs/RAW_AUDIO_CAMPAIGN.md):
    # n_in comes from the manifest (1), parameters from the cell count
    rec = RB.main(base + AR.parse("raw:tss:rtrl:6:pooled")["flags"])
    assert rec["params"]["total"] == 6 * 4 + 2 * 12 + 12 * 64 + 64 + 64 * 256 + 256 + 2570


def test_mfcc_configs_keep_their_input_shape():
    assert RB.input_shape(Namespace()) == (161, 20)          # configs written before the pilot
    assert RB.input_shape(Namespace(seq_len=16000, n_in=1)) == (16000, 1)


def test_arm_grammar_for_the_pilot():
    names = [AR.parse(s)["name"] for s in PILOT]
    assert names == ["raw-alpha_p_s5-full-L2-per_step", "raw-alpha_p_s5-spatial-L2-per_step",
                     "raw-alpha_p_s5-full-L2-pooled", "raw-alpha_p_s5-spatial-L2-pooled"]
    for s in PILOT:
        p = AR.parse(s)
        assert p["input"] == "raw" and "--grad_impl" not in p["flags"]      # reverse mode
        assert p["flags"][p["flags"].index("--expect_input") + 1] == "raw"
        # identical architecture and protocol flags; only the rule and objective differ
        rest = [f for f in p["flags"] if f not in ("full", "spatial", "per_step", "pooled_features")]
        assert rest == [f for f in AR.parse(PILOT[0])["flags"]
                        if f not in ("full", "spatial", "per_step", "pooled_features")]
    st = AR.parse("raw:alpha_p_s5:spatial:per_step:streaming")
    assert st["flags"][-2:] == ["--grad_impl", "streaming"]
    for bad in ("raw:alpha_p_s5:full:per_step:streaming", "raw:alpha_p_s5:spatial:pooled:streaming",
                "raw:transport:online:per_step", "raw:alpha_p_s5:full:pooled_logits"):
        with pytest.raises(ValueError):
            AR.parse(bad)
    # MFCC arms are unchanged
    assert AR.parse("alpha_p_s5:spatial")["flags"] == [
        "--arm", "alpha_p_s5", "--learning", "spatial", "--d_model", "64", "--ssm_size", "64",
        "--n_layers", "2", "--objective", "per_step", "--norm", "layer", "--final_norm", "layer",
        "--expect_split_scheme", "speaker_disjoint", "--grad_impl", "streaming"]


def _bash(cmd):
    return subprocess.run(["bash", "-c", f"source bin/run_experiments/study_common.sh >/dev/null; {cmd}"],
                          cwd=ROOT, capture_output=True, text=True,
                          env={**os.environ, "STUDY_RUNS": "/tmp", "STUDY_TMP": "/tmp/study-tmp-test",
                               "CACHE_ROOT": "/X"}).stdout.split()


def test_group_and_cache_selection():
    assert _bash("group_arms raw-pilot") == PILOT
    assert _bash("group_profile_extra raw-pilot") == ["raw:alpha_p_s5:spatial:per_step:streaming"]
    assert _bash("arm_cache raw:alpha_p_s5:full:pooled") == ["/X/sc10_raw_speaker_disjoint"]
    assert _bash("arm_cache alpha_p_s5:full") == ["/X/sc10_mfcc_speaker_disjoint"]
    assert not set(PILOT) & set(_bash('echo "$ALL_ARMS"'))      # MFCC gates do not need the raw cache


def test_submit_chain_for_the_raw_pilot(tmp_path):
    """rawcache -> gate (GATE_RAW=1) -> smoke -> profile -> train, each afterok
    (sbatch intercepted; nothing reaches Slurm)."""
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "sbatch").write_text('#!/bin/bash\nn=$(( $(cat "$CAPTURE/n" 2>/dev/null || echo 0) + 1 ))\n'
                                 'echo $n > "$CAPTURE/n"\nprintf "%s\\n" "$@" > "$CAPTURE/args$n"\necho $((100+n))\n')
    (fake / "sbatch").chmod(0o755)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                         text=True).stdout.strip()
    env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}", "CAPTURE": str(tmp_path),
           "STUDY_RUNS": str(tmp_path / "runs")}
    r = subprocess.run(["bash", "slurm/submit_group.sh", sha, "raw-pilot", "1"], cwd=ROOT,
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    jobs = [(tmp_path / f"args{i}").read_text().split("\n") for i in range(1, 6)]
    scripts = [next(a for a in j if a.endswith(".sbatch")).rsplit("/", 1)[1] for j in jobs]
    assert scripts == ["raw_cache.sbatch", "gate.sbatch", "smoke.sbatch", "profile.sbatch",
                       "train.sbatch"]
    assert "--export=ALL,GATE_RAW=1" in jobs[1]
    for i in range(1, 5):
        assert f"--dependency=afterok:{100 + i}" in jobs[i], jobs[i]
    assert jobs[4][-4:-1] == [sha, "raw-pilot", "1"]
    assert "#SBATCH --nodelist=pgi15-gpu13" in (ROOT / "slurm" / "raw_cache.sbatch").read_text()


def test_paired_contrasts(tmp_path):
    from experiments.raw_audio import paired as PA
    vals = {0: (90, 80, 92, 81), 1: (91, 79, 93, 82), 2: (89, 81, 91, 80)}
    groups = []
    for seed, v in vals.items():
        g = tmp_path / f"train-raw-pilot-seed{seed}"
        for (k, name), acc in zip(PA.ARMS.items(), v):
            (g / name).mkdir(parents=True)
            (g / name / "summary.json").write_text(json.dumps(
                dict(best=dict(accuracy=acc / 100, epoch=5), completed=True, epochs_run=26)))
        groups.append(str(g))
    out = PA.main(groups + ["--out", str(tmp_path / "p.json")])
    c = out["contrasts"]
    assert c["spatial-full | per_step"]["per_seed_pp"] == pytest.approx([-10, -12, -8])
    assert c["spatial-full | pooled"]["mean_pp"] == pytest.approx(-11)
    assert c["interaction"]["per_seed_pp"] == pytest.approx([-1, 1, -3])
    assert c["Rawat pairing: spatial/per_step - full/pooled"]["mean_pp"] == pytest.approx(-12)
    assert c["spatial-full | per_step"]["same_sign_all_seeds"] and out["all_completed"]

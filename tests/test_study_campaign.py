"""Campaign tooling: arm grammar, group presets, launcher guards, summaries.

    JAX_PLATFORMS=cpu python -m pytest tests/test_study_campaign.py -q
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.gp import rawat_benchmark as RB
from experiments.transport import arms as AR
from experiments.transport import summarize as SUM
from tests import synthetic_sc10_cache as SYN

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("g0-priority", "g1-pilot-shallow", "g2-pilot-s5", "g3-shallow-controls",
          "g4-matched-reference", "g5-clock", "raw-pilot")


def _group(name):
    out = subprocess.run(["bash", "-c", f'source bin/run_experiments/study_common.sh >/dev/null; group_arms {name}'],
                         cwd=ROOT, capture_output=True, text=True,
                         env={**os.environ, "STUDY_RUNS": "/tmp", "STUDY_TMP": "/tmp/study-tmp-test"})
    return out.stdout.split()


def test_arm_grammar():
    assert AR.parse("transport:online:12")["flags"][:8] == [
        "--arm", "transport", "--learning", "online", "--lines", "12", "--input_map", "disc"]
    assert AR.parse("native_s5:full@L1")["name"] == "native_s5-full-L1"
    assert AR.parse("alpha_p_s5:spatial", n_layers=2)["name"] == "alpha_p_s5-spatial-L2"
    assert "--n_layers" in AR.parse("native_s5:structured")["flags"]
    for bad in ("transport:spatial:12", "tss:full:10", "native_s5:structured@L2", "gp_rho:full",
                "transport:online:0", "tss:rtrl", "native_s5:online"):
        with pytest.raises(ValueError):
            AR.parse(bad)


def test_group_presets_are_valid_and_cover_the_campaign():
    seen = []
    for g in GROUPS:
        arms = _group(g)
        assert 1 <= len(arms) <= 4, g
        names = [AR.parse(a)["name"] for a in arms]
        assert len(set(names)) == len(names)
        seen += arms
    for must in ("transport:online:12", "transport:full:12", "transport:current:12", "tss:rtrl:109",
                 "tss:spatial:109", "native_s5:full", "native_s5:spatial", "native_s5:structured",
                 "alpha_p_s5:full", "alpha_p_s5:spatial"):
        assert must in seen, must


def test_priority_group_and_its_gradient_implementations():
    """g0: transport U20 online, TSS P177 rtrl, alpha-P 64/64/2 spatial and full.
    The three online rules train with the streaming engine; BPTT stays reverse."""
    arms = _group("g0-priority")
    assert arms == ["transport:online:20", "tss:rtrl:177", "alpha_p_s5:spatial",
                    "alpha_p_s5:full"]
    impl = {}
    for a in arms:
        f = AR.parse(a, n_layers=2)["flags"]
        impl[a] = f[f.index("--grad_impl") + 1] if "--grad_impl" in f else "reverse"
        if a.startswith("alpha_p_s5"):
            assert f[f.index("--d_model") + 1] == "64" and f[f.index("--n_layers") + 1] == "2"
    assert impl == {"transport:online:20": "streaming", "tss:rtrl:177": "streaming",
                    "alpha_p_s5:spatial": "streaming", "alpha_p_s5:full": "reverse"}
    for a in ("transport:full:12", "transport:current:12", "tss:spatial:109",
              "native_s5:structured", "native_s5:full"):
        assert "--grad_impl" not in AR.parse(a)["flags"], a


def _clean_sha():
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True).strip():
        pytest.skip("scripts refuse a modified checkout; run after committing")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def test_train_launcher_guards(tmp_path):
    env = {**os.environ, "EXPECTED_COMMIT": _clean_sha(), "DRY_RUN": "1", "STUDY_VENV": sys.prefix,
           "STUDY_RUNS": str(tmp_path), "STUDY_TMP": str(tmp_path / "tmp"), "SEED": "0",
           "GATE_ROOT": str(tmp_path / "gate")}
    run = lambda **kw: subprocess.run(["bash", "bin/run_experiments/study_train.sh"], cwd=ROOT,
                                      env={**env, **kw}, capture_output=True, text=True)
    ok = run(GROUP="g1-pilot-shallow", GPUS="0 1 2 3")
    assert ok.returncode == 0, ok.stderr
    assert "GPU 3: tss:rtrl:109" in ok.stdout and "GPU 0: transport:online:12" in ok.stdout
    assert run(GROUP="g1-pilot-shallow", GPUS="0 1 2").returncode != 0
    assert run(GROUP="g1-pilot-shallow", GPUS="0 1 1 2").returncode != 0
    assert run(GROUP="nope", GPUS="0").returncode != 0
    assert run(GROUP="x", ARMS="tss:rtrl:5 tss:rtrl:6 tss:rtrl:7 tss:rtrl:8 tss:rtrl:9",
               GPUS="0 1 2 3 4").returncode != 0
    assert run(GROUP="x", ARMS="transport:spatial:3", GPUS="0").returncode != 0
    custom = run(GROUP="extra", ARMS="tss:rtrl:5 native_s5:full@L1", GPUS="2 3")
    assert custom.returncode == 0 and "GPU 3: native_s5:full@L1" in custom.stdout


def test_summary_from_a_real_runner_group(tmp_path):
    SYN.build(str(tmp_path / "cache"), n_train=48, n_val=24, n_test=24)
    root = tmp_path / "train-g-seed0"
    for spec in ("transport:online:3", "tss:rtrl:4"):
        flags = [f for f in AR.parse(spec)["flags"] if f not in ("--expect_split_scheme", "speaker_disjoint")]
        RB.main(["--mode", "train", "--data_cache", str(tmp_path / "cache"), "--run_dir",
                 str(root / AR.parse(spec)["name"]), "--batch", "8", "--epochs", "3",
                 "--allow_cpu", *flags])
    rows = SUM.main([str(root)])
    assert len(rows) == 2 and all(r["epochs_run"] == 3 for r in rows)
    assert all(r["train_seconds_total"] > 0 and r["storage"] for r in rows)
    s = json.loads((root / "summary.json").read_text())
    assert "equal_compute" in s["rows"][0] and (root / "curves.csv").exists()


def test_submit_chain_is_strictly_sequential(tmp_path):
    """verify -> gate -> smoke -> profile -> g0-priority, each afterok on the
    previous one, every job on pgi15-gpu13 (sbatch intercepted; never Slurm)."""
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "sbatch").write_text('#!/bin/bash\nn=$(( $(cat "$CAPTURE/n" 2>/dev/null || echo 0) + 1 ))\n'
                                 'echo $n > "$CAPTURE/n"\nprintf "%s\\n" "$@" > "$CAPTURE/args$n"\necho $((100+n))\n')
    (fake / "sbatch").chmod(0o755)
    gate = tmp_path / "gate"
    (gate / "logs").mkdir(parents=True)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                         text=True).stdout.strip()
    env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}", "CAPTURE": str(tmp_path),
           "STUDY_RUNS": str(tmp_path / "runs")}
    r = subprocess.run(["bash", "slurm/submit_chain.sh", sha, str(gate)], cwd=ROOT,
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    jobs = [(tmp_path / f"args{i}").read_text().split("\n") for i in range(1, 6)]
    scripts = [next(a for a in j if a.endswith(".sbatch")).rsplit("/", 1)[1] for j in jobs]
    assert scripts == ["diagnose_gate.sbatch", "gate.sbatch", "smoke.sbatch",
                       "profile.sbatch", "train.sbatch"]
    assert not any(a.startswith("--dependency") for a in jobs[0])
    for i in range(1, 5):
        assert f"--dependency=afterok:{100 + i}" in jobs[i], jobs[i]
        assert "--kill-on-invalid-dep=yes" in jobs[i]
    assert jobs[4][-4:-1] == [sha, "g0-priority", "0"]
    for s in scripts:
        assert "#SBATCH --nodelist=pgi15-gpu13" in (ROOT / "slurm" / s).read_text()


def test_clock_group_is_the_priority_transport_with_fixed_clock_multipliers():
    """g5-clock: identical flags to the g0 transport arm plus --clock_scale only."""
    arms = _group("g5-clock")
    assert arms == ["transport:online:20:beta=1/2", "transport:online:20:beta=1/4",
                    "transport:online:20:beta=1/8", "transport:online:20:beta=1,1/2,1/4,1/8"]
    base = AR.parse("transport:online:20")["flags"]
    names = []
    for a, spec in zip(arms, ("1/2", "1/4", "1/8", "1,1/2,1/4,1/8")):
        p = AR.parse(a)
        i = p["flags"].index("--clock_scale")
        assert p["flags"][i + 1] == spec
        assert p["flags"][:i] + p["flags"][i + 2:] == base
        names.append(p["name"])
    assert names == ["transport-online-U20-disc-b1_2", "transport-online-U20-disc-b1_4",
                     "transport-online-U20-disc-b1_8", "transport-online-U20-disc-b1-1_2-1_4-1_8"]
    assert AR.parse("transport:online:20")["name"] == "transport-online-U20-disc"   # the control
    for bad in ("transport:online:20:beta=2", "transport:online:20:beta=0",
                "transport:online:20:beta=1,1/2,1/4"):
        with pytest.raises(ValueError):
            AR.parse(bad)


def test_submit_group_is_strictly_sequential(tmp_path):
    """gate -> smoke(group) -> profile(group) -> train(group), each afterok on the
    previous one, every job on pgi15-gpu13 (sbatch intercepted; never Slurm)."""
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "sbatch").write_text('#!/bin/bash\nn=$(( $(cat "$CAPTURE/n" 2>/dev/null || echo 0) + 1 ))\n'
                                 'echo $n > "$CAPTURE/n"\nprintf "%s\\n" "$@" > "$CAPTURE/args$n"\necho $((100+n))\n')
    (fake / "sbatch").chmod(0o755)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                         text=True).stdout.strip()
    env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}", "CAPTURE": str(tmp_path),
           "STUDY_RUNS": str(tmp_path / "runs")}
    r = subprocess.run(["bash", "slurm/submit_group.sh", sha, "g5-clock"], cwd=ROOT,
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    jobs = [(tmp_path / f"args{i}").read_text().split("\n") for i in range(1, 5)]
    scripts = [next(a for a in j if a.endswith(".sbatch")).rsplit("/", 1)[1] for j in jobs]
    assert scripts == ["gate.sbatch", "smoke.sbatch", "profile.sbatch", "train.sbatch"]
    assert not any(a.startswith("--dependency") for a in jobs[0])
    for i in range(1, 4):
        assert f"--dependency=afterok:{100 + i}" in jobs[i], jobs[i]
        assert "--kill-on-invalid-dep=yes" in jobs[i]
    assert jobs[1][-3:-1] == [sha, "g5-clock"] and jobs[2][-3:-1] == [sha, "g5-clock"]
    assert jobs[3][-4:-1] == [sha, "g5-clock", "0"]
    for s in scripts:
        assert "#SBATCH --nodelist=pgi15-gpu13" in (ROOT / "slurm" / s).read_text()
    bad = subprocess.run(["bash", "slurm/submit_group.sh", sha, "g9-none"], cwd=ROOT,
                         capture_output=True, text=True, env=env)
    assert bad.returncode != 0 and "unknown group" in bad.stderr

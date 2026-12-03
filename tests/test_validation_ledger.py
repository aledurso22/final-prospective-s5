"""The incremental validation ledger (experiments/validation): tracing, reuse
decisions and the full-validation policy, on throw-away git repositories."""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from experiments.validation import fingerprint as FP
from experiments.validation import impact as IM
from experiments.validation import ledger as LG

REPO = Path(__file__).resolve().parents[1]
HOOK = REPO / "experiments" / "validation" / "hook"

MOD = '''\
CONST = 1


def used(x):
    return x + CONST


def unused(x):
    return x * 2


def deco(f):
    return f


@deco
def decorated(x):
    return x - 1


class K:
    attr = 3

    def method(self):
        return self.attr
'''

RUN = '''\
import sys
from pathlib import Path
import pkg.mod as m
print(m.used(1), m.decorated(2), m.K().method())
print(Path("data/in.txt").read_text())
print(Path(sys.argv[1]).read_text())
'''


def git(repo, *a):
    return subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True,
                          text=True).stdout.strip()


def commit(repo, msg="c"):
    git(repo, "add", "-A")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", msg)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def world(tmp_path):
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "data").mkdir()
    (repo / "s5").mkdir()
    (repo / "pkg" / "__init__.py").write_text("")
    (repo / "pkg" / "mod.py").write_text(MOD)
    (repo / "run.py").write_text(RUN)
    (repo / "data" / "in.txt").write_text("tracked input\n")
    (repo / "s5" / "norm.py").write_text("def layer_norm():\n    return 0\n")
    (repo / "README.md").write_text("doc\n")
    git(repo, "init", "-q")
    c0 = commit(repo, "c0")
    ext = tmp_path / "cache"
    ext.mkdir()
    (ext / "x.npy").write_bytes(b"\x00" * 100)
    ledger = tmp_path / "ledger"
    return dict(repo=repo, c0=c0, ext=ext, ledger=ledger, tmp=tmp_path)


def run_step(w, name="step-a", argv=None, gate="gate1", extra_env=None, commit_=None):
    """What gate_step does: snapshot, traced run, status, record."""
    repo, root = w["repo"], w["tmp"] / gate
    (root / "status").mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(exist_ok=True)
    if not (root / "validation" / "env.json").exists():
        LG.begin(root, repo, commit_ or git(repo, "rev-parse", "HEAD"))
    argv = argv or [sys.executable, "run.py", str(w["ext"] / "x.npy")]
    tdir = root / "validation" / "trace" / name
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / "before.json").write_text(json.dumps(LG._files(root)))
    env = {**os.environ, "VALIDATION_TRACE_DIR": str(tdir), "VALIDATION_REPO": str(repo),
           "VALIDATION_WATCH": f"{w['ext']}{os.pathsep}{root}",
           "PYTHONPATH": f"{HOOK}{os.pathsep}{repo}", **(extra_env or {})}
    with open(root / "logs" / f"{name}.log", "w") as log:
        r = subprocess.run(argv, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT)
    (root / "status" / name).write_text("PASS\n" if r.returncode == 0 else f"FAIL exit={r.returncode}\n")
    return LG.record(root, repo, commit_ or git(repo, "rev-parse", "HEAD"), w["ledger"], name,
                     argv, tdir, tdir / "before.json")


def decide(w, argv=None, name="step-a", gate="gate2"):
    repo, root = w["repo"], w["tmp"] / gate
    for d in ("status", "logs"):
        (root / d).mkdir(parents=True, exist_ok=True)
    LG.begin(root, repo, git(repo, "rev-parse", "HEAD"))
    argv = argv or [sys.executable, "run.py", str(w["ext"] / "x.npy")]
    return LG.reuse(root, repo, git(repo, "rev-parse", "HEAD"), w["ledger"], name, argv)


def edit(w, path, old, new):
    p = w["repo"] / path
    s = p.read_text()
    assert old in s
    p.write_text(s.replace(old, new))
    return commit(w["repo"])


def test_trace_records_executed_functions_and_reads(world):
    rec, tr = run_step(world)
    assert rec["status"] == "PASS", (world["tmp"] / "gate1" / "logs" / "step-a.log").read_text()
    ex = tr["executed"]["pkg/mod.py"]
    src = MOD.splitlines()
    line = lambda s: next(i + 1 for i, l in enumerate(src) if l.startswith(s))
    assert line("def used") in ex and line("def unused") not in ex
    assert line("@deco") in ex                    # decorated: co_firstlineno is the decorator
    assert "pkg/mod.py" in tr["loaded"] and "run.py" in tr["loaded"]
    # the script itself is opened by the interpreter: a whole-file dependency
    assert tr["reads_repo"] == ["data/in.txt", "run.py"]
    assert list(tr["reads_external"]) == [str((world["ext"] / "x.npy").resolve())]
    assert not set(tr["flags"]) & LG.INCOMPLETE_FLAGS


def test_identical_commit_is_reused_with_evidence_marker(world):
    run_step(world)
    ok, msg = decide(world)
    assert ok, msg
    root = world["tmp"] / "gate2"
    assert (root / "status" / "step-a").read_text().strip() == "PASS"
    m = json.loads((root / "validation" / "reused" / "step-a.json").read_text())
    assert m["source_commit"] == world["c0"]
    assert (root / "logs" / "step-a.log").read_text().startswith("REUSED")
    assert "REUSED" in LG.summary(root)


def test_change_in_an_unexecuted_function_is_reused(world):
    run_step(world)
    edit(world, "pkg/mod.py", "return x * 2", "return x * 3")
    ok, msg = decide(world)
    assert ok, msg


def test_change_in_an_executed_function_reruns(world):
    run_step(world)
    edit(world, "pkg/mod.py", "return x + CONST", "return x + CONST + 0")
    ok, msg = decide(world)
    assert not ok and "executed function" in msg


def test_change_in_an_executed_decorated_function_reruns(world):
    run_step(world)
    edit(world, "pkg/mod.py", "return x - 1", "return x - 2")
    assert not decide(world)[0]


def test_module_level_and_class_body_changes_rerun(world):
    run_step(world)
    edit(world, "pkg/mod.py", "CONST = 1", "CONST = 2")
    ok, msg = decide(world)
    assert not ok and "module/class-level" in msg


def test_class_attribute_change_reruns(world):
    run_step(world)
    edit(world, "pkg/mod.py", "attr = 3", "attr = 4")
    assert not decide(world)[0]


def test_unrelated_file_and_doc_changes_are_reused(world):
    run_step(world)
    (world["repo"] / "README.md").write_text("changed doc\n")
    (world["repo"] / "pkg" / "new_module.py").write_text("X = 1\n")
    commit(world["repo"])
    ok, msg = decide(world)
    assert ok, msg


def test_kernel_change_forces_full_validation(world):
    run_step(world)
    edit(world, "s5/norm.py", "return 0", "return 1")         # never executed by the step
    ok, msg = decide(world)
    assert not ok and "FULL validation" in msg


def test_full_file_added_forces_full_validation(world):
    run_step(world)
    (world["repo"] / "conftest.py").write_text("")
    commit(world["repo"])
    ok, msg = decide(world)
    assert not ok and "full-validation file conftest.py" in msg


def test_environment_change_reruns(world):
    run_step(world)
    root = world["tmp"] / "gate2"
    (root / "status").mkdir(parents=True)
    LG.begin(root, world["repo"], world["c0"])
    env = json.loads((root / "validation" / "env.json").read_text())
    env["software"]["distributions_sha256"] = "0" * 64
    (root / "validation" / "env.json").write_text(json.dumps(env))
    ok, msg = LG.reuse(root, world["repo"], world["c0"], world["ledger"], "step-a",
                       [sys.executable, "run.py", str(world["ext"] / "x.npy")])
    assert not ok and "environment changed (software)" in msg


def test_variable_change_reruns(world, monkeypatch):
    run_step(world)
    monkeypatch.setenv("XLA_FLAGS", "--something-else")
    ok, msg = decide(world)
    assert not ok and "variables" in msg


def test_external_data_change_reruns(world):
    run_step(world)
    (world["ext"] / "x.npy").write_bytes(b"\x01" * 100)
    ok, msg = decide(world)
    assert not ok and "changed or is unavailable" in msg


def test_tracked_data_file_change_reruns(world):
    run_step(world)
    edit(world, "data/in.txt", "tracked", "changed")
    ok, msg = decide(world)
    assert not ok and "was read by the step" in msg


def test_different_command_is_a_different_key(world):
    run_step(world)
    ok, msg = decide(world, argv=[sys.executable, "run.py", str(world["ext"] / "x.npy"), "--more"])
    assert not ok and "no earlier executed record" in msg


def test_failed_step_is_never_reused(world):
    run_step(world, argv=[sys.executable, "-c", "import pkg.mod; raise SystemExit(3)"])
    ok, msg = decide(world, argv=[sys.executable, "-c", "import pkg.mod; raise SystemExit(3)"])
    assert not ok


def test_untraced_child_makes_the_trace_incomplete(world):
    code = ("import subprocess, sys; subprocess.run([sys.executable, '-c', 'print(1)'], env={})")
    rec, tr = run_step(world, argv=[sys.executable, "-c", code])
    assert "untraced_subprocess" in tr["flags"]
    ok, msg = decide(world, argv=[sys.executable, "-c", code])
    assert not ok and "trace incomplete" in msg


def test_traced_python_child_is_merged(world):
    code = ("import subprocess, sys; subprocess.run([sys.executable, 'run.py', sys.argv[1]], check=True)")
    rec, tr = run_step(world, argv=[sys.executable, "-c", code, str(world["ext"] / "x.npy")])
    assert rec["status"] == "PASS"
    assert "pkg/mod.py" in tr["loaded"] and not set(tr["flags"]) & LG.INCOMPLETE_FLAGS
    edit(world, "pkg/mod.py", "return x + CONST", "return x + CONST + 0")
    assert not decide(world, argv=[sys.executable, "-c", code, str(world["ext"] / "x.npy")])[0]


def test_gate_root_input_written_by_an_earlier_step(world):
    """x64 reads a state file x32 wrote: reused only if the file is identical now."""
    root1 = world["tmp"] / "gate1"
    (root1 / "probe").mkdir(parents=True)
    (root1 / "probe" / "state.bin").write_bytes(b"A")
    reader = [sys.executable, "-c", "import sys; open(sys.argv[1], 'rb').read()",
              str(root1 / "probe" / "state.bin")]
    rec, tr = run_step(world, name="reader", argv=reader)
    assert tr["reads_root"] == {"probe/state.bin": FP.sha256_file(root1 / "probe" / "state.bin")}
    for content, expect in ((b"A", True), (b"B", False)):
        root2 = world["tmp"] / f"gate-{content.decode()}"
        (root2 / "probe").mkdir(parents=True)
        (root2 / "probe" / "state.bin").write_bytes(content)
        LG.begin(root2, world["repo"], world["c0"])
        argv2 = [a.replace(str(root1), str(root2)) for a in reader]
        ok, msg = LG.reuse(root2, world["repo"], world["c0"], world["ledger"], "reader", argv2)
        assert ok == expect, msg


def test_scope_attribution():
    src = textwrap.dedent('''\
        X = 1
        def outer(a=X):
            def inner(b=2):
                return b
            return inner()
        def one(): return 1
        class C:
            y = 2
            def m(self):
                return self.y
        ''')
    assert IM.scopes(src, {1}) == (True, set())
    assert IM.scopes(src, {2}) == (True, set())            # outer's signature: module level
    assert IM.scopes(src, {3}) == (False, {2})             # inner's header: outer's body
    assert IM.scopes(src, {4}) == (False, {3})             # inner's body
    assert IM.scopes(src, {6}) == (True, {6})              # one-line def: both
    assert IM.scopes(src, {8}) == (True, set())            # class body
    assert IM.scopes(src, {10}) == (False, {9})


def test_kernel_function_granularity_in_the_runner(tmp_path):
    repo = tmp_path / "r"
    (repo / "experiments" / "gp").mkdir(parents=True)
    f = repo / "experiments" / "gp" / "rawat_benchmark.py"
    f.write_text("def train_step(s):\n    return s\n\n\ndef main():\n    return 0\n")
    git(repo, "init", "-q")
    c0 = commit(repo)
    f.write_text("def train_step(s):\n    return s\n\n\ndef main():\n    return 1\n")
    c1 = commit(repo)
    f.write_text("def train_step(s):\n    return s + 0\n\n\ndef main():\n    return 1\n")
    c2 = commit(repo)
    assert IM.kernel_hit(IM.changes(repo, c0, c1), LG.Sources(repo, c0)) == []
    assert IM.kernel_hit(IM.changes(repo, c1, c2), LG.Sources(repo, c1)) == \
        ["kernel function experiments/gp/rawat_benchmark.py:train_step"]


def _stage_world(tmp_path, group="g5-clock", names=("a", "b")):
    runs = tmp_path / "runs"
    sha = "f" * 40
    env = FP.environment()
    g = runs / "gate-20990101-000000-1"
    (g / "validation").mkdir(parents=True)
    (g / "GATE").write_text("PASS\n")
    (g / "run_metadata.txt").write_text(f"commit={sha}\n")
    (g / "validation" / "env.json").write_text(json.dumps(env))
    s = runs / "smoke-20990101-000100-2"
    (s / "status").mkdir(parents=True)
    (s / "SMOKE").write_text("PASS\n")
    (s / "run_metadata.txt").write_text(
        f"commit={sha}\npurpose=training smoke test of {group}, gate {g}, 20 batches per epoch\n")
    rows = ["index, name, memory.total [MiB], driver_version"]
    gpus = [r.split(", ") for r in env["hardware"]["gpus"] if r != "none"]
    rows += [f"{i}, {name}, 1 MiB, {driver}" for i, (name, driver) in enumerate(gpus)]
    (s / "gpu.csv").write_text("\n".join(rows) + "\n")
    for n in names:
        (s / "status" / n).write_text("PASS\n")
    return runs, sha


def test_smoke_reused_only_for_the_identical_commit_group_and_environment(tmp_path):
    runs, sha = _stage_world(tmp_path)
    d, msg = LG.prior_stage("smoke", runs, sha, "g5-clock", ["a", "b"], REPO)
    assert d is not None and d.name.startswith("smoke-"), msg
    assert LG.prior_stage("smoke", runs, sha, "g0-priority", ["a", "b"], REPO)[0] is None
    assert LG.prior_stage("smoke", runs, sha, "g5-clock", ["a", "b", "c"], REPO)[0] is None
    assert LG.prior_stage("smoke", runs, "e" * 40, "g5-clock", ["a", "b"], REPO)[0] is None
    env = json.loads((runs / "gate-20990101-000000-1" / "validation" / "env.json").read_text())
    env["software"]["python"] = "0.0"
    (runs / "gate-20990101-000000-1" / "validation" / "env.json").write_text(json.dumps(env))
    assert LG.prior_stage("smoke", runs, sha, "g5-clock", ["a", "b"], REPO)[0] is None


def test_check_gate_verifies_reuse_markers(tmp_path):
    from experiments.s5_online import report as REP
    src = tmp_path / "gate-src"
    (src / "status").mkdir(parents=True)
    (src / "status" / "s").write_text("PASS\n")
    new = tmp_path / "gate-new"
    (new / "validation" / "reused").mkdir(parents=True)
    (new / "status").mkdir()
    (new / "status" / "s").write_text("PASS\n")
    (new / "GATE").write_text("PASS\n")
    (new / "run_metadata.txt").write_text("commit=abc\n")
    marker = dict(step="s", source_gate=str(src), source_commit="def", record="r", commit="abc")
    (new / "validation" / "reused" / "s.json").write_text(json.dumps(marker))
    assert "1 step(s) reused" in REP.check_gate(new, "abc")
    (src / "status" / "s").write_text("FAIL exit=1\n")
    with pytest.raises(SystemExit, match="not a PASS"):
        REP.check_gate(new, "abc")
    marker["commit"] = "zzz"
    (src / "status" / "s").write_text("PASS\n")
    (new / "validation" / "reused" / "s.json").write_text(json.dumps(marker))
    with pytest.raises(SystemExit, match="another commit"):
        REP.check_gate(new, "abc")


def test_policy_paths_exist():
    from experiments.validation import policy
    for p in policy.KERNEL_FILES:
        assert "*" in p or (REPO / p).is_file(), p
    for f, names in policy.KERNEL_FUNCTIONS.items():
        src = (REPO / f).read_text()
        for n in names:
            assert f"def {n}(" in src, (f, n)

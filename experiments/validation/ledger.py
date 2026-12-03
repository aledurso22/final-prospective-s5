"""The validation ledger: record executed gate steps, decide reuse, plan.

    python -m experiments.validation.ledger begin    --root R --repo REPO --commit C
    python -m experiments.validation.ledger snapshot --root R --out F
    python -m experiments.validation.ledger reuse    --root R --repo REPO --commit C --ledger L --step NAME -- CMD...
    python -m experiments.validation.ledger record   --root R --repo REPO --commit C --ledger L --step NAME \
                                                     --trace DIR --before F -- CMD...
    python -m experiments.validation.ledger summary  --root R
    python -m experiments.validation.ledger plan     --repo REPO --commit NEW --ledger L [--env-json F]
    python -m experiments.validation.ledger prior-stage --kind smoke|profile --runs RUNS --commit C \
                                                     --group G --names "n1 n2 .." --repo REPO

Ledger layout (append-only; shared home on the cluster):
    L/records.jsonl          one JSON line per EXECUTED step (and one per reuse, marked)
    L/traces/<id>.json.gz    the merged execution trace of an executed step

A step is reused only if ALL hold (otherwise it runs; see docs/VALIDATION_PIPELINE.md):
  1. an executed PASS record of the same step name and the identical command
     key (argv with the gate root and repository paths normalised), written by
     this tracer version, with a complete trace;
  2. identical environment fingerprint (software, hardware, variables);
  3. its commit is known here and the range to the new commit touches no
     kernel / full-validation file or kernel function (policy.py);
  4. the range touches nothing the step executed, loaded at module level,
     read, or listed (impact.py); no shell/git dependency is touched;
  5. every data file it read outside the repository is unchanged (size and
     sha256 when <= 8 MiB, else size and mtime), every input it read from the
     gate root (written by an earlier step) has the same sha256 now;
  6. its evidence files still exist in the source gate root.
"""
from __future__ import annotations

import argparse
import fcntl
import gzip
import json
import os
import shutil
import sys
import time
import uuid
from pathlib import Path

from experiments.validation import VERSION, fingerprint as FP, impact as IM

INCOMPLETE_FLAGS = {"untraced_subprocess", "audit_error", "incomplete"}


# -- helpers -----------------------------------------------------------------------

def norm_argv(argv, root, repo):
    root, repo = str(root), str(repo)
    out = []
    for a in argv:
        a = a.replace(root, "<ROOT>")
        a = a.replace(str(Path(repo).resolve()), "<REPO>").replace(repo, "<REPO>")
        out.append(a)
    return out


def command_key(argv, root, repo):
    import hashlib
    return hashlib.sha256(json.dumps(norm_argv(argv, root, repo)).encode()).hexdigest()


def _append(ledger, rec):
    ledger = Path(ledger)
    ledger.mkdir(parents=True, exist_ok=True)
    with open(ledger / ".lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        with open(ledger / "records.jsonl", "a") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
        fcntl.flock(lk, fcntl.LOCK_UN)


def read_records(ledger):
    p = Path(ledger) / "records.jsonl"
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def load_trace(ledger, rid):
    with gzip.open(Path(ledger) / "traces" / f"{rid}.json.gz", "rt") as f:
        return json.load(f)


def _files(root, skip=("validation",)):
    root = Path(root)
    out = {}
    for p in root.rglob("*"):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            if rel.split("/", 1)[0] in skip:
                continue
            st = p.stat()
            out[rel] = [st.st_size, st.st_mtime_ns]
    return out


def _under(path, root):
    path, root = os.path.realpath(path), os.path.realpath(root)
    return path == root or path.startswith(root + os.sep)


def _tracked(repo):
    r = IM.git(repo, "ls-files", "-z")
    return set(r.stdout.split("\0")) - {""}


# -- begin / snapshot ---------------------------------------------------------------

def begin(root, repo, commit):
    v = Path(root) / "validation"
    (v / "reused").mkdir(parents=True, exist_ok=True)
    env = FP.environment()
    (v / "env.json").write_text(json.dumps(env, indent=1, sort_keys=True))
    (v / "meta.json").write_text(json.dumps(dict(commit=commit, repo=str(repo), version=VERSION,
                                                 started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
                                            indent=1))
    return env


# -- record -------------------------------------------------------------------------

def merge_trace(trace_dir, repo, root, before, watch_roots):
    """Merge the per-process traces of one step into a repository-relative record."""
    trace_dir = Path(trace_dir)
    repo_real = os.path.realpath(repo)
    flags = set()
    started = {p.name.split("-", 1)[1] for p in trace_dir.glob("started-*")}
    traces = []
    for p in trace_dir.glob("trace-*.json"):
        try:
            traces.append(json.loads(p.read_text()))
        except ValueError:
            flags.add("incomplete")
    if {str(t["pid"]) for t in traces} != started:
        flags.add("incomplete")          # a process never reached its exit handler
    if list(trace_dir.glob("hookerror-*")):
        flags.add("incomplete")
    if not traces:
        flags.add("incomplete")
    executed, loaded, reads, listings, children = {}, set(), set(), set(), []
    for t in traces:
        flags.update(t.get("flags", ()))
        children += t.get("children", [])
        for f, q, n in t.get("executed", ()):
            if not _under(f, repo_real):
                continue
            rel = os.path.relpath(os.path.realpath(f), repo_real)
            executed.setdefault(rel, set()).add(n)
            if q == "<module>":
                loaded.add(rel)
        reads.update(t.get("reads", ()))
        listings.update(t.get("listings", ()))
    tracked = _tracked(repo)
    after = _files(root)
    produced = {k for k, v in after.items() if before.get(k) != v}
    reads_repo, reads_untracked, reads_root, reads_external = set(), {}, {}, {}
    for r in sorted(reads):
        if _under(r, repo_real):
            rel = os.path.relpath(r, repo_real)
            if rel in tracked:
                reads_repo.add(rel)
            elif os.path.isfile(r):
                reads_untracked[rel] = FP.sha256_file(r)
        elif _under(r, root):
            rel = os.path.relpath(os.path.realpath(r), os.path.realpath(root))
            if rel in produced or not os.path.isfile(r):
                continue                         # its own output (or a temporary)
            reads_root[rel] = FP.sha256_file(r)
        elif os.path.isfile(r):
            reads_external[r] = FP.file_stat(r)
    listings_repo = sorted(os.path.relpath(d, repo_real) if d != repo_real else ""
                           for d in listings if _under(d, repo_real))
    listings_external = {}
    for d in listings:
        if _under(d, repo_real) or _under(d, root) or not os.path.isdir(d):
            continue
        listings_external[d] = sorted(os.listdir(d))
    if len(reads_external) > 5000:
        flags.add("incomplete")                  # too many external inputs to fingerprint
    return dict(executed={k: sorted(v) for k, v in sorted(executed.items())}, loaded=sorted(loaded),
                reads_repo=sorted(reads_repo), reads_untracked=reads_untracked,
                reads_root=reads_root, reads_external=reads_external,
                listings_repo=listings_repo, listings_external=listings_external,
                flags=sorted(flags), children=sorted(set(children)),
                evidence=sorted(produced - {"GATE"} - {k for k in produced if k.startswith("status/")}))


def record(root, repo, commit, ledger, step, argv, trace_dir, before_file, watch_roots=()):
    root = Path(root)
    status = (root / "status" / step).read_text().strip() if (root / "status" / step).exists() else "missing"
    before = json.loads(Path(before_file).read_text())
    tr = merge_trace(trace_dir, repo, root, before, watch_roots)
    env = json.loads((root / "validation" / "env.json").read_text())
    rid = uuid.uuid4().hex
    (Path(ledger) / "traces").mkdir(parents=True, exist_ok=True)
    with gzip.open(Path(ledger) / "traces" / f"{rid}.json.gz", "wt") as f:
        json.dump(tr, f)
    rec = dict(id=rid, kind="ran", version=VERSION, step=step, commit=commit,
               key=command_key(argv, root, repo), argv=norm_argv(argv, root, repo),
               status="PASS" if status == "PASS" else status, gate_root=str(root),
               env=env, flags=tr["flags"], evidence=tr["evidence"],
               utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    _append(ledger, rec)
    return rec, tr


# -- decision -----------------------------------------------------------------------

class Sources:
    """Old-file sources at a commit, cached."""

    def __init__(self, repo, commit):
        self.repo, self.commit, self.cache = repo, commit, {}

    def __call__(self, path):
        if path not in self.cache:
            self.cache[path] = IM.git(self.repo, "show", f"{self.commit}:{path}").stdout
        return self.cache[path]


def why_not(rec, tr, repo, commit, root=None, env=None, check_env=True, check_data=True,
            check_evidence=True):
    """Reasons that forbid reusing `rec` at `commit` (empty list = reusable)."""
    if rec.get("version") != VERSION:
        return [f"recorded by validation version {rec.get('version')}, now {VERSION}"]
    if rec.get("status") != "PASS":
        return [f"status {rec.get('status')}"]
    bad = INCOMPLETE_FLAGS & set(tr.get("flags", ()))
    if bad:
        return [f"trace incomplete ({', '.join(sorted(bad))})"]
    if check_env and env is not None:
        for part in ("software", "hardware", "variables"):
            if rec["env"].get(part) != env.get(part):
                return [f"environment changed ({part})"]
    if not IM.commit_exists(repo, rec["commit"]):
        return [f"commit {rec['commit'][:12]} unknown here"]
    chs = IM.changes(repo, rec["commit"], commit)
    src = Sources(repo, rec["commit"])
    reasons = IM.kernel_hit(chs, src)
    if reasons:
        return ["FULL validation: " + r for r in reasons]
    reasons = IM.affected(tr, chs, src)
    if reasons:
        return reasons
    for rel, sha in tr.get("reads_untracked", {}).items():
        p = Path(repo) / rel
        if not p.is_file() or FP.sha256_file(p) != sha:
            return [f"untracked repository file {rel} changed"]
    if check_data:
        for path, st in tr.get("reads_external", {}).items():
            if not FP.same_file(path, st):
                return [f"input {path} changed or is unavailable"]
        for d, names in tr.get("listings_external", {}).items():
            if not os.path.isdir(d) or sorted(os.listdir(d)) != names:
                return [f"listed directory {d} changed"]
        if root is not None:
            for rel, sha in tr.get("reads_root", {}).items():
                p = Path(root) / rel
                if not p.is_file() or FP.sha256_file(p) != sha:
                    return [f"gate-root input {rel} differs from the one the source step read"]
    if check_evidence:
        src_root = Path(rec["gate_root"])
        for rel in rec.get("evidence", []):
            if not (src_root / rel).is_file():
                return [f"evidence {src_root / rel} is missing"]
    return []


def candidates(ledger, step, key=None):
    recs = [r for r in read_records(ledger)
            if r.get("kind") == "ran" and r.get("step") == step and (key is None or r.get("key") == key)]
    return sorted(recs, key=lambda r: r.get("utc", ""), reverse=True)


def reuse(root, repo, commit, ledger, step, argv, max_candidates=5):
    """Reuse the newest admissible record: copy its evidence, mark the step PASS.
    Returns (reused: bool, message)."""
    root = Path(root)
    env = json.loads((root / "validation" / "env.json").read_text())
    key = command_key(argv, root, repo)
    cands = candidates(ledger, step, key)
    if not cands:
        return False, f"{step}: RUN (no earlier executed record with this exact command)"
    tried = []
    for rec in cands[:max_candidates]:
        try:
            tr = load_trace(ledger, rec["id"])
            reasons = why_not(rec, tr, repo, commit, root=root, env=env)
        except Exception as e:                       # anything unexpected: run
            reasons = [f"decision error {e!r}"]
        if not reasons:
            src_root = Path(rec["gate_root"])
            for rel in rec.get("evidence", []):
                dst = root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_root / rel, dst)
            log_src = src_root / "logs" / f"{step}.log"
            (root / "logs").mkdir(exist_ok=True)
            with open(root / "logs" / f"{step}.log", "w") as f:
                f.write(f"REUSED: step {step} PASSED in {src_root} at commit {rec['commit']} "
                        f"(record {rec['id']}); nothing it depends on changed up to {commit}.\n"
                        f"---- original log ----\n")
                if log_src.is_file():
                    f.write(log_src.read_text(errors="replace"))
            marker = dict(step=step, source_gate=str(src_root), source_commit=rec["commit"],
                          record=rec["id"], commit=commit, key=key,
                          utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            (root / "validation" / "reused").mkdir(parents=True, exist_ok=True)
            (root / "validation" / "reused" / f"{step}.json").write_text(json.dumps(marker, indent=1))
            (root / "status").mkdir(exist_ok=True)
            (root / "status" / step).write_text("PASS\n")
            _append(ledger, dict(marker, kind="reuse", version=VERSION))
            return True, f"{step}: REUSED from {src_root.name} @ {rec['commit'][:12]}"
        tried.append(f"{rec['commit'][:12]}: " + "; ".join(reasons[:3]))
    return False, f"{step}: RUN (" + " | ".join(tried) + ")"


# -- reporting ----------------------------------------------------------------------

def summary(root):
    root = Path(root)
    lines = []
    for s in sorted((root / "status").glob("*")):
        st = s.read_text().strip()
        m = root / "validation" / "reused" / f"{s.name}.json"
        how = "RAN"
        if m.exists():
            d = json.loads(m.read_text())
            how = f"REUSED {Path(d['source_gate']).name} @ {d['source_commit'][:12]}"
        lines.append(f"{s.name:<56} {st:<10} {how}")
    return "\n".join(lines)


def plan(repo, commit, ledger, env=None, check_data=False):
    """For every (step, command) with an executed record: would it be reused at
    `commit`? Data and evidence checks are skipped unless check_data (laptop)."""
    rows, seen = [], set()
    for rec in sorted((r for r in read_records(ledger) if r.get("kind") == "ran"),
                      key=lambda r: r.get("utc", ""), reverse=True):
        k = (rec["step"], rec["key"])
        if k in seen:
            continue
        seen.add(k)
        try:
            tr = load_trace(ledger, rec["id"])
            reasons = why_not(rec, tr, repo, commit, env=env, check_env=env is not None,
                              check_data=check_data, check_evidence=check_data)
        except Exception as e:
            reasons = [f"decision error {e!r}"]
        rows.append(dict(step=rec["step"], source_commit=rec["commit"],
                         decision="REUSE" if not reasons else "RUN", reasons=reasons))
    return sorted(rows, key=lambda r: r["step"])


# -- smoke / profile stages ---------------------------------------------------------

def _meta(path):
    out = {}
    try:
        for line in Path(path).read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                out.setdefault(k, v)
    except OSError:
        pass
    return out


def _gpu_rows(path):
    rows = set()
    try:
        lines = Path(path).read_text().splitlines()[1:]
    except OSError:
        return None
    for l in lines:
        parts = [p.strip() for p in l.split(",")]
        if len(parts) >= 4:
            rows.add((parts[1], parts[3]))
    return sorted(rows)


def prior_stage(kind, runs, commit, group, names, repo):
    """A PASS smoke/profile root at the IDENTICAL commit for the IDENTICAL group
    (same arm names) whose environment equals the current one, else None.
    The environment must match both the stage root's own record (versions.txt,
    gpu.csv) and the full fingerprint of the newest PASS gate at this commit."""
    runs = Path(runs)
    env_now = FP.environment()
    gates = []
    for g in sorted(runs.glob("gate-*"), reverse=True):
        if (g / "GATE").is_file() and (g / "GATE").read_text().strip() == "PASS" \
                and _meta(g / "run_metadata.txt").get("commit") == commit \
                and (g / "validation" / "env.json").is_file():
            gates.append(g)
    if not gates:
        return None, "no PASS gate with an environment fingerprint at this commit"
    genv = json.loads((gates[0] / "validation" / "env.json").read_text())
    for part in ("software", "hardware"):
        if genv.get(part) != env_now.get(part):
            return None, f"environment ({part}) differs from the gate's"
    want = set(names)
    for d in sorted(runs.glob(f"{kind}-*"), reverse=True):
        meta = _meta(d / "run_metadata.txt")
        if meta.get("commit") != commit:
            continue
        status = {s.name: s.read_text().strip() for s in (d / "status").glob("*")} \
            if (d / "status").is_dir() else {}
        if kind == "smoke":
            if not meta.get("purpose", "").startswith(f"training smoke test of {group},"):
                continue
            if (d / "SMOKE").is_file() and (d / "SMOKE").read_text().strip() == "PASS" \
                    and set(status) == want and all(v == "PASS" for v in status.values()):
                pass
            else:
                continue
        else:
            ex = {k[len("executed-"):] for k in status if k.startswith("executed-")}
            if ex != want or not all(v == "PASS" for v in status.values()) \
                    or "resources" not in status or "inputs" not in status:
                continue
        gpu_then = _gpu_rows(d / "gpu.csv")
        gpu_now = sorted(tuple(x.split(", ")[:2]) for x in env_now["hardware"]["gpus"]
                         if x != "none")
        if gpu_then is None or sorted(gpu_then) != sorted(gpu_now):
            continue
        return d, f"{kind} {d.name} PASSED at this commit for {group} in this environment"
    return None, f"no PASS {kind} for {group} at this commit"


# -- CLI ----------------------------------------------------------------------------

def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    cmd_argv = []
    if "--" in argv:
        i = argv.index("--")
        argv, cmd_argv = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["begin", "snapshot", "reuse", "record", "summary", "plan",
                                    "prior-stage", "policy"])
    ap.add_argument("--root")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--commit")
    ap.add_argument("--ledger")
    ap.add_argument("--step")
    ap.add_argument("--trace")
    ap.add_argument("--before")
    ap.add_argument("--out")
    ap.add_argument("--env-json")
    ap.add_argument("--check-data", action="store_true")
    ap.add_argument("--kind", choices=["smoke", "profile"])
    ap.add_argument("--runs")
    ap.add_argument("--group")
    ap.add_argument("--names", default="")
    a = ap.parse_args(argv)
    if a.cmd == "begin":
        begin(a.root, a.repo, a.commit)
    elif a.cmd == "snapshot":
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(_files(a.root)))
    elif a.cmd == "reuse":
        ok, msg = reuse(a.root, a.repo, a.commit, a.ledger, a.step, cmd_argv)
        print(msg)
        return 0 if ok else 1
    elif a.cmd == "record":
        rec, tr = record(a.root, a.repo, a.commit, a.ledger, a.step, cmd_argv, a.trace, a.before)
        n = sum(len(v) for v in tr["executed"].values())
        print(f"{a.step}: recorded {rec['id']} status {rec['status']}: {n} code objects in "
              f"{len(tr['executed'])} files, {len(tr['reads_repo'])} repo reads, "
              f"{len(tr['reads_external'])} external inputs, flags {tr['flags']}")
    elif a.cmd == "summary":
        print(summary(a.root))
    elif a.cmd == "plan":
        env = json.loads(Path(a.env_json).read_text()) if a.env_json else None
        rows = plan(a.repo, a.commit, a.ledger, env=env, check_data=a.check_data)
        for r in rows:
            print(f"{r['step']:<44} {r['decision']:<6} from {r['source_commit'][:12]}"
                  + ("" if not r["reasons"] else "  <- " + "; ".join(r["reasons"][:3])
                     + (f" (+{len(r['reasons']) - 3} more)" if len(r["reasons"]) > 3 else "")))
        n = sum(r["decision"] == "REUSE" for r in rows)
        print(f"plan: {n} of {len(rows)} recorded steps reusable at {a.commit[:12]}"
              + ("" if env else " (environment assumed identical)")
              + ("" if a.check_data else " (data and evidence not checked)"))
    elif a.cmd == "prior-stage":
        d, msg = prior_stage(a.kind, a.runs, a.commit, a.group, a.names.split(), a.repo)
        print(msg, file=sys.stderr)
        if d is None:
            return 1
        print(d)
    elif a.cmd == "policy":
        from experiments.validation import policy
        print(json.dumps(policy.describe(), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

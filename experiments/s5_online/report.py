"""Human-readable summaries of gate and training jobs (robust to missing files).

    python -m experiments.s5_online.report gate  RUN_ROOT
    python -m experiments.s5_online.report train RUN_ROOT
    python -m experiments.s5_online.report check-gate GATE_ROOT EXPECTED_COMMIT
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def _load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def _num(x, fmt):
    return "n/a" if x is None else format(x, fmt)


def gate(root: Path) -> str:
    lines = [f"gate: {(root / 'GATE').read_text().strip() if (root / 'GATE').exists() else 'missing'}"]
    for tag in ("x64", "x32"):
        g = _load(root / "probe" / f"gradcheck_{tag}.json")
        if g:
            w = g["worst_rel_err"]
            lines.append(f"gradcheck {tag}: passed={g['passed']}  worst rel err "
                         + "  ".join(f"{k} {v:.2e}" for k, v in w.items())
                         + f"  (tol {g['tolerance']:.0e}, {len(g['rows'])} cases)")
    for p in sorted((root / "probe").glob("scaling_*.json")):
        d = _load(p) or {}
        for r in d.get("rows", []):
            lines.append(f"{p.stem:24s} T={r['T']:>5} {r['arm']:11s} {r['learning']:8s} "
                         + (f"step {r['step_s_median'] * 1e3:8.2f} ms  {r['seq_per_s']:8.1f} seq/s  "
                            f"peak {_num(None if r.get('peak_bytes') is None else r['peak_bytes'] / 2**30, '.2f')} GiB"
                            if "error" not in r else f"ERROR {r['error'][:80]}"))
    for p in sorted((root / "probe").glob("gradients_*.json")):
        d = _load(p) or {}
        by_arm: dict = {}
        for r in d.get("rows", []):
            for g, s in r["spatial_vs_full"].items():
                by_arm.setdefault(r["arm"], {}).setdefault(g, []).append(s["cosine"])
        for arm, groups in by_arm.items():
            lines.append(f"{p.stem:44s} {arm:11s} spatial-vs-full cosine: "
                         + "  ".join(f"{g} {sum(v) / len(v):.3f}" for g, v in sorted(groups.items())))
    return "\n".join(lines)


def train(root: Path) -> str:
    lines = []
    for summ in sorted(root.glob("*/seed*/summary.json")):
        s = _load(summ) or {}
        best = s.get("best") or {}
        recs = [json.loads(l) for l in (summ.parent / "metrics.jsonl").read_text().splitlines()
                if l.strip()] if (summ.parent / "metrics.jsonl").exists() else []
        ep = [r for r in recs if r.get("mode") == "train"]
        sec = sorted(r["epoch_s"] for r in ep)
        peak = max((r.get("peak_memory_bytes") or 0 for r in ep), default=0)
        lines.append(f"{summ.parent.parent.name:28s} {summ.parent.name:7s} best val "
                     f"{_num(best.get('accuracy'), '.4f')} @ epoch {best.get('epoch')}  "
                     f"epochs {len(ep)}  median epoch {_num(sec[len(sec) // 2] if sec else None, '.1f')} s  "
                     f"peak {peak / 2**30:.2f} GiB  completed={s.get('completed')}")
    lines.append("Validation accuracy only. No test number is produced by training.")
    return "\n".join(lines)


def check_gate(root: Path, commit: str) -> str:
    status = (root / "GATE").read_text().strip() if (root / "GATE").exists() else "missing"
    meta = (root / "run_metadata.txt").read_text() if (root / "run_metadata.txt").exists() else ""
    if status != "PASS":
        raise SystemExit(f"REFUSING: gate {root} status is {status!r}")
    if f"commit={commit}\n" not in meta:
        raise SystemExit(f"REFUSING: gate {root} was run at another commit")
    # incremental gates (experiments/validation): a REUSED step must point at a
    # step that PASSED when it actually ran, and must have been reused FOR this commit
    reused = sorted((root / "validation" / "reused").glob("*.json")) \
        if (root / "validation" / "reused").is_dir() else []
    for m in reused:
        try:
            d = json.loads(m.read_text())
            src_status = (Path(d["source_gate"]) / "status" / d["step"]).read_text().strip()
            own_status = (root / "status" / d["step"]).read_text().strip()
        except (OSError, ValueError, KeyError) as e:
            raise SystemExit(f"REFUSING: gate {root}: unreadable reuse record {m.name} ({e})")
        if d.get("commit") != commit:
            raise SystemExit(f"REFUSING: gate {root}: step {d['step']} was reused for another commit")
        if src_status != "PASS":
            raise SystemExit(f"REFUSING: gate {root}: reused step {d['step']} is not a PASS "
                             f"in its source gate {d['source_gate']} ({src_status!r})")
        if own_status != "PASS":
            raise SystemExit(f"REFUSING: gate {root}: step {d['step']} status is not PASS")
    note = f" ({len(reused)} step(s) reused from earlier PASS gates)" if reused else ""
    return f"gate {root}: PASS at {commit}{note}"


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    cmd, root = argv[0], Path(argv[1])
    if cmd == "gate":
        print(gate(root))
    elif cmd == "train":
        print(train(root))
    elif cmd == "check-gate":
        print(check_gate(root, argv[2]))
    else:
        raise SystemExit(f"unknown command {cmd!r}")
    return 0


if __name__ == "__main__":
    main()

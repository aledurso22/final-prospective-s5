"""Verdict of the training smoke test of one arm (bin/run_experiments/study_smoke.sh).

Two run directories of the SAME configuration (runner --smoke_batches N):
  split/       two epochs in one process, then RESUMED in a second process for
               a third epoch (checkpoint "last")
  continuous/  three epochs in one process
Checks (each recorded in the verdict JSON):
  - both processes compiled and trained the expected gradient implementation
    (startup records; the second process started at epoch 2 and logged the resume);
  - three epoch records 0, 1, 2 with N, 2N, 3N optimizer updates;
  - finite training loss, gradient norm, validation accuracy and cross entropy;
  - the parameters change in every epoch (global norm);
  - checkpoints "last" and "best" exist;
  - resume reproduces the uninterrupted run: epoch-2 training loss, validation
    cross entropy and parameter norm equal to the continuous run's, relative
    difference <= 1e-6 (deterministic XLA ops; a restored epoch restarts at its
    first batch with the saved rng).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys


def _records(d):
    with open(os.path.join(d, "metrics.jsonl")) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def check(split, continuous, n, grad_impl):
    out, fails = dict(split=split, continuous=continuous, batches=n, grad_impl=grad_impl), []

    def need(ok, what):
        (out.setdefault("checks", {}))[what] = bool(ok)
        if not ok:
            fails.append(what)

    rs, rc = _records(split), _records(continuous)
    starts = [r for r in rs if r.get("mode") == "startup"]
    need(len(starts) == 2, "split run has two processes (startup records)")
    need([r.get("start_epoch") for r in starts] == [0, 2], "second process resumed at epoch 2")
    need(all(r.get("grad_impl") == grad_impl for r in starts), f"grad_impl == {grad_impl}")
    need(all(r.get("compiled_step", {}).get("temp_bytes") is not None for r in starts),
         "compiled step memory plan recorded")
    eps = [r for r in rs if r.get("mode") == "train"]
    epc = [r for r in rc if r.get("mode") == "train"]
    need([r["epoch"] for r in eps] == [0, 1, 2], "split run epochs 0, 1, 2")
    need([r["epoch"] for r in epc] == [0, 1, 2], "continuous run epochs 0, 1, 2")
    need([r.get("updates") for r in eps] == [n, 2 * n, 3 * n], "updates N, 2N, 3N")
    keys = ("train_loss", "grad_norm", "val_accuracy", "val_cross_entropy", "param_norm")
    need(all(math.isfinite(float(r[k])) for r in eps + epc for k in keys), "finite metrics")
    pn = [r["param_norm"] for r in eps]
    out["param_norm"] = pn
    need(len(pn) == 3 and pn[0] != pn[1] != pn[2], "parameters change every epoch")
    for name in ("last", "best"):
        need(os.path.exists(os.path.join(split, f"{name}.msgpack")), f"checkpoint {name}")
    if len(eps) == 3 and len(epc) == 3:
        diffs = {k: abs(eps[2][k] - epc[2][k]) / max(abs(epc[2][k]), 1e-30)
                 for k in ("train_loss", "val_cross_entropy", "param_norm")}
        out["resume_vs_continuous_rel"] = diffs
        need(max(diffs.values()) <= 1e-6, "resume reproduces the uninterrupted run")
    out["epochs"] = [{k: r.get(k) for k in ("epoch", "updates", "train_loss", "grad_norm",
                                            "val_accuracy", "val_cross_entropy", "param_norm",
                                            "train_s", "peak_memory_bytes")} for r in eps]
    out["failures"] = fails
    out["pass"] = not fails
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("split")
    ap.add_argument("continuous")
    ap.add_argument("--batches", type=int, required=True)
    ap.add_argument("--grad_impl", required=True, choices=["reverse", "streaming"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    v = check(a.split, a.continuous, a.batches, a.grad_impl)
    with open(a.out, "w") as fh:
        json.dump(v, fh, indent=1)
    print(json.dumps({k: v[k] for k in ("pass", "failures", "param_norm")}))
    for e in v["epochs"]:
        print(json.dumps(e))
    return 0 if v["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())

"""Summarise one or more training-group roots (validation data only).

    python -m experiments.transport.summarize ROOT [ROOT ...] [--out DIR]

Per arm (from metrics.jsonl / config.json / summary.json; the test split is never
read): best validation accuracy and epoch, epochs run, parameters, logical
persistent recurrent storage, peak device memory, training throughput, and
  learning curves        curves.csv: epoch, updates, cumulative TRAINING seconds,
                         train loss/acc, validation accuracy
  equal updates          validation accuracy at common update counts (every arm
                         sees the same batches per epoch, so updates = epochs x steps)
  equal compute          best validation accuracy reached within common budgets of
                         cumulative training seconds (validation excluded), incl.
                         the shortest total among the arms
  equal wall clock       the same on END-TO-END wall-clock seconds: process start
                         (data, model, ahead-of-time compile) to the end of each
                         epoch's validation, summed over resumed segments
  executed algorithm     grad_impl (streaming | reverse), the compiled training
                         step's XLA temp memory, the per-sequence persistent
                         recurrent / credit / time-indexed storage of the
                         executed implementation, and the process peak device
                         memory before the first validation (training only)
  time to quality        first epoch / updates / training seconds at which validation
                         accuracy reaches each threshold (blank = never: censored)
Writes summary.json and summary.md into --out (default: the first ROOT).
"""
import argparse
import csv
import glob
import json
import os

THRESHOLDS = (0.70, 0.80, 0.85, 0.90, 0.93)
EPOCH_MARKS = (1, 5, 10, 20, 50, 100)


def _arms(roots):
    for root in roots:
        for cfg in sorted(glob.glob(os.path.join(root, "*", "config.json"))):
            yield root, os.path.dirname(cfg)


def load(run):
    cfg = json.load(open(os.path.join(run, "config.json")))
    recs = []
    path = os.path.join(run, "metrics.jsonl")
    if os.path.exists(path):
        recs = [json.loads(l) for l in open(path) if l.strip()]
    tr = [r for r in recs if r.get("mode") == "train"]
    st = [r for r in recs if r.get("mode") == "startup"]
    summ = os.path.join(run, "summary.json")
    return cfg, tr, (json.load(open(summ)) if os.path.exists(summ) else None), st


def _wall_curve(tr):
    """Cumulative end-to-end seconds per epoch record, over resumed processes."""
    out, done, seg, last = [], 0.0, None, 0.0
    for r in tr:
        if "wall_since_start_s" not in r:
            done += r.get("epoch_s", 0.0)
            out.append(done)
            continue
        if r.get("process_start_unix") != seg:
            done += last
            seg, last = r.get("process_start_unix"), 0.0
        last = r["wall_since_start_s"]
        out.append(done + last)
    return out


def arm_row(run):
    cfg, tr, summ, st = load(run)
    ex, c = cfg.get("extra", {}), cfg.get("config", {})
    spe = ex.get("steps_per_epoch")
    cum, curve, best = 0.0, [], -1.0
    for r, wall in zip(tr, _wall_curve(tr)):
        cum += r.get("train_s", r.get("epoch_s", 0.0))
        best = max(best, r["val_accuracy"])
        curve.append(dict(epoch=r["epoch"], updates=r.get("updates", (r["epoch"] + 1) * (spe or 0)),
                          train_seconds=cum, wall_seconds=wall, train_loss=r["train_loss"],
                          train_acc=r["train_acc"], val_accuracy=r["val_accuracy"],
                          best_so_far=best))
    peak = [r.get("peak_memory_bytes") for r in tr if r.get("peak_memory_bytes")]
    secs = [r.get("train_s") for r in tr if r.get("train_s")]
    row = dict(run=run, arm=c.get("arm"), learning=c.get("learning"),
               lines=c.get("lines"), cells=c.get("cells"), n_layers=c.get("n_layers"),
               input_map=c.get("input_map") if c.get("arm") == "transport" else None,
               params=ex.get("params"), storage=ex.get("state_counts"),
               epochs_run=len(tr), completed=(summ or {}).get("completed"),
               best_val_accuracy=max((r["val_accuracy"] for r in tr), default=None),
               best_epoch=(max(tr, key=lambda r: r["val_accuracy"])["epoch"] if tr else None),
               train_seconds_total=cum, peak_memory_bytes=max(peak) if peak else None,
               wall_seconds_total=curve[-1]["wall_seconds"] if curve else None,
               grad_impl=ex.get("grad_impl", "reverse"),
               executed_storage=ex.get("executed_storage"),
               compiled_step_temp_bytes=((st[0].get("compiled_step") or {}).get("temp_bytes")
                                         if st else None),
               peak_memory_train_bytes=(tr[0].get("peak_memory_before_val_bytes") if tr else None),
               seq_per_s=(spe * c.get("batch", 32) / (sum(secs[1:]) / len(secs[1:]))
                          if spe and len(secs) > 1 else None),
               equal_updates={str(e): (curve[e - 1]["val_accuracy"] if len(curve) >= e else None)
                              for e in EPOCH_MARKS},
               time_to_quality={})
    for th in THRESHOLDS:
        hit = next((p for p in curve if p["val_accuracy"] >= th), None)
        row["time_to_quality"][str(th)] = (None if hit is None else
                                           dict(epoch=hit["epoch"], updates=hit["updates"],
                                                train_seconds=hit["train_seconds"]))
    return row, curve


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = a.out or a.roots[0]
    rows, curves = [], []
    for root, run in _arms(a.roots):
        row, curve = arm_row(run)
        row["group"] = os.path.basename(root)
        rows.append(row)
        curves += [dict(group=row["group"], arm=os.path.basename(run), **p) for p in curve]
    finished = [r["train_seconds_total"] for r in rows if r["train_seconds_total"]]
    budgets = sorted(set([60.0, 300.0, 900.0, 1800.0, 3600.0] + ([min(finished)] if finished else [])))
    walls = [r["wall_seconds_total"] for r in rows if r["wall_seconds_total"]]
    wall_budgets = sorted(set([300.0, 900.0, 1800.0, 3600.0, 7200.0]
                              + ([min(walls)] if walls else [])))
    by_run = {}
    for p in curves:
        by_run.setdefault((p["group"], p["arm"]), []).append(p)
    for r in rows:
        pts = by_run.get((r["group"], os.path.basename(r["run"])), [])
        r["equal_compute"] = {f"{b:.0f}s": max((p["val_accuracy"] for p in pts
                                                if p["train_seconds"] <= b), default=None)
                              for b in budgets}
        r["equal_wall_clock"] = {f"{b:.0f}s": max((p["val_accuracy"] for p in pts
                                                   if p["wall_seconds"] <= b), default=None)
                                 for b in wall_budgets}
    os.makedirs(out, exist_ok=True)
    json.dump(dict(rows=rows, budgets_s=budgets, wall_budgets_s=wall_budgets,
                   thresholds=THRESHOLDS,
                   note="validation split only; one seed is a feasibility result"),
              open(os.path.join(out, "summary.json"), "w"), indent=1, default=str)
    if curves:
        with open(os.path.join(out, "curves.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(curves[0]))
            w.writeheader(); w.writerows(curves)
    f = lambda v, k="{:.4f}": "-" if v is None else k.format(v)
    lines = ["| group | arm | gradient | params | recurrent / credit / time-indexed reals per seq | "
             "best val | epoch | epochs | train s | wall s | seq/s | step temp MiB | "
             "peak GiB (train) |", "|" + "---|" * 13]
    mib = lambda v: v and v / 2**20
    gib = lambda v: v and v / 2**30
    for r in rows:
        es = r["executed_storage"] or {}
        stor = (f"{es.get('recurrent', '-')} / {es.get('credit', '-')} / {es.get('time_indexed', '-')}"
                if es else "-")
        p = r["params"] or {}
        lines.append(f"| {r['group']} | {os.path.basename(r['run'])} | {r['grad_impl']} | "
                     f"{p.get('trainable', p.get('total', '-'))} | {stor} | "
                     f"{f(r['best_val_accuracy'])} | {r['best_epoch']} | {r['epochs_run']} | "
                     f"{f(r['train_seconds_total'], '{:.0f}')} | {f(r['wall_seconds_total'], '{:.0f}')} | "
                     f"{f(r['seq_per_s'], '{:.0f}')} | {f(mib(r['compiled_step_temp_bytes']), '{:.1f}')} | "
                     f"{f(gib(r['peak_memory_train_bytes']), '{:.2f}')} |")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return rows


if __name__ == "__main__":
    main()

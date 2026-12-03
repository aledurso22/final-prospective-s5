"""Paired comparison of the raw-waveform alpha-P-S5 pilot across seeds (read-only).

    python -m experiments.raw_audio.paired --out paired.json \
        RUNS/train-raw-pilot-seed0 RUNS/train-raw-pilot-seed1 RUNS/train-raw-pilot-seed2

Reads each arm's summary.json / metrics.jsonl (best VALIDATION accuracy; the
test split is never read). Seeds pair the arms: within one seed every arm has
the same initial parameters (same init key and architecture), the same batch
order (`epoch_batches(n, 32, seed, epoch)`) and the same data, so the
differences below are paired by seed:

    temporal credit   spatial - full, under each objective
    objective         pooled - per_step, under each rule
    interaction       (spatial - full | pooled) - (spatial - full | per_step)
    Rawat's pairing   spatial/per_step - full/pooled (the published contrast)

For each: per-seed differences (percentage points), mean, sample sd, and the
mean relative to the declared effect size of 5 pp (a magnitude reference, not
a pass/fail threshold). No significance test is claimed from three seeds.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st

ARMS = {("full", "per_step"): "raw-alpha_p_s5-full-L2-per_step",
        ("spatial", "per_step"): "raw-alpha_p_s5-spatial-L2-per_step",
        ("full", "pooled"): "raw-alpha_p_s5-full-L2-pooled",
        ("spatial", "pooled"): "raw-alpha_p_s5-spatial-L2-pooled"}
EFFECT_PP = 5.0


def best(run):
    with open(os.path.join(run, "summary.json")) as fh:
        s = json.load(fh)
    return dict(val=100 * s["best"]["accuracy"], epoch=s["best"]["epoch"],
                completed=bool(s.get("completed")), epochs_run=s.get("epochs_run"))


def describe(diffs):
    m = st.mean(diffs)
    return dict(per_seed_pp=diffs, mean_pp=m,
                sd_pp=st.stdev(diffs) if len(diffs) > 1 else None,
                mean_over_effect_size=m / EFFECT_PP,
                same_sign_all_seeds=all(d > 0 for d in diffs) or all(d < 0 for d in diffs))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="+", help="train-raw-pilot-seed<k> directories")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    seeds = []
    for g in a.groups:
        seeds.append({k: best(os.path.join(g, name)) for k, name in ARMS.items()})
    acc = lambda s, r, o: s[(r, o)]["val"]
    out = dict(groups=a.groups, effect_size_pp=EFFECT_PP,
               per_seed={os.path.basename(g.rstrip("/")): {f"{r}/{o}": v for (r, o), v in s.items()}
                         for g, s in zip(a.groups, seeds)},
               all_completed=all(v["completed"] for s in seeds for v in s.values()))
    out["arm_mean_pp"] = {f"{r}/{o}": st.mean(acc(s, r, o) for s in seeds) for r, o in ARMS}
    c = {}
    for o in ("per_step", "pooled"):
        c[f"spatial-full | {o}"] = describe([acc(s, "spatial", o) - acc(s, "full", o) for s in seeds])
    for r in ("full", "spatial"):
        c[f"pooled-per_step | {r}"] = describe([acc(s, r, "pooled") - acc(s, r, "per_step") for s in seeds])
    c["interaction"] = describe([(acc(s, "spatial", "pooled") - acc(s, "full", "pooled"))
                                 - (acc(s, "spatial", "per_step") - acc(s, "full", "per_step"))
                                 for s in seeds])
    c["Rawat pairing: spatial/per_step - full/pooled"] = describe(
        [acc(s, "spatial", "per_step") - acc(s, "full", "pooled") for s in seeds])
    out["contrasts"] = c
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2)
    for k, v in c.items():
        sd = "n/a" if v["sd_pp"] is None else f"{v['sd_pp']:.2f}"
        print(f"{k:48s} mean {v['mean_pp']:+6.2f} pp  sd {sd}  per seed "
              + " ".join(f"{d:+.2f}" for d in v["per_seed_pp"]))
    return out


if __name__ == "__main__":
    main()

# Analysis of the completed g5-clock campaign (seed 0, commit 2b3dc29)

Training: pgi15-gpu13, slurm job 80059, gate `gate-20261202-154650-80056` (PASS),
smoke and profile PASS, all four arms `completed`. The copied results
(`~/transport-study-results/train-g5-clock-seed0`) were analysed on the laptop CPU,
read-only, with the train and validation splits only (the test split is never opened):

    JAX_PLATFORMS=cpu python -m experiments.transport.analyze_runs \
        --cache <speaker-disjoint MFCC cache> --out analyze_runs_g5.json \
        ~/transport-study-results/train-g5-clock-seed0

| file | content |
|---|---|
| analyze_runs_g5.json | full analysis (curves, re-evaluation, eval-mode train accuracy, per-frame accuracy, steering, horizons, ablations) |
| analyze_runs_g5.log | its printed summary |
| summary.md, summary.json, curves.csv, run_metadata.txt | the campaign's own records, copied unchanged |

The control is the g0 transport arm (`../g0-priority-analysis/analyze_runs_g0.json`).
The local re-evaluation reproduces every recorded best validation accuracy exactly.
Interpretation: `docs/TRANSPORT_SPEECH.md` §9 "Results". Single seed.

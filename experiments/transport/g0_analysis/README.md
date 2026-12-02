# Analysis of the completed g0-priority campaign (seed 0, commit a122f38)

Preserved exactly as executed on 2026-12-02 (laptop CPU, read-only). They read the
copied campaign results (`~/transport-study-results/train-g0-priority-seed0`) and the
local speaker-disjoint MFCC cache (train + validation splits only; the test split is
never opened: `SC.load_splits(..., ("train", "val"))`). The local cache reproduces
the cluster's best validation accuracies exactly for all four arms (step 1).

    cd experiments/transport/g0_analysis
    REPO=<checkout> JAX_PLATFORMS=cpu python step1.py      # likewise step2 ... step7

| script | measures | output (docs/evidence/transport/g0-priority-analysis/) |
|---|---|---|
| step1 | local re-evaluation of every best checkpoint, eval-mode train accuracy (4096 seqs) | step1.json |
| step2 | transport steering angles init / best / last, projected radius, Courant statistics | step2.json |
| step3 | transport clock-vs-orientation ablations, validation-loss gradients, impulse-response horizons | step3.json |
| step4 | learned timescales of TSS and alpha-P S5, launch-angle spread | step4.json |
| step4b | readout invariance to the launch angle chi (printed only) | - |
| step5 | curves, matched updates, matched training seconds | step5.json |
| step6 | XLA cost analysis of each training step. NOTE: counts a scan body once, so the streaming arms' FLOPs are NOT comparable; kept as run | step6.json |
| step7 | per-frame and running-mean validation accuracy over time | step7.json |
| bitwise | dumps control-arm outputs; used to show the clock-multiplier commit reproduces a122f38 bit for bit | - |

Preserved as run, except that `common.py` now reads the two paths from `G0_RESULTS`
and `SC_CACHE` (defaults: the laptop locations used, relative to `~`). The
maintained, path-independent successor for new runs is
`python -m experiments.transport.analyze_runs`.

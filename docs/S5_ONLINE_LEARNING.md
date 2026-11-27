# Four-arm S5 online-learning baselines and gradient validation

Branch `s5-online-learning`, based on `s5-proximal-inertia-lead0` (`da1bcc8`), the
tip of the S5 line. That tip contains `s5-nesterov-timescale-research`, the
gradient-history runner, the Rawat S5 substrate (`s5/rawat_s5.py`,
`s5/rawat_model.py`) and the SC10 MFCC loader (`dataloaders/speech_commands10.py`).
Earlier experiments and their defaults are unchanged: every new option is off by default.

Priority (user, 2026-11-27): S5 first, RQF second. The RQF audit is preserved on
branch `rqf-online-learning` (`docs/RQF_AUDIT.md`). **No learning algorithm of
our own is implemented here.** It waits for the research agent's mathematical
specification. This branch establishes the baselines and the gradient-validation
infrastructure it will plug into.

## 1. Reference

- Paper: Rawat et al., arXiv:2609.04134v2, App. E.3 and E.4, and Tables 2 and 7.
- Official code: `Sequel-Institute/prospective-rqf` at
  `d4bc09aa1c35a37a1e58deac71a85e39f20731e1`. It is **CC BY-NC-SA 4.0 and patent pending**.
  It is kept outside this MIT repository, in `~/Documents/rqf-official/` (see `PIN.md`
  there), and is only executed as an oracle. None of its code is copied here.
- The earlier `docs/RAWAT_BASELINE_MAP.md` was written while the repository returned
  404, so it was paper-based only. The comparisons below are against the now-available code.

## 2. The four arms

| arm | recurrence | input map | poles |
|---|---|---|---|
| native S5 | `h_k = A h_{k-1} + B_bar x_k` | `B~` | unclipped |
| Rawat αP-S5 | `h_k = A h_{k-1} + B+ x_k + B- x_{k-1}` | `diag(-Re λ) B~` | `Re λ <= -1e-4` |

Each arm is trained two ways:
- **full BPTT**;
- **spatial-only**: the official TBPTT(1) surrogate. Forward values are unchanged.
  Gradients treat the previous state and the delayed input tap as constants and keep
  the within-step chain through depth.

There are no added parameters. The counts equal the official code and the paper
exactly: 50,122 / 75,402 / 100,682 at width 64, state 64 and depths 2 / 4 / 6
(paper Table 2: 50.1k / 75.4k / 100.7k), and 28,554 / 41,546 at width 32
(paper Table 7: 28.6k / 41.5k).

## 3. Protocols

| | `PROTOCOL=published` (reproduction) | `PROTOCOL=controlled` (our evaluation) |
|---|---|---|
| split | `published`: the official code's split, verified file-for-file | `speaker_disjoint`: official validation/testing lists |
| counts | 26,977 / 5,777 / 5,792 | 30,769 / 3,703 / 4,074 |
| speaker overlap train∩test | 1,870 of 1,893 test speakers | 0 |
| block norm | training-mode BatchNorm (published) | LayerNorm (causal) |
| final norm | LayerNorm (official `S5Encoder.final_norm`) | LayerNorm |
| objective | full: `pooled_features`; spatial: `per_step` (published pairing) | ONE matched objective for all four arms (`per_step` default; `pooled_features` and `pooled_logits` available) |
| evaluation | full: head(mean f); per-step: mean of per-step logits | same rule as the objective |

Shared recipe for both protocols:
- AdamW, lr 1e-3, weight decay 1e-4 on all parameters, batch 32, gradient clip 1.0,
  label smoothing 0.1;
- cosine schedule to 1e-6 over 300 epochs;
- early stopping after 20 epochs without improved validation accuracy, with the
  best-validation checkpoint selected;
- MFCC: 20 coefficients, n_fft 200, 64 mel bands, hop 100, 161 frames;
  standardised with training statistics.

Training, integration and validation **never open the test arrays**
(`load_splits(("train","val"))`). A test score requires `--mode evaluate --split
test --confirm_test`.

Why the controlled protocol differs:
- The published split puts the same speakers in train and test.
- Training-mode BatchNorm over (batch, time) is not causal. Its statistics use future
  frames, and its backward pass carries gradient across time steps, so
  "spatial-only" with BatchNorm is not strictly spatial. The official TBPTT(1) code
  has the same property. The published protocol reproduces it; the controlled protocol
  removes it.

## 4. Discrepancies with the official code, recorded and not silently reconciled

1. **Split.** Our earlier SC10 cache (`legacy`: `numpy.RandomState`, `round`) is
   **not** the published split. Only 843 of the published 5,792 test files are in
   its test set. The new `published` scheme reproduces the official split exactly.
2. **Official S5 config defaults ≠ paper.** `configs/model/{s5,alpha_p_s5}.yaml`
   default to width 48, state 48, depth 6 and `skip_connection: false`. The paper's
   residual tables need `model.skip_connection=true`, width = state ∈ {32, 64}
   and the matching depth. `model=s5` defaults to the unpublished **P-S5
   ("direct")** prospective mode, so native S5 needs `model.prospective_input=false`.
3. **Final norm.** The official code uses LayerNorm before the 64-wide projection,
   whereas our earlier port used BatchNorm. Both protocols now use `--final_norm layer`;
   the old default is kept for earlier runs.
4. **GELU.** Flax `nn.gelu` (tanh approximation) is used in the encoder and head;
   the official PyTorch code uses exact GELU. This is identical on all four arms,
   declared, and not changed.
5. **Schedule granularity.** Our cosine schedule is per step over epochs × steps;
   the official one is per epoch (`CosineAnnealingLR`, `T_max` = 300).
6. **Spatial-only S5 is not in the paper.** The paper reports S5 with full BPTT only.
   The official code supports TBPTT(1) only with `use_parallel_scan=true`
   (the config default is false).
7. **Pre-existing failures, not introduced here.** On this Mac (jax 0.11.1,
   Python 3.14), the existing Rawat suites give the **identical** 22 failures
   before and after this branch's changes (267 passed):
   - `tests/test_cluster_gp.py::test_every_arm_has_the_same_trainable_parameter_count`;
   - 18 GP-family cases in `test_stage2_diagnostic.py`;
   - 1 case in `test_constrained_response.py`;
   - 2 cases in `test_combined_input_recurrence.py`.

   None involves the native or αP arms.

## 5. Gradient validation

`s5/online/` is a single causal step map, `carry_t, f_t = step(θ, carry_{t-1}, u_t)`,
with:
- learned poles (`Λ_re`, `Λ_im`, `log Δ`);
- native, αP and direct prospective input, where the delayed input is part of the carry;
- causal normalisation (LayerNorm, or BatchNorm with frozen statistics);
- half-GLU and residual blocks;
- a readout.

Estimators:

- `bptt`: reverse mode over the trajectory, the reference.
- `forward_mode`: `jacfwd` over the whole trajectory.
- `rtrl`: exact online forward sensitivities, `S_t = J_c S_{t-1} + J_θ`,
  contracted online with the objective.
- `spatial_online`: the same driver with `S_{t-1} := 0`.
- `spatial_stopgrad`: autodiff with the carry stop-gradiented, i.e. the official surrogate.

Objectives (`s5/online/objectives.py`) are written once and serve both the
sequence form and the online form: `pooled_features`, `pooled_logits` and `per_step`.

Results:

| check | result |
|---|---|
| RTRL and forward mode vs BPTT, float64: 3 prospective laws × 3 norms × 3 objectives | rel. error ≤ 3e-15; poles and B covered explicitly |
| same, float32 | ≤ 6e-7 |
| spatial-online vs stop-gradient surrogate | ≤ 3e-15 (float64) |
| BPTT vs central finite differences (float64) | < 1e-7 relative |
| two-tap carry vs explicit `h = A h + B+ x_t + B- x_{t-1}` | 1e-12 |
| **our layer vs the official PyTorch `S5Layer`** (native / αP / P): forward, full-BPTT gradients, TBPTT(1) gradients | all 6 cases, float64 reference vs official float32: < 5e-4 relative (`tests/test_online_official_oracle.py`). With both sides in float32, pole gradients differ by up to 4.5e-3 relative (summation order); recorded, not a tolerance |
| **Flax training substrate vs the validated reference** (native / αP × full / spatial), float64 | 1e-11; the spatial forward is bitwise equal to the full forward |

Spatial-only is a genuine truncation: pole gradients differ by more than 1e-3
relative, while readout and head gradients stay exact.

### First real-data measurement (CPU, float32, initialization, 3 training batches)

`docs/evidence/s5_online/cpu_init/`, at width 64, state 64, depth 2. It compares the
spatial-only gradient with the full-BPTT gradient at identical parameters and
objective. Each cell is cosine / norm ratio |spatial| / |full|.

| cache, norm, objective | arm | all | poles | input B | C, D |
|---|---|---|---|---|---|
| published, BN, per_step | native | 0.989 / 0.99 | 0.749 / 0.04 | 0.428 / 0.07 | 0.977 / 0.97 |
| published, BN, per_step | αP | 0.997 / 1.00 | 0.534 / 0.10 | 0.373 / 0.12 | 0.995 / 1.00 |
| speaker-disjoint, LN, per_step | native | 0.985 / 0.99 | 0.667 / 0.05 | 0.446 / 0.08 | 0.982 / 0.99 |
| speaker-disjoint, LN, per_step | αP | 0.996 / 1.00 | 0.371 / 0.13 | 0.405 / 0.15 | 0.996 / 1.00 |
| speaker-disjoint, LN, pooled_features | native | 0.973 / 0.98 | 0.723 / 0.04 | 0.434 / 0.07 | 0.981 / 1.00 |
| speaker-disjoint, LN, pooled_features | αP | 0.993 / 0.99 | 0.464 / 0.10 | 0.391 / 0.09 | 0.995 / 1.01 |

The overall cosine is high because readout, C and D dominate the gradient norm. For
the recurrent parameters, spatial-only recovers only 4–15% of the gradient
magnitude, with cosines of 0.37–0.77. This is a description at initialization, not
an accuracy result. The GPU gate repeats it at depths 2 and 6.

### Plug-in point for future learning rules

A rule implements `init(step_map, dtype)` and `step(step_map, θ, c, u, S) ->
(c', e, de/dθ, S')`. Structured RTRL, selective eligibility cancellation and the
new prospective Gauss–Newton principle are added to `estimators.RULES` and are
then automatically:
- validated against BPTT by `probe gradcheck`;
- compared per parameter group by `metrics.compare`.

## 6. Measurements recorded by the gate job

- `gradcheck`, float64 and float32, on the GPU.
- `gradients`: spatial-only vs full-BPTT gradient cosine and relative error per
  group (poles, B, C/D, rest, readout) at full size on real training batches,
  for both caches and both objectives.
- `scaling`: compile time, synchronized step time, sequences/s and allocator peak
  vs T ∈ {161, 322, 644, 1288, 2576}, for each arm × rule. Shapes are width 64 at
  depth 2 and depth 6. Both the published objective pairing and the matched
  `per_step` objective are measured.
- `online_scaling`: BPTT, dense RTRL and spatial-online cost vs T on a small network.
- Reproducibility metadata: commit, versions, GPU, Slurm job, split digests and
  speaker overlap.

## 7. Cluster commands

Both scripts were tested with dry runs, which also check that they refuse wrong GPU
counts. Nothing has been launched.

- **Gate** (1 × RTX 4090): `bin/run_experiments/cluster_s5_online_gate.sh`. It
  builds or verifies the caches in `$PROSPECTIVE_RUNS/s5-online-data`, runs the
  numerical gate on the GPU, then the measurements. It writes `GATE`.
- **Training** (4 × RTX 4090, one seed per job):
  `bin/run_experiments/cluster_s5_online_train.sh`, with
  `PROTOCOL=published|controlled`, `SEED`, `N_LAYERS` (2 first, then 6) and,
  for the controlled protocol, `OBJECTIVE`. It refuses to start unless
  `GATE_ROOT/GATE` is PASS at the same commit.

## 8. Checkpoints for the temporal-credit diagnostic

Status on 2026-11-27: **no checkpoint of this study exists yet.** Nothing has been
launched, because the gate must pass first. The older checkpoints elsewhere do not
qualify:
- the raw-audio three-arm runs are bidirectional, so they are not causal;
- the earlier Rawat MFCC runs used the legacy split, training-mode BatchNorm and
  10-epoch development budgets;
- no spatial-only (layer-local) checkpoint was ever trained.

Priority after the gate: one native-S5 BPTT checkpoint and one native-S5
spatial-only checkpoint, on 2 GPUs:
- `PROTOCOL=controlled`: speaker-disjoint split, causal LayerNorm, matched
  `per_step` objective;
- `ARMS="native_s5:full native_s5:spatial"`.

**Hybrid rule** (the diagnostic). `--learning hybrid --exact_groups G` takes the
exact BPTT gradient for the groups G and the spatial-only gradient for every other
group, both at the same forward pass, dropout key and batch statistics.
- Groups: `poles` (Λ, log Δ), `B`, `C`, `D`, `glu`, `norm`, `input`, `readout`.
- They are '+'-joined and can be layer-qualified, e.g. `L1.poles`.
- `--init_from RUN:best` continues from a checkpoint, e.g. resuming the spatial-only
  run under a hybrid rule.
- In the launcher, an arm list such as
  `ARMS="native_s5:hybrid:poles native_s5:hybrid:B native_s5:hybrid:L0.poles native_s5:hybrid:L1.poles"`
  needs one GPU per arm.
- Cost: two backward passes per step.

Two caveats:
- This restores the exact gradient *of a parameter group*, with all temporal paths
  through every layer. Restoring temporal paths *through a chosen layer's
  recurrence* is a different intervention, a per-layer scan mode; it is not
  implemented yet.
- With `--init_from`, the optimizer state and step counter continue, so the cosine
  schedule resumes where the source run stopped.

**Package.** `python -m experiments.s5_online.package_checkpoint --run_dir RUN --out PKG
--data_root SPEECH_COMMANDS_DIR` writes:
- weights with optimizer state and batch statistics;
- architecture and preprocessing JSON;
- a fixed 128-example validation batch with its cache indices and wav file names,
  checked against the split digest;
- reference evaluation logits;
- full and spatial-only reference gradients on that batch, with per-group norms and
  cosines;
- SHA256SUMS.

A test confirms that an independent reload reproduces the logits bit for bit. No
test-split data is included.

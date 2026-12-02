# Transport, TSS and S5 on Speech Commands: controlled comparison

Branch `transport-speech`, forked from `s5-online-learning` (1c37c91). Every earlier
branch, implementation and test is preserved. Status 2026-12-01: implemented and
validated on CPU. **Nothing has been run on the cluster**; no GPU number below is
measured.

## 1. Sources

| Learner | Validated original (executed as an oracle, never copied) |
|---|---|
| Transport | `Codex/2026-11-30/new-chat/work/transport_tss_cpu/transport_step.hpp`: the fused h/l/w write of `writephase/b/phase_final12/transport_full.cpp` (sha256 `e376a932…`, byte-identical to the transport39 copy); `kernels.cpp` rules 1/2/3; `ad_reference.cpp` (scalar AD) |
| Transport input map | `transport_tss_reaching/reaching.cpp`: fixed 2×n projections with columns in the unit disc |
| TSS | `consolidate/tss/deferred.cpp` (general input, ideal synchronized RTRL), `tss.cpp` (literal RTRL), and `kernels.cpp` family 1 (zero-sum quotient); the vendored copies are byte-identical (`tests/transport_reference.py` checks SHA-256) |
| Rawat αP-S5, native S5 | this repository (`s5/rawat_s5.py`), validated earlier against the official prospective-rqf code |

The tests compile the C++ from `TRANSPORT_REFERENCE_ROOT` into a temporary
directory after checking digests.

## 2. Architectures (one causal protocol)

All arms share:

- the speaker-disjoint split (official lists) and the standardised 20-MFCC frames (161 frames, 10 ms hop);
- the **same readout**: LayerNorm → Dense 64 → Dense 256 → GELU → dropout 0.1 → Dense 10, applied at every frame;
- the per_step cross-entropy with label smoothing 0.1;
- AdamW 1e-3, batch 32, clip 1.0, cosine schedule over 300 epochs, early stopping after 20 epochs, and the best-validation checkpoint.

The test split is never opened.

- **Transport** (`s5/transport/`). One layer of U independent 12-cell lines (mode 1, K = 8).
  - Each line has its own fixed projection of the frame to (X, Y). The steering angles θ and the readout are trainable.
  - Rules:
    - `online`: exact historical steering credit through the w register; a custom VJP for training, plus a streaming implementation.
    - `full`: BPTT through the two-register program.
    - `current`: the archive's approximate current-write-only control.
  - Weight decay does not apply to θ, which is an angle.
- **TSS** (`s5/tss/`). Zucchet et al. Eq. 19 with ZOH, in the archive's general-input form.
  - Per cell: learned log τ and ω, and complex input weights on the 20-dim frame.
  - Initialisation follows the archive: τ log-uniform over 1–100 frames, rate in [−0.8, 0.8] rad/frame. W ~ N(0, τ/n_in) generalises the archive's sqrt(τ/3).
  - log τ is clipped to [−2, 6] after each step, with no weight decay on log τ and ω.
  - Rules: `rtrl` = the exact gradient (ideal synchronized prospective RTRL); `spatial` = TSS prospective spatial-only learning (sensitivities restart every frame).
- **Native S5, one layer, structured** (`native_s5:structured`). The encoder and the layer's pre-norm are the fixed input projection (frozen by the optimizer). Λ, Δ, B, C, D, the GLU and the readout train.
- **Native and αP S5, depth 2 and 1** (`full`, `spatial`): the existing four-arm implementation.

**One engine for TSS and structured S5** (`s5/structured/rtrl.py`). A diagonal ZOH
layer has exact per-mode sensitivities:
- for each pole family k: σ_k ← A σ_k + A_k s + B̄_k z;
- for the input matrix: traces q ← A q + z, with ∂s/∂M = b q.

These are contracted at every frame with the instantaneous readout cotangent. The
TSS memory map *is* a native S5 ZOH layer with Λ = −(1+iω)/τ, Δ = 1 and B̃ = W/τ
(verified to 1e-13), so ideal synchronized TSS RTRL and structured S5 forward
differentiation are one algorithm. They are applied to two different
parameterisations and input paths: TSS has learned input weights on the raw frame
and no C/D/GLU; S5 has a fixed encoder followed by C, D, GLU and a residual. They
therefore remain separate arms on one engine.

**Teaching and update regime (not interchangeable):**

- TSS here uses **ideal synchronized teaching**: the readout cotangent is exact at every frame. The paper's **finite, continuously evolving prospective teaching** (Eq. 17 error neurons with their own time constant, as in `Codex/2026-11-02/.../prospective_rtrl_experiment`) is **not** implemented.
- Every arm uses **fixed-parameter gradient accumulation**: parameters are frozen within each sequence and the update is applied after each batch of 32 complete sequences. The TSS paper and the reaching study update parameters during the sequence. These results say nothing about that regime, and no equivalence is claimed.
- In this regime the exact online rules (transport `online`, TSS `rtrl`, S5 `structured`) produce *the same gradient* as BPTT of the same model.
- **What training executes (`--grad_impl`, recorded in every run's config and metrics; §8).** Transport `online`, TSS `rtrl` and native/αP S5 `spatial` TRAIN with the streaming engines (`--grad_impl streaming`, set by the arm grammar): one forward sweep per sequence, with the per-frame loss differentiated and accumulated at once, and no time-indexed gradient or activation tape. Every other rule trains in reverse mode, unchanged: BPTT `full`, transport `current` (custom VJP), TSS `spatial`, and `structured` (BPTT with a frozen input map).

## 3. Sensory map, clock and launch angle (`docs/evidence/transport/cpu/inputs.json`)

- **The reaching map cannot be used unscaled.** With unit-disc columns, the radius of projected standardised MFCC has median 2.59 and maximum 20.8. 88% of frames leave the unit disc, where the Courant number leaves [0, 1].
- **Disc map (primary).** The reaching projection is divided by a fixed per-line scale: the maximum radius over the **training split**, with no labels. The training cap is ≤ 1 by construction, and validation saturation is 0.0%. Under this scale:
  - median radius 0.12, 99.9th percentile 0.57;
  - correlation of radius with MFCC c0 (energy) is 0.60, so magnitude is retained;
  - observed Courant range is [0.324, 0.992].

  The scale is recorded in each run's config. A radial guard exists only for frames outside the training range.
- **Unit-circle map (reference).** It discards magnitude. Both maps are verified against the original kernel (§5).
- **Clock (native, unchanged).** At 10 ms per frame, a line's feature sensitivity to an input perturbation falls below 1% after 20–29 frames (median 240 ms). The nominal range is 120–380 ms. A clip is 161 frames (1 s), so each line sees roughly a quarter of a word. The TSS initialisation spans τ = 10 ms to 1 s.
- **Launch angle** χ = atan2(Y₀, X₀) of the first frame.
  - It is scale-invariant, so it is identical under both maps.
  - There are no exact-zero frames. The smallest first-frame radius is 0.009, or 0.4% of the median, so the angle is always defined.
  - 21% of clips contain repeated constant (padding) frames; these are not zero.
  - An exact-zero first frame gives χ = 0 in both the original and the port (tested).
  - No numerical problem was found, so the rule is preserved.

## 4. Budgets

Parameters are counted from the models. Persistent scalars are the logical real
values per sequence (complex counted twice), and include sensitivity, boundary and
cached values.

**A. Shallow comparison (one recurrent layer, ≈ 38 k parameters, shared readout):**

| Arm | Params (recurrent) | Persistent reals / sequence |
|---|---|---|
| transport U12 online, disc | 38,294 (12) | 480 = 288 h,l + 144 w + 24 previous payload + 24 cached cos/sin |
| transport U12 full / current | 38,294 (12) | 336 (+ BPTT tape 46,656 for `full`) |
| TSS P109 rtrl | 38,240 (4,578) | 5,014 = 218 state + 4,360 input traces + 436 pole traces |
| TSS P109 spatial | 38,240 (4,578) | 218 |
| TSS P10 rtrl (**storage-matched** to transport U12) | 21,014 (420) | 460 |
| native S5 64/64/1 structured | 37,482 (36,010 trainable) | 4,352 = 64 state + 4,096 B traces + 192 pole traces |
| native S5 64/64/1 full / spatial | 37,482 | 64 (+ BPTT activations for `full`) |

**B. Parameter-matched comparison against depth-2 S5 (≈ 50 k):**

| Arm | Params | Persistent reals |
|---|---|---|
| native / αP S5 64/64/2 full, spatial | 50,122 | 128 / 256 (αP keeps the delayed input) |
| transport U20 online | 50,974 | 800 |
| TSS P177 rtrl | 50,072 | 8,142 |

Measured on CPU (XLA compiled temporary memory, which is not process RSS; batch 32, T = 161, `resources_cpu.json`):

| | temp MiB | step ms |
|---|---|---|
| transport U12 online custom-VJP / streaming / full BPTT | 56.5 / **6.1** / 78.8 | 14 / 26 / 19 |
| TSS P109 reverse mode / streaming RTRL | 57.0 / **6.2** | 5.3 / 26 |
| S5 64/64/1 full / structured streaming | 44.9 / **5.8** | 4.9 / 28 |
| S5 64/64/2 full / spatial | 65.3 / 57.4 | 7.6 / 6.6 |

From T = 161 to 644, the streaming rules grow from 6.2 to 8.3 MiB (TSS) and from 8.5 to 15.5 MiB (transport U20); the growth is the input. Reverse mode grows linearly: TSS 57 → 239 MiB, transport BPTT 120 → 480 MiB.

Accounting rules:

- The MFCC batch (input storage) is common to all arms.
- Per-step logits (output storage) are stored by every non-streaming arm.
- AdamW keeps 2 moments per parameter.
- No arm uses activation replay.
- **The S5 spatial memory row is implementation memory.** The stop-gradient surrogate stores activations; its logical storage is the forward state only.

## 5. CPU validation (all pass; `validate_x64.json`, `validate_x32.json`, tests)

| Check | float64 | float32 |
|---|---|---|
| Transport features and b·w vs original C++ (U ≤ 16, T ≤ 400; disc- and unit-circle-mapped real MFCC; near-zero, exact-zero, unit-radius, padded frames) | ≤ 4e-15 | — |
| Transport complete gradient vs C++ rules 1/2/3 and scalar-AD tape (both maps, variable lengths, multiple reads) | ≤ 1e-12 rel | — |
| Transport online vs BPTT in the classifier (U = 1–32, all objectives, both maps, real batch) | θ ≤ 5e-14 | θ ≤ 2.5e-5 |
| TSS JAX vs deferred and literal (general input) and quotient (dense reads) | ≤ 1e-11 rel | — |
| TSS structured RTRL vs reverse mode (P = 1–109, real batch) | ≤ 3e-15 | ≤ 1.4e-6 (5.2e-4 worst in tests) |
| S5-1L structured vs reverse mode (Λ, Δ, B, C, readout; up to 64/64; real batch) | ≤ 1.6e-15 | ≤ 1.2e-6 |
| TSS memory = S5 ZOH layer under the reparameterisation | 1e-13 | — |
| Streaming implementations hold no T-sized buffer (compiled memory flat; reverse-mode tape grows > 3× from T 161→644) | tested | tested |

The full suite also passes in a fresh minimal venv containing only the pinned packages:
111 passed (float64), and 119 passed + 39 skipped (float32).

**Unfavourable findings (kept):**

- Transport current-write-only θ gradient: 95–99% relative error on real data.
- TSS spatial-only learning: 59–68% relative error on the memory gradient.
- The archive's current-write-only control is not the S5-style one-step truncation (cosine −0.13 between them).
- In float32, the sequential stream and XLA's parallel scan differ by up to 5e-4 relative for slow TSS poles.
- On CPU the streaming rules are 2–6× slower per step than reverse mode.
- Matching parameters puts the transport budget into its readout: 12–20 recurrent parameters.
- Parameter matching and storage matching cannot hold at once: TSS P109 carries 10× the transport's online storage.

## 6. Unresolved and not done

1. The C++ oracle parity runs only on the laptop. The cluster gate runs every JAX-side check on the GPU.
2. No GPU measurement exists yet. MFCC features built with torch/torchaudio 2.11 on the cluster may differ in the last bits from the laptop caches (2.13/2.11). Split file lists must match; `check_dataset` verifies this.
3. Not implemented:
   - streaming of the pooled_features objective (the custom VJP is exact for it);
   - finite TSS teaching;
   - structured αP-S5;
   - a slowed transport clock;
   - learned projections and stacked transport layers.
4. The pilot uses one seed, which is feasibility, not a conclusion.
5. The streaming rules run a sequential loop over the 161 frames. Their GPU speed is unmeasured until the profile job runs; on CPU they are 4-6x slower per step than reverse mode (§8).

## 7. Batch jobs (pgi15-gpu13)

`slurm/` holds standalone Slurm jobs; each takes the full commit as its first
argument and stops unless the checkout at `/Local/durso/final-prospective-s5-transport`
is exactly that commit with no modified tracked file. GPUs are the ones Slurm
allocates (`CUDA_VISIBLE_DEVICES`), one per arm.

| Job | Command | Resources |
|---|---|---|
| environment + data | `sbatch slurm/setup.sbatch <sha>` | 1 GPU, 4 h |
| correctness gate | `sbatch slurm/gate.sbatch <sha>` | 1 GPU, 8 h |
| profiling (needs PASS gate) | `sbatch slurm/profile.sbatch <sha>` | 4 GPUs held, 4 h |
| one group (needs PASS gate) | `sbatch slurm/train.sbatch <sha> <group> [seed]` | 4 GPUs, 24 h |
| whole chain | `bash slurm/submit_campaign.sh <sha>` | setup → gate → profile → g0-priority (g1–g4 retained, not submitted) |
| chain without setup | `START_AT=gate bash slurm/submit_campaign.sh <sha>` | gate → profile → g0-priority (no reinstall, no cache rebuild) |
| diagnosis of a failed gate | `sbatch slurm/diagnose_gate.sbatch <sha> <failed gate root>` | 1 GPU, 2 h; not a gate |
| training smoke test (needs PASS gate) | `sbatch slurm/smoke.sbatch <sha>` | 4 GPUs, 2 h |
| **consolidated chain** | `bash slurm/submit_chain.sh <sha> <failed gate root>` | verify → gate → smoke → profile → g0-priority, each `afterok` on the previous one; no setup |

**Training smoke test** (`bin/run_experiments/study_smoke.sh`, `experiments/transport/smoke_check.py`). Runs the four g0-priority configurations with their exact runner flags (batch 32, real data, real optimizer schedule, float32) and `--smoke_batches 20`: 20 updates per epoch, validation on the first 640 validation sequences.
- `split/`: two epochs, then a second process resumes from the `last` checkpoint for a third.
- `continuous/`: three epochs in one process.

Checks:
- compilation and the expected gradient implementation;
- updates N, 2N and 3N;
- finite loss, gradient norm and validation metrics;
- the parameters' global norm changes every epoch;
- `last` and `best` checkpoints exist;
- resume reproduces the uninterrupted run (relative difference ≤ 1e-6).

On CPU (synthetic cache, N = 3), all four arms pass, and resume reproduces the uninterrupted run exactly.

**Matmul precision.** Every check runs at `JAX_DEFAULT_MATMUL_PRECISION=highest`,
the precision training uses (runner `--matmul_precision`, default `highest`).
This is set in `study_common.sh`, `tests/conftest.py` and `probe --matmul_precision`.
XLA's GPU default allows TF32 for float32 matmuls (about 10 mantissa bits) on the
RTX 4090. The first gate (2fdbb77) ran its pytest suites and the transport probe
at that default and failed in float32; `diagnose_gate.sbatch` reruns those
failures at both precisions. An explicit `JAX_DEFAULT_MATMUL_PRECISION` is
respected, so TF32 can still be reproduced on purpose.

Resubmitting a training job for a group whose directory exists resumes it: every
unfinished arm continues from its `last` checkpoint, and arms that already
completed are not restarted. A group directory started at another commit is
refused. Job logs: `/Users/durso/s5-runs/transport-study/slurm/<job-name>-<jobid>.out`.

## 8. First campaign: `g0-priority` (streaming training)

Four arms on four GPUs, approximately matched parameters, seed 0:

| Arm | Params | Training implementation | Persistent reals / sequence (recurrent / credit / time-indexed) |
|---|---|---|---|
| transport U20 online, disc | 50,974 | streaming exact online (h, l, w registers) | 560 / 240 / 0 |
| TSS P177 rtrl | 50,072 | streaming forward RTRL (structured sensitivities), ideal synchronized teaching | 354 / 7,788 / 0 |
| αP-S5 64/64/2 spatial | 50,122 | streaming spatial-only (TBPTT(1)), per frame | 256 / 0 / 0 |
| αP-S5 64/64/2 full | 50,122 | reverse-mode BPTT, unchanged | 256 / 0 / ≥ 41,216 (lower bound; the compiled step's temp memory is the measured figure) |

**Protocol, identical for all four:**
- at most 300 epochs, patience 20;
- batch 32 (961 updates per epoch);
- AdamW 1e-3 with cosine to 1e-6, weight decay 1e-4 (θ, log τ and ω exempt), global-norm clipping 1.0;
- label smoothing 0.1, per-frame objective;
- causal LayerNorm, speaker-disjoint split, test split never opened.

Parameters are fixed within each batch of 32 sequences, and the update is applied afterwards through one shared function (`apply_update`).

**Implementation** (`s5/streaming_training.py`, `experiments/gp/rawat_benchmark.py`):
- **Dropout.** The readout's dropout uses one mask per sequence, broadcast over frames as in the flax modules, drawn explicitly with the same distribution.
- **αP spatial.** Each frame's loss is differentiated through that frame's computation only: all layers, the current input taps, and the coefficients read from the model's own SSM modules (pole clipping, α gain, two-tap law). The previous state and the delayed input tap are constants. The coefficient gradients are pulled back to Λ, B, C, D and log Δ once per batch.
- **Ahead-of-time compilation.** The training step is compiled ahead of time on the real batch shape. Its XLA memory plan is recorded (`startup` record in metrics.jsonl), and that executable is what trains.

**Validation** (`tests/test_streaming_training.py`; `probe validate`, section `training`). Streaming is compared against the existing reverse-mode implementations with the same dropout masks:

| Check | float64 | float32 |
|---|---|---|
| Gradients, every parameter (small models, T = 1 and 30, exact-zero first frame) | ≤ 1e-14 | ≤ 3e-3 tolerance |
| Gradients, production size (U20, P177, αP 64/64/2; B = 8, T = 161; random input on CPU, real MFCC in the gate) | ≤ 7e-16 | ≤ 3.3e-7 |
| One complete optimizer update vs the existing `train_step` (clipping active and inactive, AdamW groups, TSS pole clipping) | ≤ 4e-14 (norm-relative) | ≤ 5.3e-5 |
| Compiled temp memory, slope over T (fixed compiler allocations cancel) | streaming ≤ 2.5 input frames per frame; reverse ≥ 10 input frames (≥ the complex state of every frame) | |

**Memory slope at production size** (`gate_diagnostic.py memory`, CPU, B = 8, slope over T = 161, 322, 644). Transport precomputes its fixed input map before the scan: X, Y = project(x, P) and their payloads, 4U values per frame. P is a constant, so these depend on the input only and are not a credit tape. Counting them as input, the streaming slope is:

| Arm | Streaming slope (input frames incl. fixed map) | Reverse slope (raw input frames) |
|---|---|---|
| transport U20 | 1.46 (7.3 raw input frames) | 243 |
| TSS P177 | 1.34 | 250 |
| αP spatial | 1.00 | 177 |

**LayerNorm variance (gate 2 finding, fixed).** At "highest", one float32 test still failed on the GPU: `test_tss_structured_rtrl_equals_reverse_mode[1-False]`, with stream vs reverse-mode at 4.97e-3 against a 2e-3 tolerance.
- *Cause.* With one cell, the readout LayerNorm sees two features. Its input cotangent is then a cancellation, ε/(d²+ε)^{3/2} with d = (a−b)/2. flax's default single-pass variance, E[x²]−E[x]², has a float32 rounding error that is large relative to that small value.
- *Size (CPU, against float64).* Feature cotangent error 5.1e-2 single-pass vs 1.6e-5 two-pass. The reverse-mode reference (the model) carried the error, mostly in `tss.W`, at about 4e-3 relative; the streaming engine's own LayerNorm was already two-pass.
- *Fix.* Every LayerNorm of the four configurations now uses `s5.norm.layer_norm()` = `nn.LayerNorm(use_fast_variance=False)`. It is the same function in exact arithmetic: the float64 gradient changes by 1.3e-11 and the parameter tree is identical.
- *Result (CPU float32).* The test value falls from 5.2e-4 to 9.2e-5, and reverse-mode's error against float64 from 5.1e-4 to 1.1e-4.

**Float32 margin audit (CPU).** The gate's float32 suites were rerun with every float32 tolerance divided by 10.
- 140 tests pass.
- Only `test_online_hybrid::test_hybrid_step_uses_exact_gradient_exactly_where_selected` has less margin: its worst entry is at 0.30 of the tolerance, about 2 float32 ulps at the gradient scale. This is the hybrid rule, which is not a campaign arm.
- The probe validate sections are all at 0.5% of their thresholds or less.

**Optimizer amplification (float32).** The first AdamW step is −lr·g/(|g|+ε) per entry, a nearly sign-like map. Entries with |g| near ε turn a small gradient difference into a much larger relative update difference. On CPU at `highest`:
- grad_rel 1.7–2.8e-7 gives update_rel 2.8–7.5e-5, an amplification of about 160–410×;
- the comparison floor, two reverse-mode implementations of the same update (`pipeline_rel`), is already 1.8e-5–1.2e-4;
- no entry's sign is unstable;
- every entry satisfies |Δu_i| ≤ 2·lr·|Δg_i|/(max|g_i|+ε) + 4 ulp(|p_i|+lr), with a maximum ratio of 0.48.

**CPU cost of the executed training step** (`docs/evidence/transport/cpu/executed_steps_cpu.json`; laptop CPU, batch 32, T = 161; not GPU numbers):

| Arm | Temp memory (MiB) | Step time (ms) |
|---|---|---|
| transport U20 online, streaming | 8.9 | 31 |
| TSS P177 rtrl, streaming | 8.3 | 36 |
| αP spatial, streaming | 7.6 | 50 |
| αP full, BPTT | 73.2 | 8 |
| (transport U20 full BPTT, for reference) | 120.2 | 27 |

**Recorded per run.** Training-only seconds (`train_s`) and end-to-end wall clock (`wall_since_start_s`, including setup, compilation, validation and checkpoints, summed over resumed processes). Also: process peak device memory before the first validation (training only) and after; the compiled step's temp memory; the executed per-sequence storage; validation accuracy per epoch; and update counts. `summarize` reports accuracy at equal updates, at equal training seconds and at equal end-to-end wall clock.

**Results (seed 0, a122f38; analysis in `experiments/transport/g0_analysis/`, outputs in `docs/evidence/transport/g0-priority-analysis/`).** Best validation accuracy: αP full 0.948, αP spatial 0.936, TSS 0.927, transport 0.920.
- *Transport underfits.* Eval-mode train accuracy is 0.918, the same as validation.
- *Its memory horizon is fixed.* 90% of the impulse energy is gone by 16 frames on every line, at initialisation and after training. The 12 cells / Courant number 0.658 give an advection time of 18.2 frames. The steering angles moved (mean |Δθ| 0.75 rad), but with the median projected radius at 0.12 they can modulate the clock by only about ±6%.
- *The readout ignores each line's orientation* 8θ + χ.
- *Per-frame accuracy* peaks at 0.65 and is 0.24 at the final frame. TSS and αP reach ≥ 0.90.

## 9. Fixed clock multipliers: group `g5-clock` (completed, seed 0; results at the end of this section)

**Question.** Do longer and heterogeneous memory timescales let the same learner close the gap? The definition (`s5/transport/line.py`, runner `--clock_scale`, arm grammar `transport:online:20:beta=<b>[,<b>...]`) is:

c_new = β_u · c_original, with β_u a FIXED per-line constant in (0, 1].

- The steering derivatives scale with it: d → β d and dd → β dd, since β does not depend on θ.
- Every other clock coefficient (A, C, s_a, s_c, w_a, w_c and their derivatives) is the same function of the scaled (c, d, dd).
- So h, l and w remain the exact θ-derivatives and dR/dθ = b w holds unchanged. Equivalently, the normaliser 1.52 becomes 1.52/β.

**Kept unchanged:** the prospective writer, the angular representation, the three-register exact online rule and its streaming engine, the parameter count (50,974), the per-sequence storage (800 reals, no time-indexed state) and the protocol. β is a constant like the projection P; it is recorded in `config.json` (`clock_scale`, and `arm_definition.clock_scale.beta`).

**Arms.** All four use otherwise identical flags; the control is the completed g0 `transport-online-U20-disc` (β = 1):

| arm | β | advection 12/c̄ (frames) |
|---|---|---|
| `transport-online-U20-disc-b1_2` | 1/2 on all 20 lines | 36.5 |
| `transport-online-U20-disc-b1_4` | 1/4 | 73 |
| `transport-online-U20-disc-b1_8` | 1/8 | 146 |
| `transport-online-U20-disc-b1-1_2-1_4-1_8` | 1, 1/2, 1/4, 1/8, interleaved (line u gets entry u mod 4; five lines each, each group spanning the equally spaced initial angles) | 18 / 36 / 73 / 146 |

**Pre-training validation** (CPU; `experiments/transport/clock_scale_check.py`, `docs/evidence/transport/cpu/clock_scale_check_x64.json` / `_x32.json`; tests `tests/test_transport_clock_scale.py`, now in the gate):

| β | 1 | 1/2 | 1/4 | 1/8 |
|---|---|---|---|---|
| max spectral radius of the frozen-clock line map, over the reachable input disc | 0.815 | 0.917 | 0.961 | 0.981 |
| max over k ≤ 161 of ‖M^k‖₂, h block (amplification) | 1.000 | 1.000 | 1.000 | 1.000 |
| DC gain, every cell (attenuation of slow input) | 1 (±6e-15) | 1 | 1 | 1 |
| cell-11 impulse: centroid / width (frames) | 17.2 / 2.4 | 35.4 / 5.6 | 71.6 / 12.0 | 144.3 / 24.7 |
| width in cells (numerical dispersion) | 1.58 | 1.85 | 1.97 | 2.03 |
| reflection at the outflow boundary (energy fraction) | 6e-6 | 7e-6 | 1.4e-5 | 1.9e-5 |
| step response: cell 11 reaches 50% after (frames) | 17 | 35 | 71 | 143 |
| amplitude at 4 Hz, cell 0 / cell 11 | 0.996 / 0.990 | 0.989 / 0.911 | 0.939 / 0.394 | 0.617 / 0.002 |
| amplitude at 16 Hz, cell 0 / cell 11 | 0.918 / 0.676 | 0.643 / 0.009 | 0.316 / 0.000 | 0.153 / 0.000 |
| real validation data, impulse lag 90% / 99% (frames, median line) | 16 / 19 | 32 / 39 | 64 / 80 | 104 / 119 |
| frame-0 impulse energy left at the final frame (/ peak) | 4e-78 | 2e-25 | 6e-9 | 3.5e-2 |
| feature RMS, cell 11 / cell 0 | 0.93 | 0.86 | 0.68 | 0.21 |
| float32 vs float64 features (relative) | 1.4e-7 | 1.5e-7 | 1.9e-7 | 2.3e-7 |
| online and streaming vs BPTT, float64, U20, real batch | ≤ 2e-16 | ≤ 2e-16 | ≤ 2e-16 | ≤ 2e-16 |
| online vs BPTT, float32 (steering) | 3.8e-5 | 3.2e-5 | 1.8e-5 | 1.9e-5 |

What these numbers show:
- **Stable, no amplification, no attenuation of slow input.** The stable linear filter has unit DC gain in every cell, and its numerical dispersion stays near 2 cells at the last cell.
- **The cost of slower writing is low-pass filtering.** At β = 1/8, cell 0 passes 4 Hz at 0.62 and cell 11 only content below about 1 Hz. Fast detail must come from fast lines, which is why the mixed arm keeps five β = 1 lines.
- **Cells fill later.** At β = 1/8, cell 11 is filled only after about 113 frames (1%) to 143 frames (50%), and its RMS is 0.21 of cell 0's.

The control path (β unset) reproduces a122f38 bit for bit: validation accuracy and cross-entropy, logits, and the streaming loss and gradients of the completed control checkpoint. The C++ oracle parity (17 tests) is unchanged.

**Local CPU smoke** (real cache, 3 updates per epoch; not a result). All four arms pass `smoke_check`: N/2N/3N updates, finite metrics, changing parameters, checkpoints, and resume identical to the uninterrupted run (difference 0).

**Execution.** `bash slurm/submit_group.sh <sha> g5-clock` chains gate → smoke (`g5-clock`) → profile (`g5-clock`) → train (`g5-clock`, seed 0) on pgi15-gpu13, each stage `afterok` on the previous one.

**Measurements after training.** `python -m experiments.transport.analyze_runs --cache <cache> --out <json> <g0 group dir> <g5 group dir>` reports, per arm:
- best and re-evaluated validation accuracy;
- eval-mode train accuracy;
- per-frame and running-mean validation accuracy, final-frame accuracy (retention) and the peak frame;
- validation accuracy at matched updates;
- training seconds per epoch, compiled temp memory and peak memory;
- for transport arms: β, θ (init / best / last), |Δθ| per β group, the Courant number and impulse horizons with the learned angles, and ablations (θ back to its initial value; each β group's features zeroed).

On the completed g0 group it reproduces the numbers above (`docs/evidence/transport/g0-priority-analysis/analyze_runs_g0.json`).

### Results (seed 0; `docs/evidence/transport/g5-clock-analysis/`)

Trained at 2b3dc29 on pgi15-gpu13 (job 80059) after a PASS gate, smoke and profile. Validation and training-subset numbers only; the test split was not opened. One seed: the validation standard error is about 0.4 points and seed-to-seed variance has not been measured.

| arm | best val | eval-mode train (4096) | train − val | per-frame peak (frame) | final frame | pooled − peak frame | val CE | per-step train loss at best |
|---|---|---|---|---|---|---|---|---|
| control β = 1 (g0) | 0.920 | 0.918 | −0.002 | 0.645 (86) | 0.24 | +0.27 | 1.15 | 1.77 |
| β = 1/2 | **0.929** | 0.934 | +0.005 | 0.756 (97) | 0.40 | +0.17 | 0.89 | 1.58 |
| β = 1/4 | 0.918 | 0.926 | +0.008 | 0.872 (121) | 0.73 | +0.05 | 0.75 | 1.41 |
| β = 1/8 | 0.899 | 0.922 | +0.023 | 0.883 (141) | 0.85 | +0.02 | 0.78 | 1.39 |
| mixed 1, 1/2, 1/4, 1/8 | 0.917 | 0.924 | +0.007 | 0.871 (118) | 0.81 | +0.05 | 0.72 | 1.40 |
| TSS (g0) | 0.927 | 0.935 | +0.009 | 0.899 | 0.87 | +0.03 | 0.65 | 1.34 |
| αP-S5 spatial (g0) | 0.936 | 0.944 | +0.008 | 0.900 | 0.84 | +0.04 | 0.65 | 1.31 |

Measured:
- **Horizons are set by β, not learned.** Impulse lag 90 % / 99 % with the learned angles: 32/39, 64/80, 104/119 frames for β = 1/2, 1/4, 1/8, identical to initialisation.
- **Steering.** Mean |Δθ| 0.62–0.65 rad in the uniform arms (control 0.75). Returning θ to its initial value costs 0.9 / 0.8 / 1.2 points (β = 1/2, 1/4, 1/8).
- **Mixed arm.** Zeroing one group's features gives 0.822 (β = 1), 0.743 (1/2), 0.435 (1/4), 0.662 (1/8): the readout relies most on the β = 1/4 lines, and the arm's per-frame profile, pooling gain and accuracy match the uniform β = 1/4 arm. Zeroing shifts the LayerNorm statistics, so this measures reliance, not marginal value.
- **Matched updates = matched compute** within transport (identical step cost). Best validation at 300 / 600 / 900 s of training: β = 1/2 0.922 / 0.925 / 0.929; control 0.907 / 0.913 / 0.918; αP-S5 spatial 0.902 / 0.910 / 0.920.
- **Costs unchanged by β.** 11.9 MiB compiled step temp, ~34 MiB peak device memory (≈474 MiB per process in nvidia-smi with the CUDA context), 14.2–14.7 s/epoch (≈2150 seq/s), ~84 % GPU utilisation.
- **Stopping.** All runs stopped by patience with the learning rate at 72–82 % of peak (no annealing).

Interpretation (hypotheses where marked):
- Slower clocks make every frame better (peak 0.645 → 0.883, final 0.24 → 0.85) but make the frames redundant, so mean-logit pooling gains less (+0.27 → +0.02). β = 1/2 is the best of the tested trade-offs (measured). *Hypothesis:* with 12 cells per line, a slower clock spreads the same cells over a longer window and low-passes it (the pre-training transfer table: β = 1/8 cell 11 passes 4 Hz at 0.002), trading phonetic resolution for horizon.
- The per-step training loss and the pooled validation CE both fall monotonically as β decreases while accuracy does not (measured): the objective rewards memory beyond what helps accuracy. *Hypothesis:* this is why the mixed readout leans on its slow lines; the mix also leaves only five lines per timescale.
- The transport arms underfit rather than overfit (train ≈ val), except β = 1/8 (+2.3 points; *hypothesis:* slow features carry speaker cues on the speaker-disjoint split).
- Relative to αP-S5 spatial (0.936), the remaining 0.7 points are present on training data (0.934 vs 0.944), so not generalisation; slower clocks reach αP-S5-spatial per-frame retention without closing it, so not memory horizon; the objective is identical across arms. The most likely remaining cause is the representation (fixed 12-cell linear bank, no learned temporal processing after the nonlinearity); expressivity and representation are not separable with these runs.

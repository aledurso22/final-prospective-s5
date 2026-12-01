# Prospective transport learner on Speech Commands

Branch `transport-speech`, forked from `s5-online-learning` at 1c37c9143d89 (all
earlier S5 work, tests and branches unchanged). Status 2026-12-01: implemented and
validated on CPU; nothing launched on the cluster.

## 1. Source located, and assessment

| What | Where (outside this repo) |
|---|---|
| Original single-line writer | `Codex/2026-11-26/new-chat-3/work/writephase/b/phase_final12/transport_full.cpp`, sha256 `e376a932…`; byte-identical to the `credit-timescale/transport39/source/…` copy and to the `vendor/` copy of the multi-line study |
| Multi-line implementation (authoritative for this port) | `Codex/2026-11-30/new-chat/work/transport_tss_cpu/`: `transport_step.hpp` (fused h/l/w write, `clock_at`), `kernels.cpp` (rules 1 exact, 2 current-write-only, 3 BPTT), `ad_reference.cpp` (independent scalar AD), `results/REPORT.md` |
| Fixed-projection precedent | `Codex/2026-11-30/new-chat/work/transport_tss_reaching/` (three lines, fixed 2×9 projections into the unit disc, slowed clock) |
| Handover | `Codex/2026-12-01/new-chat-5/outputs/Research-Handover/Master-Research-Handover.pdf` (same file as `2026-11-26/new-chat-3/handover-build/delivery/`), guide `handover-build/guide/07-reproduce-reference-learners.md` |

No separate implementation handover for Speech Commands exists. The handover
states that "External Speech Commands weights/evaluations … were unavailable".
None was needed: the multi-line kernel is small, self-contained and has its own
verification (`verify.py`, `results/verification.json`). Everything below was
checked against those sources **executed as an oracle**. They are not copied
into this repository; the tests compile them from `TRANSPORT_REFERENCE_ROOT`
after checking their SHA-256.

Assessment. The kernel is a clean, explicit, well-verified finite-volume
writer. Per line: 12 cells × (h, l, w), one steering angle θ, K = 8, mode 1
(time-averaged characteristic), strength 0.52, width 1.52. The update of cell
k reads only the old values of cells k−1, k and k+1 plus the boundary inflow.
That made a vectorised port possible with no change of arithmetic.

Properties that matter for Speech Commands:

- The mechanism is defined on a planar sensory input (X, Y). Every validated
  task fed it per-frame de-meaned, unit-RMS three-channel frames, and those
  lie exactly on the unit circle (X² + Y² = 1). The reaching study fed it
  inputs in the unit disc. This bound is what keeps the Courant number
  c = (1 + 0.52 ax)/1.52 inside [0.316, 1]. The cubic payload
  X(1 − 0.2X²) is also only monotone for |X| < 1.29.
- The memory of a line is its transit time. At the native clock (one cell per
  tick at c = 1), that is 12–38 ticks, with a neutral value of 18.2 ticks.
- The launch angle χ is taken from the first input frame.
- The exact identity ∂θR = b w concerns the steering angle of independent
  lines whose inputs carry no parameters.

## 2. Integration

| File | Role |
|---|---|
| `s5/transport/line.py` | `clock`, `step` (one tick of `transport_step<Hist>`), `run` (lax.scan over a bank of U lines). `bank(θ, X, Y, rule)` provides three rules: **full** = reverse-mode AD through the two-register (h, l) program (BPTT; w is never computed); **online** = custom VJP θ̄ = Σ_t ⟨R̄_t, b w_t⟩ (exact historical steering credit, no reverse pass in time); **current** = the archive's approximate current-write-only control. Also provides the fixed projection and initialisation |
| `s5/transport/model.py` | `TransportClassifier`: fixed per-line projection 20 MFCC → (X_u, Y_u) normalised to the unit circle → U lines → R (T, 24U) → **the S5 study's readout, unchanged** (LayerNorm → Dense 64 → Dense 256 → GELU → dropout 0.1 → Dense 10, same parameter names). Also `streaming_grad`, which streams the per_step gradient with no time-indexed storage, and `storage_scalars` |
| `experiments/gp/rawat_benchmark.py` | arm `transport`, `--lines`, `--projection_seed`, rules `online` and `current` (transport only). S5 arms refuse them, and transport refuses `spatial` and `hybrid`. Steering angles get no weight decay (they are periodic and have no origin); this is declared in the config. Every S5 default is unchanged |
| `experiments/s5_online/package_checkpoint.py` | packages transport checkpoints with full, online and current reference gradients |
| `experiments/transport/probe.py` | `validate` records the measured errors and exits non-zero on failure; `resources` records compiled memory, step time and length scaling |
| `bin/run_experiments/cluster_s5_online_{gate,train}.sh` | extended (not replaced): transport gate steps, and arms `transport:<rule>:<lines>` |
| tests | `test_transport_reference.py` (oracle), `test_transport_core.py`, `test_transport_training.py`, two new launcher tests in `test_online_jobs.py` |

Reused unchanged: speaker-disjoint split and cache, MFCC preprocessing, test-split
lockout, matched objectives (`objective_loss`), training loop, selection rule
(best validation accuracy, early stopping), checkpoints, gate bookkeeping.

## 3. CPU numerical validation (`docs/evidence/transport/cpu/`)

Against the original C++ (float64; `validate_x64.json`, `tests/test_transport_reference.py`):

| Check | Cases | Max abs error |
|---|---|---|
| features R and responses b w (`features`) | U = 1–16, T = 45/161/400, frozen and mode 1 | 1.8e-15 / 4.4e-15 |
| JAX exact-online vs C++ rule 1, complete gradient (θ and the ReLU head) | U = 1, 2, 4; variable lengths; 5 scored reads per sequence; T up to 161 | 6.7e-16 |
| JAX AD (two-register BPTT) vs C++ rule 3 | same | 2.1e-15 |
| JAX AD vs the independent C++ scalar-AD tape | same | 6.2e-15 |
| JAX current-write-only vs C++ rule 2 | same | 6.7e-16 |

Inside the Speech Commands classifier, relative error of exact-online against BPTT
(U = 1, 4, 16, 32; T = 161; all three objectives):

| | float64 | float32 |
|---|---|---|
| all parameters | ≤ 3.3e-16 | ≤ 1.5e-7 |
| steering θ | ≤ 1.1e-14 | ≤ 2.0e-5 |
| streaming rule vs custom VJP | 8.8e-16 | 4.6e-7 |
| current-write-only θ (approximate) | 0.89–1.49 | 0.70–1.58 |

Also checked:

- The register identities l = h_θ/K and w = K h + h_θθ/K hold to 1e-11 against jacfwd.
- BPTT matches central finite differences.
- Any input magnitude maps to c ∈ [0.316, 1].

On a real speaker-disjoint training batch (32 × 161 frames, U = 20):

- Registers stay bounded (|R| ≤ 1.02, |b w| ≤ 7.5).
- c spans the full admissible range [0.316, 1.000].
- Online matches BPTT (θ: 5e-15 in float64, 4e-6 in float32).
- Current-write-only is off by 0.93–0.95 relative on θ. Historical credit is not a small correction on this data.

Note: the archive's current-write-only control is not the S5-style one-step
truncation. On a random cotangent at T = 161:

- stop-gradient on the carried field: cosine 0.79 with the exact gradient, but 6.5× off in relative norm error;
- current-write-only: cosine 0.13 with the exact gradient, and −0.13 with the one-step truncation.

## 4. Budgets (measured; `resources_cpu.json`, CPU XLA, batch 32, T = 161, per_step)

| Arm | Params (recurrent) | Persistent scalars / sequence | Credit / tape | Compiled temp (CPU) | Step (CPU) |
|---|---|---|---|---|---|
| transport U20 online (custom VJP) | 50,974 (20) | 800 | 240 credit, no tape | 82.9 MiB | 22.4 ms |
| transport U20 online, streaming | 50,974 (20) | 800 | 240 credit, no tape | **8.5 MiB** | 28.9 ms |
| transport U20 full (BPTT) | 50,974 (20) | 560 | tape 77,760 | 120.0 MiB | 29.1 ms |
| native / αP S5 64/64/2 full | 50,122 (26,624) | 128 / 256 | BPTT activations | 65.3 / 72.9 MiB | 7.7 / 8.2 ms |
| native / αP S5 64/64/2 spatial | 50,122 | 128 / 256 | none (in principle) | 57.4 / 62.4 MiB | 6.7 / 7.1 ms |
| transport U12 online / full | 38,294 (12) | 480 / 336 | 144 / tape 46,656 | 56.5 / 78.8 MiB | 15.1 / 20.2 ms |
| native S5 64/64/1 full | 37,482 | 64 | BPTT | 44.9 MiB | 5.0 ms |

Length scaling of compiled temp (transport U20 vs S5 64/64/2 BPTT):

| T | streaming online | custom-VJP online | transport BPTT | S5 BPTT |
|---|---|---|---|---|
| 161 | 8.5 MiB | 82.9 MiB | 120 MiB | 65 MiB |
| 322 | 10.8 MiB | 166 MiB | 240 MiB | 133 MiB |
| 644 | 15.5 MiB | 332 MiB | 480 MiB | 268 MiB |

The small growth of the streaming row is the projected input (B·T·U·2), which is precomputed.

Accounting rules:

- **Input storage:** the MFCC batch (B × 161 × 20) is held by every arm. The streaming rule also stores the projected (X, Y), which could be computed per tick.
- **Output storage:** the per-step logits (B × T × 10) are stored by every arm except the streaming one.
- **Optimizer state:** AdamW with 2 moments per parameter, identical within ±1.7%.
- **Activation replay:** none in any arm (no rematerialisation is configured).
- **What the measurements are:** compiled temp is XLA's buffer assignment on CPU, not process RSS. GPU peak memory is measured by the gate.

Three consequences:

1. **Parameter matching does not match recurrent capacity.** Matching parameters puts the transport budget almost entirely into its readout (24U features into Dense 64): 20 recurrent parameters against 26,624.
2. **Parameter matching and state matching are incompatible.** The parameter-matched transport bank has 3–6× the persistent recurrent state of the S5 net. A state-matched S5 (about 400 complex modes) would have about twice the parameters. Both pairings must be reported as separate comparisons.
3. **The memory advantage needs the streaming implementation.** The custom-VJP training path stores responses and readout activations. The S5 spatial arm is a stop-gradient surrogate that also stores activations, so S5-spatial versus streaming-transport memory may only be compared on logical storage, or after an S5 streaming implementation exists.

## 5. Restrictions and unresolved issues

1. **Input map (our choice, needs your sign-off).** Each line gets a fixed Gaussian
   2×20 projection of the standardised MFCC frame, normalised to unit length.
   - This is exactly the sensory domain of the validated tasks.
   - It discards per-line magnitude (loudness is only visible through direction).
   - The reaching-style unit-disc map keeps magnitude but needs a scale constant; it is not implemented.
2. **Clock.** The native clock (one cell per 10 ms frame at c = 1) gives each line a
   memory span of 120–380 ms (182 ms neutral), shorter than most words. The
   reaching study slowed the clock by a fixed dt/τ. We did **not** adopt that,
   because it would alter the architecture for benchmark performance. A slowed
   clock would be a separate, registered variant.
3. **The launch angle χ** comes from the first frame, which on Speech Commands is
   usually leading silence. This is unchanged from the original.
4. **Scope of exactness.** Exactness holds for θ of independent lines with fixed
   inputs and a memoryless per-step readout (LayerNorm per frame, dropout
   mask shared across time).
   - The learned projections, stacked transport layers and learned clocks were not attempted.
   - The custom VJP returns zero input cotangents by construction, and the runner refuses any configuration in which they would matter.
5. **Streaming under pooled_features.** The streaming rule implements per_step only. Under pooled_features the
   cotangent of the pooled LayerNorm/Dense features is known only at the end. An exact stream
   needs a 64 × U accumulator, which is not implemented. The custom VJP is exact for
   every objective.
6. **Float32.** θ gradients agree with BPTT to 2e-5 relative, from accumulation over
   161 ticks. A float32 run of the online and full rules will therefore diverge slowly
   in trajectory despite identical mathematics.
7. **Equal compute.** The transport scan is sequential (a 12-cell stencil per tick).
   On CPU it is 3–4× slower per step than S5 64/64/2. S5 uses a parallel scan.
   Given its inputs, the transport field update is linear, so an associative-scan
   implementation would be legitimate, but it is not written. Equal-compute
   endpoints must use the GPU timings from the gate.
8. **No structured S5 forward-sensitivity baseline yet.** Exact forward differentiation for a one-layer S5 with a fixed
   encoder (diagonal: per-mode Λ, step and B sensitivities, O(P·H) per sequence) is feasible but not written.
   The existing dense RTRL in `s5/online` is exact but only usable for validation.

## 6. Proposed GPU gate and minimal jobs

The existing gate (`cluster_s5_online_gate.sh`) is extended, not duplicated. Its GATE
now also requires:

- `pytest-transport-x64` and `pytest-transport-x32`, including the real-batch test;
- `transport-validate-x64` and `transport-validate-x32`;
- six transport integration steps (U = 12 and 20 × full, online, current).

It also records `transport-resources`. The oracle parity is a laptop check, because the C++ sources are not on the cluster. Its
results are committed in `docs/evidence/transport/cpu/`.

Minimal first training job, after the gate passes. One seed, the controlled protocol (speaker-disjoint, LayerNorm, per_step,
AdamW 1e-3 / wd 1e-4 (θ excluded), batch 32, cosine over 300 epochs, patience 20, best validation). 7 GPUs:

```
ARMS="transport:online:20 transport:full:20 transport:current:20 \
      native_s5:full native_s5:spatial alpha_p_s5:full alpha_p_s5:spatial"
```

- `transport:online:20` vs `transport:full:20`: same model, initialisation and projection. Learning algorithm only; equal-update results should coincide up to float32 drift, so the difference is cost.
- `transport:current:20`: whether historical steering credit matters on Speech Commands.
- S5 64/64/2 arms: parameter-matched (±1.7%) architecture comparison, not a learning-rule comparison.

Second tier, only after the first job:

- the single-layer pair `transport:{online,full}:12` against `native_s5` 64/64/1 (`N_LAYERS=1`);
- more seeds;
- the structured S5 forward-sensitivity baseline.

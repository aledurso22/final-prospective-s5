# Raw-waveform Speech Commands: alpha-P-S5 pilot (group `raw-pilot`)

Status: implemented and validated on CPU; GPU chain prepared, **not submitted**.
(Recovered on 2026-12-03: the original local commit f8173fa was lost before it was pushed. This commit replays the identical file writes and edits from the session record onto a6f65d4. Every CPU validation below was repeated on the recovered tree: the gradient, memory and MFCC-parity numbers are identical to the original run; only wall-clock step times differ.)
The test split is never decoded (the raw cache has no test array).

## 1. Question

Does spatial-only training of Rawat's alpha-P-S5 genuinely struggle on raw
16 kHz audio, where temporal credit should matter more than on MFCC frames?

What Rawat et al. (arXiv 2609.04134v2) report:
- alpha-P-S5 on raw audio **only with full BPTT**: Table 2, residual width 64, two layers, 48.9k parameters, 95.55 ± 0.39 (test, five seeds).
- **No spatial-only S5 or alpha-P-S5 result** on raw audio or MFCC.
- The often-quoted 67.76 ± 7.19 is the two-layer prospective **RQF** with spatial-only training (Table 1b), not S5.
- The paper pairs each rule with a different objective: full BPTT uses cross entropy of head(mean_t features); spatial-only uses the per-step cross entropy.

On our MFCC data the gap was 1.2 points (g0: spatial 0.936 vs full 0.948, one seed).

## 2. Configurations (all else identical)

alpha-P-S5, width/state 64, two layers, conjugate-symmetric, eight HiPPO blocks, ZOH, half-GLU, causal LayerNorm blocks and final LayerNorm, readout 64 → 256 → 10 GELU with dropout 0.1. **48,906 parameters, identical trees** (and, within a seed, identical initial values and batch order).

| arm | rule | objective | gradient implementation (training) |
|---|---|---|---|
| `raw-alpha_p_s5-full-L2-per_step` | full BPTT | per-step: mean_t CE(head(f_t)) | reverse mode, parallel scan (accelerated) |
| `raw-alpha_p_s5-spatial-L2-per_step` | spatial-only (official TBPTT(1)) | per-step | reverse mode, parallel scan + stop-gradient surrogate (accelerated) |
| `raw-alpha_p_s5-full-L2-pooled` | full BPTT | Rawat's pooled: CE(head(mean_t f_t)) | reverse mode, parallel scan (accelerated) |
| `raw-alpha_p_s5-spatial-L2-pooled` | spatial-only | the identical pooled objective | reverse mode (accelerated) |
| profiled only: `raw-alpha_p_s5-spatial-L2-per_step-streaming` | spatial-only | per-step | **genuinely streaming** engine (s5/streaming_training.py) |

Protocol (unchanged from the MFCC campaign): speaker-disjoint split (official lists; 30,769 / 3,703 train / val), AdamW 1e-3, weight decay 1e-4 on all parameters, batch 32, global-norm clip 1.0, label smoothing 0.1, cosine to 1e-6 over 300 epochs, early stopping after 20 epochs without validation improvement, best-validation checkpoint, float32 with matmul precision "highest". Seeds 0, then 1 and 2.

**Accelerated vs streaming.** The four arms train with the fastest validated implementation of their rule, which is reverse mode over the parallel associative scan: its memory grows with T. For spatial/per_step the same gradient is also computed by the genuinely streaming engine (no time-indexed buffer). The streaming engine's costs are measured in profiling and reported separately; they are the costs an online learner would pay. The accelerated costs are what the pilot's training actually paid.

Declared differences from Rawat's raw-audio setup:
- causal LayerNorm instead of BatchNorm (our controlled protocol; BatchNorm is not causal);
- speaker-disjoint split instead of a stratified 70/15/15 split;
- validation accuracy only (Rawat reports test).

## 3. Data (`dataloaders/speech_commands_raw.py`, `experiments/raw_audio/prepare_cache.py`)

- 16,000 samples × 1 per clip, `speech_commands10._decode_wav` (int16/32768), zero-padded at the end / truncated exactly as the MFCC front end.
- **Same files as the MFCC cache**: the train/val/test file-list digests are required to be equal (checked).
- Standardization: one mean and one std over all 492,304,000 training samples (local cache: mean −3.76e-5, std 0.0846).
- Only train and val are decoded and written (1.97 GB + 0.24 GB float32). The test file list is enumerated for its digest only; the test WAVs are never opened (the test fixture makes them undecodable).
- Training statistics of the first 256 cached rows: mean 0.007, std 0.92, max |x| 11.8.

## 4. Pre-training validation at T = 16000 (CPU, `docs/evidence/raw_audio/cpu/`)

`experiments/raw_audio/pilot_check.py`, two real training sequences, the runner's own modules at production size. The tolerances come from the existing suites (equal implementations: 1e-10 float64, 3e-3 float32; finite differences 1e-6). None was changed. All checks pass.

| check (max over leaves of max\|Δ\|/max\|ref\|) | float64 | float32 |
|---|---|---|
| parallel vs sequential scan, full/per_step | 5.2e-14 | 2.1e-5 |
| parallel vs sequential scan, full/pooled | 7.6e-14 | 5.3e-5 |
| parallel vs sequential scan, spatial/per_step | 4.8e-14 | 2.1e-5 |
| parallel vs sequential scan, spatial/pooled | 4.8e-14 | 2.1e-5 |
| streaming engine vs reverse, spatial/per_step | 4.9e-14 | 5.4e-5 |
| one production layer vs the validated sequential reference (full / spatial grads) | 5.8e-14 / 1.1e-14 | 9.6e-6 / 3.6e-6 |
| central finite differences, full/per_step (2 directions) | 5.1e-11, 3.7e-9 | — |
| central finite differences, full/pooled (2 directions) | 3.7e-10, 8.6e-10 | — |
| float32 gradient vs float64 (same params/data), worst config | — | 1.0e-4 (full/pooled) |

The spatial gradient differs from the full gradient by 62 % (per-step) and 76 % (pooled), relative to the full gradient's norm, so it is a genuine truncation.

The MFCC path is unchanged bit for bit: integration loss, gradient norm and compiled temp memory equal those of a6f65d4 for alpha_p_s5:full, alpha_p_s5:spatial, transport:online:20 and tss:rtrl:177. Suites (gate files plus the new `tests/test_raw_audio_pilot.py` and `tests/test_study_campaign.py`): float32 181 passed, 19 skipped, 0 failed. Float64 184 passed, 3 failed.

**Pre-existing float64 failures (not introduced by the pilot, no effect on the gate).** Three tests fail under `JAX_ENABLE_X64=1`, identically at a6f65d4:
- `tests/test_transport_training.py::test_tss_trains_and_clips_log_tau[rtrl]` and `[spatial]`;
- `tests/test_study_campaign.py::test_summary_from_a_real_runner_group`.

They fail with `lax.concatenate requires arguments to have the same dtypes, got complex64, complex128` (raised in `s5/rawat_s5.py:222` `diagonal_scan_drive`, reached from the TSS memory at `s5/tss/model.py:60`; neither file is touched by the pilot; cause: `np.ones` without a dtype is float64 under x64, so float32 coefficients met a complex64 drive as complex128; fixed after 3430e47, with float32 bit-identical and all float64 suites passing; see docs/RAW_AUDIO_CAMPAIGN.md §7). The GPU gate is unaffected:
- its float64 step (`pytest-x64`) runs only the exactness set (`test_online_gradients`, `test_transport_core`, `test_transport_clock_scale`, `test_structured`, `test_streaming_training`), which passes: 132 passed, 12 skipped;
- `test_transport_training.py` runs in the gate in float32 only, where it passes;
- `test_study_campaign.py` is not part of the gate.

No tolerance was changed.

CPU smoke test (2 batches/epoch, real raw cache) of all four arms passes `smoke_check`: N/2N/3N updates, finite metrics, checkpoints, and a resumed run identical to the uninterrupted one.

## 5. Memory and sequence-length-dependent buffers

XLA plan of the runner's compiled training step, batch 32, **CPU backend** (the gate repeats this on the GPU):

| implementation | temp T=161 | T=1600 | T=16000 | growth per step per sequence |
|---|---|---|---|---|
| full / per_step (reverse) | 72 MiB | 734 MiB | 7.35 GB | 15.0 kB |
| full / pooled (reverse) | 58 MiB | 601 MiB | 6.02 GB | 12.3 kB |
| spatial / per_step (reverse) | 61 MiB | 610 MiB | 6.10 GB | 12.5 kB |
| spatial / pooled (reverse) | 48 MiB | 477 MiB | 4.77 GB | 9.8 kB |
| spatial / per_step (streaming) | 7.1 MiB | 7.2 MiB | 9.0 MiB | 4 B |

Sequence-length-dependent buffers, per sequence and layer, in reverse mode (`pilot_check` section data):
- the materialised **delayed-input copy** of the two-tap law, x_{k−1}: T × 64;
- the A_bar broadcast that the associative scan consumes: T × 32 complex;
- the drive and the states: T × 32 complex each;
- the LayerNorm, C h + D u and GLU outputs.
- The spatial rule additionally rebuilds A sg(h_{k−1}) + drive.
- The per-step readout keeps T × (64 + 256 + 256 + 10) activations; the pooled readout keeps T × 128 and then a mean.

Measured, the growth is 2.4–3.8 k reals per step per sequence. The streaming engine keeps only x_{k−1} (64 reals per layer) as its input buffer. Its only T-dependent memory is one transposed copy of the input (1 real per step per sequence, 2 MB per batch).

On a 24 GB RTX 4090, ≤ 7.4 GB per arm (one arm per GPU) fits; the GPU plan and process peak are measured by the gate and profile.

## 6. Runtime

CPU (this laptop, batch 32, T = 16000), steady step time:

| implementation | full/per_step | full/pooled | spatial/per_step | spatial/pooled | spatial/per_step streaming |
|---|---|---|---|---|---|
| step time | 1.30 s | 1.18 s | 0.97 s | 0.82 s | 4.04 s |

GPU time is not yet measured. Scaling the g0 MFCC GPU epoch times by 16000/161 suggests about 4 minutes per epoch in reverse mode and about 50 minutes per epoch for the streaming engine. The profile stage measures it (50 timed steps per implementation).

## 7. Execution (pgi15-gpu13; not submitted)

    bash slurm/submit_group.sh <full sha> raw-pilot 0

The stages run in order, each `afterok` on the previous one:
1. `raw_cache.sbatch`: builds or verifies `/Local/durso/s5-caches/sc10_raw_speaker_disjoint` from `/Local/datasets/GSC` (read only), train + val, with the same files as the MFCC cache.
2. Gate with `GATE_RAW=1`: the full gate plus raw-dataset, pilot_check x32/x64 **on the GPU** at T = 16000 (gradients, memory plans, step times), and integration of the four arms and the streaming variant.
3. Smoke test of the four arms.
4. Profiling of the four arms plus the streaming engine.
5. Training, seed 0.

The training job refuses unless the gate's raw-audio steps passed.

Seeds 1 and 2, after reviewing seed 0 (the node has four GPUs, so one seed at a time):

    sbatch slurm/train.sbatch <full sha> raw-pilot 1
    sbatch slurm/train.sbatch <full sha> raw-pilot 2

Resubmitting the same command resumes a seed after the 24 h limit.

## 8. Analysis

    python -m experiments.raw_audio.paired --out paired.json \
        RUNS/train-raw-pilot-seed0 RUNS/train-raw-pilot-seed1 RUNS/train-raw-pilot-seed2

Paired by seed (same initial parameters, batch order and data within a seed), in percentage points of validation accuracy:
- spatial − full under each objective (the temporal-credit effect);
- pooled − per_step under each rule (the objective effect);
- their interaction;
- Rawat's published pairing, spatial/per_step − full/pooled.

For each: per-seed values, mean and sd. 5 pp is the reference magnitude for a meaningful effect, not a pass/fail threshold. No significance test is claimed from three seeds. Per-arm curves, eval-mode training accuracy and costs come from the run records.

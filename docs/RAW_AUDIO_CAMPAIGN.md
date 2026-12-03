# Raw-waveform campaign: TSS and transport under pooled supervision (preparation)

Status: **proposal + validated gradient machinery; nothing submitted.** The transport adaptation (§3) is a proposal awaiting approval; no transport architecture has been changed. The test split is never read.

Context: the raw-audio αP-S5 pilot (`docs/RAW_AUDIO_PILOT.md`) shows temporal-credit gaps of 35.29 pp under per-step and 8.89 pp under pooled supervision (seed 0; spatial − full). Pooled supervision gives the strongest αP-S5 results and is the priority objective here.

## 1. Arms

| family | exact historical credit | truncated / control | conventional |
|---|---|---|---|
| TSS, 218 cells, raw sample (n_in = 1), 48,922 params | prospective RTRL (`rtrl`) | spatial-only (`spatial`: one-frame credit) | — |
| transport, 20 lines (adapted input, §3) | online (exact, w register) | current-write-only (`current`) | full BPTT (`full`) of the identical network |

All under Rawat's pooled objective: CE(head(mean_t proj(LN(f_t)))).

## 2. Exact online gradient of the pooled objective (`s5/pooled_online.py`)

The pooled loss depends on the time average zbar = (1/T) Σ_t z_t, z_t = LN(f_t) K + c. Its cotangent g = ∂L/∂zbar is known only at the end of the sequence, so the per-step streams' frame-by-frame contraction is impossible. The stream instead carries, for every recurrent parameter p, the Jacobian of zbar:

    J_p = (1/T) Σ_t (∂z_t/∂f_t)(∂f_t/∂p)        (D = 64 reals per parameter)

and contracts once at the end: ∂L/∂p = ⟨J_p, g⟩.
- ∂z/∂f is LayerNorm's Jacobian followed by K, in closed form: (Ks_j − mean_i Ks_i − x̂_j (x̂ᵀKs)/F)/σ with Ks = diag(scale) K.
- ∂f_t/∂p is the rule's own forward credit, unchanged:
  - transport online: b·w (historical register);
  - transport current: the current-write-only response;
  - TSS rtrl: per-cell structured sensitivities;
  - TSS spatial: the one-frame sensitivities.
  Each tangent is supported on one line (24 features) or one cell (2 features), so the per-frame cost is O(F·D), the same as the forward projection.
- Readout gradients need only time sums: mean_t x̂_t (F reals) and mean_t z_t (D reals); mlp_in and mlp_out are differentiated at the end.

The learning rules are unchanged: the same credit signals, contracted with the exact cotangent of the pooled loss.

**Additional storage** over the per-step stream, per sequence, none of it indexed by time:

| arm | per-step stream | pooled additions | total |
|---|---|---|---|
| TSS 218, rtrl | 1,744 | 55,808 Jacobian + 436 + 64 = 56,308 | 58,052 reals (227 KB float32) |
| transport U20, online | 800 | 1,280 Jacobian + 480 + 64 = 1,824 | 2,624 reals |

The Jacobian term is D × (number of recurrent parameters). It cannot be smaller in general: g is unknown until the end, and any of its D directions can occur.

## 3. Transport on raw waveforms: limitations and the proposed minimal adaptation

> **Correction (2026-12-03), superseding the clock choice below.** The MFCC cache uses a 100-sample hop at 16 kHz, so its frames run at **160 frames/s**, not 100. The MFCC column and the β = 1/320 derivation below used 100 Hz. Nominal physical-time matching gives β = 1/200. β is re-derived from impulse horizons measured under one consistent definition before it is fixed; see the transport-adaptation section added with the front end.

Measured with `experiments/raw_audio/transport_diagnostic.py` (200 training clips):

| | MFCC frames, β = 1/2 | raw, β = 1 | raw, β = 1/320 |
|---|---|---|---|
| tick rate | 100 Hz | 16 kHz | 16 kHz |
| impulse horizon 90 / 99 % | 310 / 390 ms | 1.0 / 1.2 ms | 319 / 398 ms |
| gain at 4 / 16 / 64 / 250 / 1000 Hz (re 1 Hz) | .86 / .14 / — | flat up to 1 kHz | .81 / .12 / .028 / .007 / .002 |

| projected radius under the disc map | MFCC | raw sample | prototype envelope front end |
|---|---|---|---|
| median | 0.18 | 0.0033 | 0.24 |
| 99.9th percentile | 0.81 | 0.74 | 0.88 |
| clock modulation at the median | ±9.5 % | ±0.17 % | ±12 % |
| smallest first-frame radius | 0.0044 | 7e-6 | 0.11 |

Three limitations, and what each requires:
1. **Horizon.** At 16 kHz the line holds about 1 ms. The existing fixed clock multiplier β = 1/320 (= the g5-selected 1/2 × 100/16000) restores the MFCC horizon in physical time; the measured horizon matches within 3 %.
2. **Bandwidth.** At that clock the line passes only envelope frequencies (−43 dB at 250 Hz). Fed the waveform it would average speech to nothing. A **rectifying envelope stage before the lines is necessary**; no clock setting avoids it.
3. **Radius and scalar input.** A scalar sample maps every line onto one fixed axis, the radius median is 0.0033, and steering is inert (±0.17 % clock modulation). The envelope stage gives 20 channels, so the disc geometry is genuinely two-dimensional, with a median radius of 0.24.

**Proposed adaptation (awaiting approval):** a fixed, causal, per-sample acoustic front end shared by all three transport arms. The lines and learning rules are unchanged.
- 20 band-pass biquads, mel-spaced 100 Hz–7 kHz, then full-wave rectification, a one-pole low-pass (τ = 10 ms) and log(· + 1e-3).
- Per-band standardisation with training-split statistics; output at every sample (T = 16,000, n_in = 20).
- Then the unchanged transport block: fixed disc projection (training-max scale), 20 lines, β = 1/320 on every line, the same readout.
- **Parameters:** 0 trainable. 160 fixed constants (filter coefficients and standardisation).
- **Gradients:** none into the front end. The lines' inputs carry no parameters, which is exactly the condition of the validated identity ∂R/∂θ = b·w, so online, current and full keep their definitions.
- **Compute:** about 320 flops per sample (the 20 lines cost about 14k). State: 60 reals per sequence, no time-indexed buffer when streamed.
- **Precision (measured, prototype + β = 1/320, two real clips, T = 16,000):** online stream vs custom VJP 4.6e-6 and vs full BPTT 3.4e-5 in float32; float32 vs float64 steering 1e-6; steering gradient norm 0.078.

Not proposed: a learned front end. Its gradient would need credit through the lines into their inputs, which the validated rules do not provide, so it would change the learning mechanism.

## 4. Validation at T = 16000 (`experiments/raw_audio/campaign_check.py`)

Two real training sequences, production sizes, CPU. Tolerances are the existing suites': 1e-10 float64 and 3e-3 float32 for equal implementations, 1e-6 for finite differences.

| check | float64 | float32 |
|---|---|---|
| TSS rtrl/pooled: stream vs reverse | 2.8e-14 | 3.2e-6 |
| TSS spatial/pooled: stream vs reverse | 8.2e-15 | 3.7e-6 |
| TSS rtrl/per_step: stream vs reverse | 7.2e-15 | 4.3e-6 |
| TSS parallel vs sequential scan (three configurations) | ≤ 2.5e-14 | ≤ 4.6e-6 |
| TSS rtrl finite differences, pooled / per_step | 5.7e-9, 6.6e-10 / 4.3e-10, 1.7e-9 | — |
| TSS float32 vs float64 (reverse / stream) | — | ≤ 8.8e-6 / ≤ 1.1e-5 |
| TSS spatial differs from rtrl | 0.80 | 0.80 |
| transport online/pooled: stream vs custom VJP | 8.1e-15 | 3.5e-6 |
| transport online/pooled: stream vs full BPTT | 2.1e-12 | 2.1e-3 (BPTT's float32 rounding: full BPTT vs float64 is 2.05e-3; the stream is 3.6e-6) |
| transport current/pooled: stream vs custom VJP | 8.1e-15 | 5.6e-6 |
| transport full/pooled: finite differences | 2.0e-9, 1.1e-8 | — |

The transport rows use the current scalar disc map as an algorithm check of the pooled streams, not a training configuration.

The float32 full-BPTT transport gradient at T = 16,000 on the scalar map (2.05e-3 from float64) is within the 3e-3 tolerance but close to it; with the front end and β = 1/320 it is 3.3e-5.

Pre-existing float64 failure, now located: `s5/rawat_s5.py::diagonal_scan_drive` forms `a_bar * np.ones((L, P))`. Under x64, `np.ones` is float64, so float32 parameters give complex128 coefficients against a complex64 drive. It fires only when float32 parameters meet float64 mode. The campaign check initialises at the run precision. The shared kernel is unchanged.

## 5. Memory and runtime

XLA plan of the runner's compiled training step on the CPU backend, raw input (n_in = 1), measured with `campaign_check.py` (`docs/evidence/raw_audio/campaign/`; transport on the scalar map, so the front end's cost is not included):

| implementation (batch 32) | temp T=161 | T=1600 | T=16000 | growth B/step/seq | CPU step s, T=16000 |
|---|---|---|---|---|---|
| tss/rtrl/pooled_features/reverse | 78.8 MiB | 848.8 MiB | 8.32 GiB | 17449 | 1.02 |
| tss/spatial/pooled_features/reverse | 60.0 MiB | 597.1 MiB | 5.83 GiB | 12228 | 0.58 |
| tss/rtrl/pooled_features/streaming | 14.1 MiB | 14.3 MiB | 16.1 MiB | 4 | 22.49 |
| tss/spatial/pooled_features/streaming | 17.3 MiB | 17.4 MiB | 19.2 MiB | 4 | 22.72 |
| tss/rtrl/per_step/streaming | 6.2 MiB | 6.4 MiB | 9.7 MiB | 8 | 2.20 |
| transport/full/pooled_features/reverse | 103.0 MiB | 1.00 GiB | 10.00 GiB | 20972 | 3.04 |
| transport/online/pooled_features/reverse | 66.1 MiB | 656.8 MiB | 6.41 GiB | 13452 | 2.27 |
| transport/online/pooled_features/streaming | 1.0 MiB | 1.1 MiB | 4.1 MiB | 7 | 2.74 |
| transport/current/pooled_features/streaming | 0.7 MiB | 0.9 MiB | 4.1 MiB | 7 | 2.81 |

- **Streaming implementations hold no time-indexed buffer.** Their growth of 4–8 B per step per sequence is the input itself. The transport pooled stream projects each frame inside the sweep: an earlier version that projected the whole sequence first grew by 480 B per step per sequence.
- The pooled TSS stream is about 10× slower per CPU step than the per-step stream: per frame it updates 55,808 Jacobian accumulators, against 1,744 sensitivities. On the GPU this work is parallel over the batch; the gate and profile measure it.
- **Proposed training implementations (fastest validated, as in the pilot):**
  - TSS rtrl and spatial: reverse mode over the parallel scan (8.3 / 5.8 GiB).
  - transport online and current: their custom VJP (6.4 GiB).
  - transport full: BPTT (10.0 GiB).
  - The genuinely streaming pooled engines are profiled separately for the online cost claims.
- Each arm fits a 24 GB GPU on its own; the front-end inputs add 41 MB per batch when computed on the fly.
- The runtime file for the full set predates the per-tick projection; its two transport streaming rows are replaced by the later measurement in `campaign_check_x32.json`.

## 6. Four-GPU groups (to be fixed after §3 is approved)

Pooled objective, one seed per group, one arm per GPU:
- `raw-c1`: transport online, transport full, transport current, TSS rtrl.
- `raw-c2`: TSS spatial (+ optional per-step anchors).

Seeds 0, then 1 and 2.

## 7. Gate and submission

- Gate section `rawcampaign` (`bin/run_experiments/study_gate.sh`; requested for `raw-c*` groups by `slurm/submit_group.sh`):
  - `campaign_check` x32 (gradients, memory, runtime) and x64 (gradients), on the GPU;
  - integration of `RAW_CAMPAIGN_ARMS` (TSS rtrl/spatial pooled, reverse and streaming).
- `tests/test_pooled_online.py` joins the exactness set (float64 and float32).
- Training of `raw:tss:*` / `raw:transport:*` arms refuses without PASS `raw-campaign-check-x32/x64`.
- Steps are reused across commits only under `docs/VALIDATION_PIPELINE.md`. This commit changes kernels (`s5/pooled_online.py`, `s5/streaming_training.py`, the runner's model and step functions), so its first gate is full.

Float64 note: `tests/test_raw_audio_pilot.py` now integrates a raw TSS arm through the runner. Under `JAX_ENABLE_X64=1` this hits the pre-existing `diagonal_scan_drive` dtype promotion (§4), like the two older TSS tests. The file is gated in float32 only, where it passes. **Fixed in the following commit**: `diagonal_scan_drive` now builds its ones in `a_bar`'s real precision. With it, all suites pass in float64 (226 passed). Float32 is bit-identical: loss, gradient norm and temp bytes of eight MFCC and raw arms, and every T = 16000 float32 campaign gradient number.

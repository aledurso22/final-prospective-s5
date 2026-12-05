# Raw-waveform campaign: TSS and transport under pooled supervision

Status: **raw-c1 launched by the user at c8cab1f (2026-12-04).** The fixed causal front end (§3.2) and the conventional two-payload comparator (§3.4) were approved on 2026-12-03. The comparator's exact streaming differentiation (§3.5) was added afterwards for raw-c2 and does not change raw-c1. The transport recurrence and its learning rules are unchanged. The test split is never read.

Context: the raw-audio αP-S5 pilot (`docs/RAW_AUDIO_PILOT.md`) shows temporal-credit gaps of 35.29 pp under per-step and 8.89 pp under pooled supervision (seed 0; spatial − full). Pooled supervision gives the strongest αP-S5 results and is the priority objective here.

## 1. Arms

All under Rawat's pooled objective, CE(head(mean_t proj(LN(f_t)))). "fe" = the fixed front end envelope20 (§3.2, 0 trainable parameters).

| family | input | params | exact historical credit | truncated control | other |
|---|---|---|---|---|---|
| TSS, 218 cells | raw sample (n_in = 1) | 48,922 | prospective RTRL (`rtrl`) | spatial-only (`spatial`) | — |
| TSS, 170 cells | fe (n_in = 20), MFCC physical time scales (§3.6) | 48,854 | `rtrl` | `spatial` | — |
| transport, 20 lines, β = 1/200 | fe | 50,974 | exact online (`online`, w register) | current-write-only (`current`) | full BPTT (`full`): exactness control |
| conventional two-payload transport, 20 lines, β = 1/200 | fe | 50,974 | full BPTT | — | representation comparator (§3.4) |
| αP-S5 64/64/2 | fe | 50,122 | full BPTT | `spatial` | separates front-end from learning-rule benefit (compare the raw-pilot pooled arms) |

TSS on fe uses 170 cells to stay matched (each cell now reads 20 inputs). αP-S5 on fe has 50,122 parameters (+2.5 % over the raw pilot's 48,906: the encoder is 20 → 64).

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
| transport U20, online (fe) | 800 | 1,280 Jacobian + 480 + 64 = 1,824 | 2,624 reals |
| TSS 170, rtrl (fe) | 7,820 | 456,960 Jacobian + 340 + 64 = 457,364 | 465,184 reals (1.8 MB float32) |

The Jacobian term is D × (number of recurrent parameters). It cannot be smaller in general: g is unknown until the end, and any of its D directions can occur. Behind the front end every TSS cell has 20 input weights, so TSS-170's Jacobian is 8× TSS-218's on the raw sample.

With the front end the streams run it per tick inside the sweep (`s5/pooled_online.py`, `frontend=`): 60 state reals, no (T, 20) buffer.

## 3. Transport on raw waveforms: limitations and the adopted adaptation

### 3.1 Limitations (measured before the adaptation)

> **Correction (2026-12-03).** The MFCC cache uses a 100-sample hop at 16 kHz, so its frames run at **160 frames/s**, not 100. The MFCC column and the β = 1/320 below used 100 Hz; they are kept as measured. The adopted clock is β = 1/200, verified in §3.3.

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

### 3.2 Adopted: the fixed causal front end `envelope20` (`s5/acoustic_frontend.py`)

Approved 2026-12-03 and shared by every front-end arm (transport, TSS-170, αP-S5). The lines and the learning rules are unchanged.
- Per sample: 20 RBJ band-pass biquads (transposed direct form II), mel-spaced 100 Hz–7 kHz, 0 dB peak; full-wave rectification; one-pole low-pass (τ = 10 ms); log(· + 1e-3); per-band standardisation.
- Standardisation statistics: every sample of the **training split**, float64 accumulation, computed by the runner at start-up and recorded in the run metadata (`frontend`). Validation and test never enter them.
- Output at every sample: T = 16,000, n_in = 20. Then the unchanged learner (transport: fixed disc projection with training-max scale, 20 lines).
- **Parameters:** 0 trainable; 141 fixed constants (100 filter coefficients, k, 20 means, 20 stds).
- **Gradients:** none into the front end (`stop_gradient`). For transport the lines' inputs carry no parameters, which is exactly the condition of the validated identity ∂R/∂θ = b·w, so online, current and full keep their definitions.
- **Compute:** 320 flops per sample. **Streaming state:** 60 reals per sequence (z1, z2, envelope per band).
- One per-sample function (`step`) defines it. The accelerated path scans it over the whole clip before the learner; the streaming engines call it tick by tick. Both execute the same arithmetic (equal within the float tolerance; `tests/test_raw_campaign.py`).
- Checked against `scipy.signal.lfilter`: 1.6e-14 (float64), 8.8e-6 (float32); causal (perturbing sample t leaves outputs before t unchanged).
- Not adopted: a learned front end. Its gradient would need credit through the lines into their inputs, which the validated rules do not provide.

### 3.3 Clock: β = 1/200, verified

Nominal physical-time matching: the g5-selected β = 1/2 at 160 MFCC frames/s is 1/2 × 160/16000 = 1/200 per raw sample. Verified with one impulse definition for both inputs: `transport_diagnostic.py --horizons`, replicating the g5 operating-regime analysis (unit impulse on the projected input at the operating point of real training clips; lags at which 90 % / 99 % of the response energy has arrived; mean lag), 64 training rows, θ at initialisation:

| | MFCC, β = 1/2, 160 frames/s | front end, β = 1/200, 16 kHz | difference |
|---|---|---|---|
| lag90 | 193.75 ms | 200.6 ms | +3.5 % |
| lag99 | 243.75 ms | 261.4 ms | +7 % |
| mean lag | 95.1 ms | 96.1 ms | +1.1 % |
| per-line lag90 range | 193.75–200 ms | 193.75–220.4 ms | |

No sweep. β = 1/200 is fixed on every line (`experiments/transport/arms.py::RAW_TRANSPORT_BETA`; evidence `docs/evidence/raw_audio/campaign/horizons.json`).

### 3.4 The conventional two-payload comparator (`s5/transport/line.py::conventional_step`)

Full BPTT on the polarized lines is an exactness control (it must equal exact online), not a representation comparator. The comparator keeps everything except polarisation:
- The two sensor payloads (p_x, p_y) are transported as two plain fields through the identical 12-cell scheme, with the same clock c(θ, X, Y), inflow rule and β.
- Equivalently: the polarized step with the orientation fixed at φ = 0 (a = (1, 0), b = (0, 1)) and **without** the steering-sensitivity coupling am/K of the second register. θ then acts only through the clock.
- Same 24 features per line, same readout, same 50,974 parameters. Trained with full BPTT (autodiff of `conventional_run`); it has no online rule.
- Checked: equal to the polarized forward at φ = 0 with the coupling removed (`tests/test_raw_campaign.py`); finite differences 1.8e-9 / 9.5e-10 at T = 16000; its steering gradient differs from the polarized full gradient by 0.81 (relative), so the representations are genuinely distinct.

### 3.5 Exact streaming differentiation of the conventional comparator (`conventional_tangent_step`)

Approved 2026-12-04 as a forward representation control. To compare it with the polarized learner independently of BPTT, the comparator also has an exact forward-mode rule, `conventional_online`.

- **The rule.** The comparator's update is linear in its field F (two payloads × 12 cells), with θ entering only through the clock coefficients (c, wa, wc). The tangent S = ∂F/∂θ obeys the same transport without inflow, plus a source from the field:

      F' = F + c·δ(F) + wa·ΔA(F) + wc·ΔC(F)
      S' = S + c·δ₀(S) + wa·ΔA₀(S) + wc·ΔC₀(S) + d·δ(F) + dwa·ΔA(F) + dwc·ΔC(F)

  Here d, dwa, dwc are the θ-derivatives `clock` already returns (also under β). The feature tangent is S itself.
- **The forward pass is untouched.** `conventional_step` is called unchanged, so it is bit-identical.
- **Accelerated training:** a custom VJP that contracts the cotangent with S at every frame. It gives the same gradient as BPTT, without a reverse pass in time.
- **Genuine streaming:** `pooled_online.transport_pooled_grad` with `representation = conventional`. It carries (F, S) and the pooled accumulators, with the front end computed per tick.
- **Checks:**
  - `tests/test_raw_campaign.py`: S equals `jax.jvp` line by line, with and without β; the custom VJP and the stream equal full BPTT; storage figures.
  - `campaign_check` at T = 16000, against the conventional full BPTT: custom VJP 7.4e-15 / 1.3e-6 and stream 1.0e-14 / 4.5e-6 (float64 / float32). float32 against float64: 8.7e-7 (custom VJP) and 4.8e-6 (stream).

**Persistent state per sequence of the streaming engines** (real scalars; none indexed by time; front end +60 for all):

| engine | lines | forward | credit | other | recurrent + credit | pooled accumulators | total | params |
|---|---|---|---|---|---|---|---|---|
| polarized exact online | 20 | 480 (h, l) | 240 (w) | 80 (payload, orientation) | **800** | 1,824 | 2,624 | 50,974 |
| polarized current-write-only | 20 | 480 | 0 | 80 | 560 | 1,824 | 2,384 | 50,974 |
| conventional exact online | 20 | 480 (two payloads) | 480 (S) | 40 (payload) | 1,000 | 1,824 | 2,824 | 50,974 |
| conventional exact online | 16 | 384 | 384 | 32 | **800** | 1,472 | 2,272 | 44,634 |
| conventional exact online | 18 | 432 | 432 | 36 | 900 | 1,648 | **2,548** | 47,804 |

The conventional line needs a full 24-real tangent. The polarized line's first sensitivity l = h_θ/K is already part of its forward features, so its credit register w needs only 12 reals.

The two budgets cannot both be matched at one line count:
- **U20** matches the parameters, with 25 % more recurrent state.
- **U16** matches the recurrent state (800 reals), with 12 % fewer parameters (44,634).

Total persistent storage of the conventional stream is 138 U + 64 reals. Polarized online U20 totals 2,624. U18 (2,548, −76) is the largest conventional size within that budget; U19 (2,686, +62) is marginally closer in absolute terms but exceeds it.

**Three comparisons, reported separately** (conventional = `conventional_online`, the exact forward-tangent rule, whose gradient equals its BPTT; against polarized exact online U20):

| comparison | matched quantity | conventional lines | conventional value | polarized online U20 | unmatched quantities |
|---|---|---|---|---|---|
| equal parameters | trainable parameters | 20 (raw-c2, trained) | 50,974 | 50,974 | recurrent + credit 1,000 vs 800; total 2,824 vs 2,624 |
| equal recurrent storage | recurrent + credit reals per sequence | 16 (later) | 800 | 800 | params 44,634; total 2,272 |
| equal total storage | recurrent + credit + pooled accumulators | 18 (later) | 2,548 | 2,624 | params 47,804; recurrent + credit 900 |

All three exclude the shared input-side buffers (front end 60, input sample 1 online / clip 16,000 held), which are identical for every transport arm.

### 3.6 TSS behind the front end keeps its MFCC physical time scales (raw-c2)

**raw-c1 result (seed 0, kept as the unadapted raw-waveform baseline):** TSS-218 on the bare sample reached 37.08 % (rtrl) and 30.03 % (spatial), against 92.65 % for TSS on MFCC and 93.98 % for αP-S5 on raw. Two causes, neither an implementation error (the same code reaches 92.65 % on MFCC; the C++ oracle and stream-vs-reverse checks pass):
1. **Structural.** One linear complex layer, LayerNorm and mean pooling: LN is odd, so the input-dependent part of the pooled vector is mean_t x̂_t, an odd first-order statistic of a zero-mean waveform. No energy or envelope feature can be formed before pooling. The front end (rectified log envelopes) removes this cause.
2. **Time scales.** TSS's initialisation and pole clip are per tick. At 16 kHz they give τ of 0.06–6.25 ms at init and at most 25 ms (the clip), against 6.25–625 ms and 2.5 s at 160 MFCC frames/s. Transport's clock had been matched to physical time (β = 1/200, §3.3); TSS had not.

**Correction (raw-c2, both TSS arms behind envelope20):** `--tss_time_scale 100` (`arms.RAW_TSS_TIME_SCALE` = 16000 / 160 samples per MFCC frame). The parameters keep their MFCC-frame meaning and one tick is 1/100 frame (`s5/tss/model.py::coefficients`):

    a_tick = exp(-log_tau) / 100,   A = exp(-a_tick (1 + i omega)),   B = (1 - A) / (1 + i omega)

- τ = 100 exp(log τ) samples: 6.25–625 ms at init, at most 2.52 s under the unchanged clip `LOG_TAU_BOUNDS` (both in physical time, as on MFCC).
- Rotation per tick = omega a_tick. omega is the dimensionless rotation per time constant, so it is NOT rescaled a second time: the physical rotation rate stays ±20 Hz at init (0.8 rad per MFCC frame).
- ZOH over one tick and the steady-state gain B / (1 − A) = W / (1 + i omega) are unchanged.
- Initialisation (the same draws and values), the clip, the optimizer groups (no weight decay on log τ, omega) and the rtrl / spatial rules are unchanged.
- Exactness check (`tests/test_tss_time_scale.py`): with each frame held for s ticks, the scaled layer read once per frame equals the original layer on the frames, since ZOH is exact for held input.
- Unchanged and bit-identical to c0e3ee9 (loss, gradient norm and XLA memory of the runner's integration step): the MFCC TSS arms (`tss:rtrl:177`, `tss:spatial:109`, `tss:rtrl:10`) and raw-c1's `raw:tss:*:218:pooled`. Run names gain `-ts100` (e.g. `raw-tss-rtrl-P170-pooled-fe-ts100`).

## 4. Validation at T = 16000 (`experiments/raw_audio/campaign_check.py`)

Two real training sequences at production sizes, run on CPU. The front-end constants (statistics and disc scale) come from the first 256 training rows and are shared by both precisions through the float32 state file. Tolerances are the existing suites': 1e-10 float64 and 3e-3 float32 for equal implementations, 1e-6 for finite differences, 3e-3 for float32 against float64. Every check passes in both precisions (`docs/evidence/raw_audio/campaign/campaign_check_{x32,x64}.json`).

| check | float64 | float32 | float32 vs float64 |
|---|---|---|---|
| parameter counts (48,922 / 48,854 / 50,974 / 50,974 / 44,634 conventional U16) | equal | equal | |
| TSS-218 raw, rtrl/pooled: stream vs reverse | 2.8e-14 | 3.2e-6 | 8.8e-6 / 1.1e-5 |
| TSS-218 raw, spatial/pooled: stream vs reverse | 8.2e-15 | 3.7e-6 | 2.7e-6 / 4.2e-6 |
| TSS-218 raw, rtrl/per_step: stream vs reverse | 7.1e-15 | 4.3e-6 | 2.7e-6 / 4.3e-6 |
| TSS-218 parallel vs sequential scan | ≤ 2.5e-14 | ≤ 4.6e-6 | |
| TSS-218 rtrl finite differences, pooled / per_step | 5.7e-9, 6.6e-10 / 4.3e-10, 1.7e-9 | | |
| TSS-170 fe, rtrl/pooled: stream vs reverse | 2.8e-13 | 2.6e-4 | 2.6e-4 / 1.8e-5 |
| TSS-170 fe, spatial/pooled: stream vs reverse | 4.7e-13 | 1.8e-4 | 1.8e-4 / 6.6e-5 |
| TSS-170 fe, parallel vs sequential scan | ≤ 9.9e-13 | ≤ 3.8e-4 | |
| TSS-170 fe, rtrl finite differences | 4.0e-10, 4.5e-9 | | |
| TSS spatial differs from rtrl (relative) | 0.80 raw / 0.70 fe | | |
| transport fe online: stream (front end per tick) vs custom VJP | 5.2e-15 | 3.3e-6 | 3.5e-6 / 1.8e-6 |
| transport fe online: stream vs full BPTT | 3.3e-13 | 1.9e-4 | |
| transport fe current: stream vs custom VJP | 5.8e-15 | 3.3e-6 | 3.7e-6 / 1.4e-6 |
| transport fe full: finite differences | 1.4e-9, 7.7e-10 | | 1.9e-4 |
| conventional fe full: finite differences | 1.8e-9, 9.5e-10 | | 2.1e-6 |
| conventional fe online: custom VJP vs full BPTT | 7.4e-15 | 1.3e-6 | 8.7e-7 |
| conventional fe online: stream vs full BPTT | 1.0e-14 | 4.5e-6 | 4.8e-6 |

The float32 vs float64 column gives reverse / stream. Where one figure is listed, the row has a single implementation.

- The float32 differences up to 2.6e-4 are reverse-mode rounding behind the front end: the parallel scan (TSS-170) and BPTT (transport full) against float64. The streams themselves are within 7e-5 of float64.
- Current-write-only's steering gradient differs from the exact one by 0.999 (relative). The truncated control removes almost all of the historical credit for θ.
- The steering gradient norm at initialisation with the front end is 0.018 (exact). On the raw scalar map it was inert (§3.1).

Pre-existing float64 failure, fixed in 64fc98a: `s5/rawat_s5.py::diagonal_scan_drive` formed `a_bar * np.ones((L, P))`, float64 under x64. It now builds its ones in `a_bar`'s real precision. Float32 is bit-identical.

## 5. Memory, storage and runtime

XLA plan of the runner's compiled training step (batch 32) on the CPU backend, every executed implementation, front end included (`campaign_check.py`; `docs/evidence/raw_audio/campaign/campaign_check_x32_memory.json`, `_runtime.json`; the conventional_online rows: `campaign_check_x32_conventional_online.json`, `_U18.json`). Logical storage is per sequence in real scalars, from `rawat_benchmark.executed_storage`:
- **state**: the recurrent state for the accelerated path; the stream's whole persistent state for the streaming path (recurrent + credit + pooled accumulators: Jacobian, feature sum, projection sum).
- **time-indexed**: the lower bound reverse mode must keep.
- **input held**: the clip the step receives (16,000).
- **fe state**: the front end's filter/envelope state.
- **fe buffer**: the accelerated path's front-end output for the whole clip, 20 × T.

| implementation | path | temp T=161 | T=1600 | T=16000 | growth B/step/seq | state | time-indexed | input held | fe state | fe buffer | CPU step s, T=16000 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `raw:tss:rtrl:218:pooled` | accelerated | 78.8 MiB | 848.8 MiB | 8.32 GiB | 17449 | 436 | 6,976,000 | 16,000 | 0 | 0 | 1.00 |
| `raw:tss:spatial:218:pooled` | accelerated | 60.0 MiB | 597.1 MiB | 5.83 GiB | 12228 | 436 | 6,976,000 | 16,000 | 0 | 0 | 0.57 |
| `raw:tss:rtrl:218:pooled:streaming` | streaming | 14.1 MiB | 14.3 MiB | 16.1 MiB | 4 | 58,052 | 0 | 16,000 | 0 | 0 | 21.94 |
| `raw:tss:spatial:218:pooled:streaming` | streaming | 17.3 MiB | 17.4 MiB | 19.2 MiB | 4 | 58,052 | 0 | 16,000 | 0 | 0 | 22.12 |
| `raw:tss:rtrl:218:per_step:streaming` | streaming | 6.2 MiB | 6.4 MiB | 9.7 MiB | 8 | 1,744 | 0 | 16,000 | 0 | 0 | 2.18 |
| `raw:tss:rtrl:170:pooled:fe` | accelerated | 62.2 MiB | 669.6 MiB | 6.56 GiB | 13763 | 340 | 5,440,000 | 16,000 | 0 | 320,000 | 0.83 |
| `raw:tss:spatial:170:pooled:fe` | accelerated | 47.6 MiB | 473.2 MiB | 4.62 GiB | 9692 | 340 | 5,440,000 | 16,000 | 0 | 320,000 | 0.49 |
| `raw:tss:rtrl:170:pooled:fe:streaming` | streaming | 164.7 MiB | 164.9 MiB | 166.7 MiB | 4 | 465,184 | 0 | 16,000 | 60 | 0 | 266.08 |
| `raw:tss:spatial:170:pooled:fe:streaming` | streaming | 164.0 MiB | 164.1 MiB | 165.9 MiB | 4 | 465,184 | 0 | 16,000 | 60 | 0 | 194.15 |
| `raw:transport:online:20:pooled:fe` | accelerated | 66.1 MiB | 656.8 MiB | 6.41 GiB | 13452 | 560 | 7,680,000 | 16,000 | 0 | 320,000 | 2.46 |
| `raw:transport:current:20:pooled:fe` | accelerated | 66.1 MiB | 656.8 MiB | 6.41 GiB | 13452 | 560 | 7,680,000 | 16,000 | 0 | 320,000 | 1.92 |
| `raw:transport:online:20:pooled:fe:streaming` | streaming | 1.0 MiB | 1.1 MiB | 4.1 MiB | 7 | 2,624 | 0 | 16,000 | 60 | 0 | 3.35 |
| `raw:transport:current:20:pooled:fe:streaming` | streaming | 0.7 MiB | 0.9 MiB | 4.1 MiB | 7 | 2,384 | 0 | 16,000 | 60 | 0 | 3.13 |
| `raw:transport:full:20:pooled:fe` | accelerated | 103.0 MiB | 1.00 GiB | 10.00 GiB | 20972 | 560 | 7,680,480 | 16,000 | 0 | 320,000 | 3.15 |
| `raw:transport:conventional:20:pooled:fe` | accelerated | 88.9 MiB | 883.4 MiB | 8.63 GiB | 18092 | 560 | 7,680,480 | 16,000 | 0 | 320,000 | 1.26 |
| `raw:transport:conventional_online:20:pooled:fe` | accelerated | 66.1 MiB | 656.8 MiB | 6.41 GiB | 13452 | 520 | 7,680,000 | 16,000 | 0 | 320,000 | 1.29 |
| `raw:transport:conventional_online:20:pooled:fe:streaming` | streaming | 0.6 MiB | 0.8 MiB | 4.1 MiB | 7 | 2,824 | 0 | 16,000 | 60 | 0 | 2.04 |
| `raw:transport:conventional_online:16:pooled:fe:streaming` | streaming | 0.5 MiB | 0.7 MiB | 4.0 MiB | 8 | 2,272 | 0 | 16,000 | 60 | 0 | 1.83 |
| `raw:transport:conventional_online:18:pooled:fe:streaming` | streaming | 0.5 MiB | 0.7 MiB | 4.0 MiB | 8 | 2,548 | 0 | 16,000 | 60 | 0 | 1.71 |
| `raw:alpha_p_s5:full:pooled:fe` | accelerated | 58.8 MiB | 604.5 MiB | 5.91 GiB | 12401 | 256 | 4,096,000 | 16,000 | 0 | 320,000 | 1.02 |
| `raw:alpha_p_s5:spatial:pooled:fe` | accelerated | 48.4 MiB | 480.7 MiB | 4.69 GiB | 9844 | 256 | 4,096,000 | 16,000 | 0 | 320,000 | 0.76 |

**Accelerated training vs genuine streaming execution.**
- The accelerated implementations (reverse mode over a parallel scan, the custom VJP of the online/current rules, BPTT) are what trains. They are the fastest validated ones, and their gradients equal the streams' (§4). They keep time-indexed state and the whole front-end output, so they are not online algorithms.
- The streaming implementations are the online algorithms. Per tick they read one sample, advance the front end (60 reals), the learner and the pooled accumulators, and keep nothing indexed by time: their growth of 4–7 B per step per sequence is the input clip itself. A deployment reading one sample at a time would hold 1 input real instead of 16,000.
- They are profiled with the groups, not trained.

Notes:
- Transport streaming with the front end holds 2,624 + 60 reals per sequence (online) against about 8 M for the custom VJP.
- TSS-170 behind the front end is the expensive stream: 465,184 reals per sequence (1.8 MB) and 194–266 s per CPU step, because the pooled Jacobian covers 20 input weights per cell. TSS-218 on the raw sample needs 58,052 reals and 22 s. The GPU profile measures it in the gate.
- Every accelerated arm fits a 24 GB GPU (largest: transport full BPTT, 10.0 GiB at batch 32).
- The front end adds 41 MB per batch to the accelerated path. The parameter-free front end is computed on the fly; no precomputed feature cache exists, so the test split stays unopened.

### 5.1 Accelerated execution of the transport arms (branch `transport-speech-accel`)

On the Blackwell node raw-c1's transport arms took 399 s per epoch against 22–24 s for TSS. Online and current took the same time on the GPU although online does 28% more arithmetic on the CPU. The step is therefore latency-bound: the accelerated path runs two sequential scans of 16,000 ticks per step (front end, then lines), each tick a few small kernels (about 13 µs), while TSS uses a parallel scan. The gradient is not the bottleneck: the online/current backward pass is one contraction.

Two EXECUTION options change neither the model, its initialization, the objective, the learning rules, nor the default program:
- `--scan_unroll k`: `lax.scan` unrolling of the front-end and line scans (`acoustic_frontend.run`, `line.run`, `conventional_run(_tangent)`, `fused.sweep`).
- `--fused_frontend` (transport with `--frontend`, reverse mode): `s5/transport/fused.py` runs the front end inside the line scan. It reuses the streaming engine's per-tick source (`pooled_online._source`) and frame-by-frame projection, and calls the existing `FE.step`, `TL.project`, `TL.clock`, `TL.step` / `conventional_step` / `conventional_tangent_step` unchanged. The same custom VJPs (online, current, conventional online) and BPTT (full) apply, and no 20 × T front-end buffer is kept.

Parity (`tests/test_transport_accel.py`, float64 and float32): every rule (polarized online/current/full, conventional online/full) has bit-identical initial parameters, and training loss, logits, gradients and evaluation logits within the existing tolerances. On the CPU, fusion without unrolling is bitwise identical to the original. Unrolling lets XLA fuse consecutive front-end samples, which changes the float32 rounding of the IIR filters (about 1e-6 relative).

**Adopted for raw-c2 (RTX 4090 benchmark at aad99c1, T = 16000, batch 32):** unroll 8 on both transport arms (`:unroll=8` → `--scan_unroll 8`, name suffix `-u8`). Measured: full BPTT 0.2552 s/step (3.88×), conventional online 0.0914 s/step (6.06×), online 3.09×, current 3.31×; largest relative gradient discrepancy 1.08e-6; PASS. The fused front end is not used. raw-c1's specs are unchanged.

GPU measurement: `experiments/raw_audio/accel_benchmark.py` (T = 16000, batch 32, the runner's own loss and gradient). It reports compile time, steady-state step and evaluation time, XLA temporary memory, and forward and gradient parity against the original program.

### 5.2 Formation mode `log_clock_gain` (one arm, `raw-lcg`)

An optional formation of the polarized lines (`--formation log_clock_gain`, spec suffix `:lcg`, name suffix `-lcg`; `s5/transport/line.py`). The default, `steering`, is unchanged. The per-line trainable parameter becomes a log clock gain δ_j, initialized to 0, on the frozen initial angle α_j:

c_j = β_j e^{δ_j} [1 + 0.52 (X_j cos α_j + Y_j sin α_j)] / 1.52,  c′_j = c″_j = c_j,  φ_j = K(α_j + δ_j) + χ_j.

- α_j is the steering formation's initial θ_j for the same flags and seed (`rawat_benchmark.original_steering`). It is recorded in the run's arm definition.
- **Exactness.** φ depends on δ with the same slope K that θ had, and every clock coefficient is the same function of (c, d, dd), now with d = dd = c. The three registers are therefore exactly h, l = h_δ/K and w = K h + h_δδ/K, and dR/dδ = b w. The online (exact), current and full rules are reused unchanged.
- **Budget.** The parameter is still named `steering`, in the same optimizer group (AdamW, weight decay 0). There are 20 formation parameters, so the parameter count, sensory front end, projection and pooled objective are those of the steering arm.
- **Stable gain bounds** (`line.log_gain_bounds`): β e^δ ∈ [12 × 1.52 / T, 1].
  - Upper bound: c ≤ 1 for every |(X, Y)| ≤ 1, which is the validated Courant domain.
  - Lower bound: the nominal memory 12 × 1.52 / (β e^δ) stays within T ticks.
  - At β = 1/200 and T = 16000 this gives δ ∈ [−1.478, 5.298], i.e. nominal memory between 1.14 ms and 1 s; the initial value is 228 ms.
  - δ is projected onto the bounds after every update, like TSS's log-τ clip, so the forward pass never clips.
- **Recorded every epoch** (`metrics.jsonl`, key `formation`): δ, gain, the nominal memory duration per line in ms (12/c at X = Y = 0), its range over the disc, the median, minimum and maximum, and the number of lines at each bound. `best` additionally stores the memory durations of the best epoch.
- **Not forward-equivalent.** At δ = 0 the clock and the payload register h equal the original learner's, but l (hence the public features R = a h + b l) does not, because the parameter differs. A run therefore starts fresh: `--init_from` is refused, and its new name gives a new run directory.
- **Refused:** streaming, the fused front end, the conventional representation, and hybrid learning.

Targeted validation (`tests/test_log_clock_gain.py`, float64 and float32, CPU): 12 tests.
- c′ and c″ match forward-mode derivatives of c, as do the derived coefficients.
- Over the whole sequence, l and w equal h_δ/K and K h + h_δδ/K computed by forward-mode differentiation.
- The online gradient equals the full BPTT gradient at unroll 1 and 8, while current differs.
- h at initialization equals the original learner's, and R does not.
- The bounds and the projection behave as specified.
- Grammar and refusals.
- Runner integration: memory recorded, α equal to the steering initialization, parameter count equal.

Every existing configuration is unchanged: the compiled training steps (StableHLO, locations stripped) and initial parameters are identical to c0b84fc for raw-c1 transport online/current, raw-c2 full and conventional_online (unroll 8), and MFCC transport online (β = 1 and 1/2). `tests/test_transport_accel.py`, `test_raw_campaign.py` and `test_tss_time_scale.py` pass in both precisions (73 tests with the new file).

## 6. Four-GPU groups (`bin/run_experiments/study_common.sh`)

Pooled objective, one seed per group, one arm per GPU, training with the accelerated implementation (§5):
- **`raw-c1`** (first): transport exact online (fe), transport current-write-only (fe), TSS-218 rtrl (raw), TSS-218 spatial (raw). Profiled with it: the four genuinely streaming engines.
- **`raw-c2`**: transport full BPTT (fe, polarized exactness control), conventional two-payload transport U20 trained with `conventional_online` (fe; equal-parameter comparison; its gradient equals conventional BPTT, so it replaces the BPTT arm), TSS-170 rtrl (fe), TSS-170 spatial (fe). Profiled: the two TSS-170 streams, and the conventional exact stream at U20, U16 and U18 (§3.5).
- **Later, storage-matched:** conventional_online U16 (equal recurrent storage) and U18 (equal total storage).
- **`raw-c3`**: αP-S5 64/64/2 full and spatial behind the front end. Compare with the raw-pilot pooled arms to separate the front-end benefit from the learning-rule benefit.
- **`raw-c4`** (the matched comparison at equal total persistent streaming storage, §3.5): polarized exact online U20 (the reference: original steering formation, 2,624 reals, 50,974 parameters) vs conventional_online U18 (2,548 reals, 47,804 parameters), both fe, β = 1/200, unroll 8, seeds 0, 1, 2. Profiled with it: both genuine streams.
  - Storage checked against the stream's actual scan carry (`pooled_online.transport_pooled_grad`, front end excluded): polarized online U20 2,584 + 40 orientation reals held as per-sequence constants = 2,624; conventional U16 2,272, U18 2,548, U19 2,686, U20 2,824. U18 is the largest conventional size within the budget whether or not the orientation is counted.
  - U16/U18 stream vs conventional BPTT at T = 16000 (B = 2, CPU): U18 1.7e-14 (float64) / 2.0e-5 (float32); U16 5.8e-15 / 9.4e-6.
- **`raw-lcg`** (one arm, §5.2): transport exact online U20 (fe, β = 1/200, unroll 8) with the log-clock-gain formation. Its baselines are reused: raw-c1 transport online/current and raw-c2. It is not in the default `RAW_CAMPAIGN_ARMS`; gate it with `RAW_CAMPAIGN_ARMS="$(group_arms raw-lcg)"`.

Seeds 0, then 1 and 2.

## 7. Gate and submission

- Gate section `rawcampaign` (`bin/run_experiments/study_gate.sh`), requested for `raw-c*` groups by `slurm/submit_group.sh`. `raw-c3` also runs section `raw`, because training raw S5 arms requires the pilot checks.
  - `campaign_check` x32 (gradients, memory, runtime) and x64 (gradients), on the GPU;
  - integration of `RAW_CAMPAIGN_ARMS`: every arm of raw-c1–c3 and their streaming profiles (16 configurations).
- `tests/test_pooled_online.py` and `tests/test_raw_campaign.py` are in the exactness set (float64 and float32).
- `s5/acoustic_frontend.py` is a shared numerical kernel (`experiments/validation/policy.py`): changing it forces the full gate.
- Training of `raw:tss:*` / `raw:transport:*` arms refuses without PASS `raw-campaign-check-x32/x64`.
- This commit changes kernels (`s5/pooled_online.py`, `s5/streaming_training.py`, `s5/transport/*`, the runner's model and step functions, the new front end), so its first gate is full.

Regression of c8cab1f (CPU, before commit):
- Full `tests/` in float32: the same 174 failures/errors as at 64fc98a. All are in 27 files of other studies' suites (adaptive recurrence, proximal inertia, timescale, BN diagnostics, ...) that need their own run artifacts. **None of those files is run by the campaign gate**, whose pytest steps are exactly `TESTS_EXACT` and `TESTS_RUN` in `study_gate.sh`: 11 files, all passing. Passes go from 1,249 to 1,260.
- Float64: the exact set plus `test_raw_campaign`, `test_validation_ledger` and `test_raw_audio_pilot` — 203 passed, 12 skipped.
- Bit-identical to 64fc98a (loss, gradient norm, compiled temp bytes; integration step): alpha_p_s5 full/spatial, native_s5 full, tss rtrl:177 / spatial:109, transport online:20, full:12, current:12, online:20 β = 1/2, raw tss rtrl:218 pooled, raw tss spatial:218 pooled streaming, raw αP-S5 full pooled and spatial per_step.

Regression of the conventional exact-streaming commit (CPU): `tests/test_raw_campaign.py`, `test_transport_core.py`, `test_pooled_online.py`, `test_streaming_training.py` pass in float64 (77 passed, 11 skipped) and float32 (84 passed, 4 skipped). Integration steps are bit-identical to c8cab1f for every raw-c1 arm, their streaming profiles, transport full and conventional (raw, fe), raw TSS-218 rtrl, and MFCC transport online:20 / full:12 / current:12.

raw-c2 update (CPU): the conventional_online U20 integration step on the raw cache gives loss 2.05604 and gradient norm 0.792480, identical to conventional BPTT's, with 6.89 GB compiled temp instead of 9.26 GB.

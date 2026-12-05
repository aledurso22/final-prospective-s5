#!/usr/bin/env bash
# Shared settings of the transport / TSS / S5 campaign on ONE node (pgi15-gpu13; first gate on pgi15-gpu9).
# SOURCE this. Works inside an interactive allocation or an sbatch job; never
# submits anything itself. Paths can be overridden from the environment.
set -euo pipefail
STUDY_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STUDY_REPO="$(cd "$STUDY_HERE/../.." && pwd -P)"
: "${STUDY_VENV:=$STUDY_REPO/.venv}"
: "${STUDY_RUNS:=/Users/durso/s5-runs/transport-study}"
: "${CACHE_ROOT:=/Local/durso/s5-caches}"
: "${DATA_ROOT:=/Local/datasets/GSC}"
: "${STUDY_TMP:=/Local/durso/tmp}"
PY="$STUDY_VENV/bin/python"
DISJOINT="$CACHE_ROOT/sc10_mfcc_speaker_disjoint"
# raw-waveform cache of the alpha-P-S5 pilot (train + val only; experiments/raw_audio)
RAW_DISJOINT="$CACHE_ROOT/sc10_raw_speaker_disjoint"
export PYTHONPATH="$STUDY_REPO" XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="--xla_gpu_deterministic_ops=true" WANDB_MODE=offline
# every check runs at the matmul precision TRAINING uses (runner default
# --matmul_precision highest); XLA's GPU default would allow TF32 for float32
export JAX_DEFAULT_MATMUL_PRECISION="${JAX_DEFAULT_MATMUL_PRECISION:-highest}"
unset JAX_PLATFORM_NAME
mkdir -p "$STUDY_TMP" "$STUDY_RUNS"
export TMPDIR="$STUDY_TMP" JAX_COMPILATION_CACHE_DIR="$STUDY_TMP/jax-cache"

# The campaign, in groups of at most four concurrent runs (one GPU each).
# g0-priority is the first campaign (approximately matched ~50k parameters):
# transport U20 exact online (streaming), TSS P177 forward RTRL (streaming),
# Rawat alpha-P S5 64/64/2 spatial-only (streaming) and full BPTT (unchanged).
# g1-g4 are retained for later consideration.
# g5-clock: the transport learner of g0-priority with FIXED per-line clock
# multipliers beta (c = beta c_original; s5/transport/line.py), everything else
# identical; its control is the completed g0-priority transport run (beta = 1).
# The mixed arm interleaves the lines: line u gets beta = (1, 1/2, 1/4, 1/8)[u mod 4].
# raw-pilot: RAW WAVEFORM (16000 x 1), alpha-P S5 64/64/2 only, the two rules x the
# two objectives (per_step; Rawat's pooled objective), reverse mode (parallel scan)
# for all four; docs/RAW_AUDIO_PILOT.md. Not part of ALL_ARMS (needs the raw cache).
group_arms() {   # group_arms NAME -> its arms (empty for an unknown name)
  case "$1" in
    g0-priority)          echo "transport:online:20 tss:rtrl:177 alpha_p_s5:spatial alpha_p_s5:full";;
    g1-pilot-shallow)     echo "transport:online:12 transport:full:12 transport:current:12 tss:rtrl:109";;
    g2-pilot-s5)          echo "native_s5:full alpha_p_s5:full alpha_p_s5:spatial native_s5:spatial";;
    g3-shallow-controls)  echo "tss:spatial:109 native_s5:structured native_s5:full@L1 tss:rtrl:10";;
    g4-matched-reference) echo "transport:online:20 tss:rtrl:177 native_s5:spatial@L1 transport:online:12:unit_circle";;
    g5-clock)             echo "transport:online:20:beta=1/2 transport:online:20:beta=1/4 transport:online:20:beta=1/8 transport:online:20:beta=1,1/2,1/4,1/8";;
    raw-pilot)            echo "raw:alpha_p_s5:full:per_step raw:alpha_p_s5:spatial:per_step raw:alpha_p_s5:full:pooled raw:alpha_p_s5:spatial:pooled";;
    # raw campaign (docs/RAW_AUDIO_CAMPAIGN.md), pooled objective throughout.
    # ":fe" = the fixed causal front end envelope20 (s5/acoustic_frontend.py);
    # transport always uses it, at beta = 1/200 (arms.RAW_TRANSPORT_BETA).
    # raw-c1: transport exact online / current-write-only (front end), TSS-218
    #   prospective RTRL / spatial-only on the raw sample
    raw-c1)               echo "raw:transport:online:20:pooled:fe raw:transport:current:20:pooled:fe raw:tss:rtrl:218:pooled raw:tss:spatial:218:pooled";;
    # raw-c2: full BPTT on the polarized lines (exactness control), the
    #   conventional two-payload comparator at 20 lines (parameter-matched) trained
    #   with its exact forward-tangent rule (gradient validated equal to its BPTT),
    #   TSS-170 behind the front end
    #   (transport arms: scan unroll 8, an execution option; RTX 4090 benchmark at
    #   aad99c1: 3.9x / 6.1x, gradient rel <= 1.1e-6; TSS with MFCC physical time)
    raw-c2)               echo "raw:transport:full:20:pooled:fe:unroll=8 raw:transport:conventional_online:20:pooled:fe:unroll=8 raw:tss:rtrl:170:pooled:fe raw:tss:spatial:170:pooled:fe";;
    # raw-c3: alpha-P S5 64/64/2 behind the identical front end (preprocessing vs
    #   learning-rule benefit; compare with raw-pilot's pooled arms)
    raw-c3)               echo "raw:alpha_p_s5:full:pooled:fe raw:alpha_p_s5:spatial:pooled:fe";;
    # raw-c4: THE matched comparison at equal total persistent STREAMING storage
    #   (recurrent + credit + pooled derivative accumulators; docs/RAW_AUDIO_CAMPAIGN.md
    #   section 3.5): the reference polarized exact online U20 (original steering
    #   formation; 2,624 reals) vs the conventional comparator with its exact
    #   tangent rule at U18 (2,548, the largest size within the budget). Same front
    #   end, objective and protocol; scan unroll 8 (execution only). Trained with the
    #   accelerated reverse-mode implementation (gradients equal to the streams);
    #   the two genuine streams are profiled with it. Seeds 0, 1, 2.
    raw-c4)               echo "raw:transport:online:20:pooled:fe:unroll=8 raw:transport:conventional_online:18:pooled:fe:unroll=8";;
    # raw-lcg: ONE arm, the exact online rule with the log-clock-gain formation
    #   (s5/transport/line.py; delta init 0 on the frozen initial angle), scan
    #   unroll 8. Baselines reused: raw-c1 transport online/current, raw-c2.
    #   Not in the default rawcampaign list (gate it with RAW_CAMPAIGN_ARMS).
    raw-lcg)              echo "raw:transport:online:20:pooled:fe:unroll=8:lcg";;
  esac
}
group_profile_extra() {   # arms PROFILED (not trained) with a group: costs of other implementations
  case "$1" in
    raw-pilot) echo "raw:alpha_p_s5:spatial:per_step:streaming";;   # the genuinely streaming engine
    # genuinely streaming execution of the same gradients (front end per tick)
    raw-c1) echo "raw:transport:online:20:pooled:fe:streaming raw:transport:current:20:pooled:fe:streaming raw:tss:rtrl:218:pooled:streaming raw:tss:spatial:218:pooled:streaming";;
    # + the conventional comparator's exact stream at U20 (equal parameters),
    #   U16 (equal recurrent + credit storage, 800 reals, as polarized online U20)
    #   and U18 (total persistent storage incl. pooled accumulators: 2,548 vs 2,624)
    raw-c4) echo "raw:transport:online:20:pooled:fe:streaming raw:transport:conventional_online:18:pooled:fe:streaming";;
    raw-c2) echo "raw:tss:rtrl:170:pooled:fe:streaming raw:tss:spatial:170:pooled:fe:streaming raw:transport:conventional_online:20:pooled:fe:streaming raw:transport:conventional_online:16:pooled:fe:streaming raw:transport:conventional_online:18:pooled:fe:streaming";;
  esac
}
# every raw-campaign arm and its streaming profile, integrated by the gate
# section "rawcampaign" (docs/RAW_AUDIO_CAMPAIGN.md)
# (override, e.g. RAW_CAMPAIGN_ARMS="$(group_arms raw-c2)", to integrate one group only)
: "${RAW_CAMPAIGN_ARMS:=$(for g in raw-c1 raw-c2 raw-c3; do group_arms $g; group_profile_extra $g; done | xargs)}"
arm_cache() {   # arm_cache SPEC -> the cache its runner reads
  case "$1" in raw:*) echo "$RAW_DISJOINT";; *) echo "$DISJOINT";; esac
}
PRIORITY_ARMS="$(group_arms g0-priority)"
ALL_ARMS="$(group_arms g1-pilot-shallow) $(group_arms g2-pilot-s5) $(group_arms g3-shallow-controls) $(group_arms g4-matched-reference) $(group_arms g5-clock)"

study_require_commit() {
  : "${EXPECTED_COMMIT:?set EXPECTED_COMMIT to the full validated sha}"
  [[ "$(git -C "$STUDY_REPO" rev-parse HEAD)" == "$EXPECTED_COMMIT" ]] || {
    echo "FAIL: checkout is not $EXPECTED_COMMIT" >&2; exit 1; }
  [[ -z "$(git -C "$STUDY_REPO" status --porcelain --untracked-files=no)" ]] || {
    echo "FAIL: modified checkout" >&2; exit 1; }
  [[ -x "$PY" ]] || { echo "FAIL: missing interpreter $PY (create the venv first)" >&2; exit 1; }
}

study_step() {   # study_step ROOT NAME COMMAND...  -> ROOT/status/NAME = PASS | FAIL exit=N
  local root="$1" name="$2"; shift 2
  echo "[$(date +%H:%M:%S)] $name"
  if "$@" > "$root/logs/$name.log" 2>&1; then echo PASS > "$root/status/$name"
  else echo "FAIL exit=$?" > "$root/status/$name"; fi
}

study_metadata() {   # study_metadata ROOT PURPOSE
  {
    echo "commit=$EXPECTED_COMMIT"
    echo "host=$(hostname)"
    echo "slurm_job=${SLURM_JOB_ID:-none}"
    echo "date_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "purpose=$2"
    echo "cache_root=$CACHE_ROOT"
  } > "$1/run_metadata.txt"
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv > "$1/gpu.csv" 2>&1 || true
  "$PY" -c 'import jax,jaxlib,flax,optax,numpy,torch,torchaudio;print(jax.__version__,jaxlib.__version__,flax.__version__,optax.__version__,numpy.__version__,torch.__version__,torchaudio.__version__)' > "$1/versions.txt" 2>&1 || true
}

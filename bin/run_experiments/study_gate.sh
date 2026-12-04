#!/usr/bin/env bash
# MANDATORY CORRECTNESS GATE (one GPU; trains nothing; never reads the test split).
#   GPU=<index> EXPECTED_COMMIT=<sha> bash bin/run_experiments/study_gate.sh
# Every step must PASS for GATE=PASS; training refuses to start otherwise.
#
# INCREMENTAL (docs/VALIDATION_PIPELINE.md). Each step is first offered to the
# validation ledger ($VALIDATION_LEDGER, default $STUDY_RUNS/validation-ledger):
# it is REUSED only if the identical command PASSED earlier in the identical
# environment, its data inputs are unchanged, and the commit range touches no
# kernel/gradient file or function (then nothing is reused) and nothing the step
# executed, loaded or read. Otherwise it RUNS under the execution tracer and is
# recorded. Tolerances and checks are those of the step itself, never changed.
# GATE_FULL=1 runs every step. `dataset`, `gpu` and `raw-dataset` always run.
#
# Sections (GATE_SECTIONS, default "core"; GATE_RAW=1 adds "raw"):
#   core
#     dataset            caches carry exactly the validated split file lists
#     gpu                JAX sees a CUDA device
#     pytest-x64-<file>  float64 exactness suites, one step per test file (ON THE GPU):
#                        transport, TSS + structured S5 engine, S5 RTRL/forward mode,
#                        streaming training vs reverse mode
#     pytest-x32-<file>  the same files plus the training/runner-path files, float32
#                        (logs/pytest-x64.log and pytest-x32.log concatenate them)
#     s5-gradcheck-x64/-x32, transport-validate-x64/-x32   measured errors (JSON);
#                        validate includes the priority arms at production size on a real batch
#     integration-<arm>  two real updates on the speaker-disjoint cache, every arm
#   raw (raw-waveform campaigns)
#     raw-dataset            the raw cache verifies and uses exactly the MFCC cache's files
#     raw-pilot-check-x32/-x64  experiments.raw_audio.pilot_check ON THE GPU at T = 16000
#     integration-<raw arm>  the raw-pilot arms and the streaming spatial variant
# Adding a section: define `section_<name>() { gate_step <step> <command...>; ... }`
# below and request it with GATE_SECTIONS="core <name>" (sbatch --export=ALL,...).
# Step names must be unique and stable: the name and the exact command are the
# ledger key.
# The C++ oracle parity (transport, TSS) runs only where the archive sources are
# (laptop); its results are committed in docs/evidence/transport/cpu/.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/study_common.sh"
study_require_commit
: "${GPU:?set GPU to one device index, e.g. GPU=0}"
[[ "$GPU" =~ ^[0-9]$ ]] || { echo "FAIL: GPU must be a single index" >&2; exit 1; }
ROOT="$STUDY_RUNS/gate-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-nojob}"
[[ ! -e "$ROOT" ]] || { echo "FAIL: $ROOT exists" >&2; exit 1; }
mkdir -p "$ROOT"/{logs,status,probe,integration,validation}
study_metadata "$ROOT" "correctness gate, GPU $GPU"
export CUDA_VISIBLE_DEVICES="$GPU" JAX_PLATFORMS=cuda SC_CACHE="$DISJOINT"
LEDGER="${VALIDATION_LEDGER:-$STUDY_RUNS/validation-ledger}"
GATE_SECTIONS="${GATE_SECTIONS:-core}"
if [[ "${GATE_RAW:-0}" == 1 && " $GATE_SECTIONS " != *" raw "* ]]; then GATE_SECTIONS="$GATE_SECTIONS raw"; fi
VAL=("$PY" -m experiments.validation.ledger)
printf 'sections=%s\nfull=%s\nledger=%s\n' "$GATE_SECTIONS" "${GATE_FULL:-0}" "$LEDGER" >> "$ROOT/run_metadata.txt"
echo "gate -> $ROOT (GPU $GPU; sections: $GATE_SECTIONS; full=${GATE_FULL:-0})"
"${VAL[@]}" begin --root "$ROOT" --repo "$STUDY_REPO" --commit "$EXPECTED_COMMIT"

gate_step() {   # gate_step NAME COMMAND...   reuse (ledger) or run traced, then record
  local name="$1"; shift
  [[ ! -e "$ROOT/status/$name" ]] || { echo "FAIL: duplicate gate step $name" >&2; exit 1; }
  if [[ "${GATE_FULL:-0}" != 1 ]] && "${VAL[@]}" reuse --root "$ROOT" --repo "$STUDY_REPO" \
       --commit "$EXPECTED_COMMIT" --ledger "$LEDGER" --step "$name" -- "$@" \
       >> "$ROOT/validation/decisions.log" 2>&1; then
    echo "[$(date +%H:%M:%S)] $name  REUSED"; return 0
  fi
  echo "[$(date +%H:%M:%S)] $name"
  local tdir="$ROOT/validation/trace/$name"
  mkdir -p "$tdir"
  "${VAL[@]}" snapshot --root "$ROOT" --out "$tdir/before.json"
  if env VALIDATION_TRACE_DIR="$tdir" VALIDATION_REPO="$STUDY_REPO" \
       VALIDATION_WATCH="$CACHE_ROOT:$DATA_ROOT:$ROOT:$STUDY_RUNS" \
       PYTHONPATH="$STUDY_REPO/experiments/validation/hook:$PYTHONPATH" \
       "$@" > "$ROOT/logs/$name.log" 2>&1; then
    echo PASS > "$ROOT/status/$name"
  else echo "FAIL exit=$?" > "$ROOT/status/$name"; fi
  "${VAL[@]}" record --root "$ROOT" --repo "$STUDY_REPO" --commit "$EXPECTED_COMMIT" \
    --ledger "$LEDGER" --step "$name" --trace "$tdir" --before "$tdir/before.json" -- "$@" \
    >> "$ROOT/validation/decisions.log" 2>&1 \
    || echo "WARNING: could not record $name in the ledger (the step will run again next time)" >&2
}

always_step() {   # never reused: cheap checks of the node, the device and the caches
  study_step "$ROOT" "$@"
}

TESTS_EXACT="tests/test_online_gradients.py tests/test_transport_core.py tests/test_transport_clock_scale.py tests/test_structured.py tests/test_streaming_training.py tests/test_pooled_online.py tests/test_raw_campaign.py"
TESTS_RUN="tests/test_online_training.py tests/test_online_hybrid.py tests/test_transport_training.py tests/test_raw_audio_pilot.py"

pytest_steps() {   # pytest_steps TAG X64 FILES...   one step per test file
  local tag="$1" x="$2" f; shift 2
  for f in "$@"; do
    gate_step "pytest-$tag-$(basename "$f" .py)" env JAX_ENABLE_X64="$x" "$PY" -m pytest -q -p no:cacheprovider "$f"
  done
}

section_core() {
  always_step dataset "$PY" -m experiments.transport.check_dataset --cache_root "$CACHE_ROOT"
  always_step gpu "$PY" -c 'import jax; d=jax.devices(); print(d); assert jax.default_backend()=="gpu"'
  pytest_steps x64 1 $TESTS_EXACT
  pytest_steps x32 0 $TESTS_EXACT $TESTS_RUN
  local tag x
  for tag in x64 x32; do
    x=$([[ $tag == x64 ]] && echo 1 || echo 0)
    gate_step "s5-gradcheck-$tag" env JAX_ENABLE_X64=$x "$PY" -u -m experiments.s5_online.probe gradcheck \
      --require_gpu --out "$ROOT/probe/s5_gradcheck_$tag.json"
    gate_step "transport-validate-$tag" env JAX_ENABLE_X64=$x "$PY" -u -m experiments.transport.probe validate \
      --require_gpu --cache "$DISJOINT" --out "$ROOT/probe/validate_$tag.json"
  done
  local spec name flags
  for spec in ${GATE_ARMS:-$ALL_ARMS}; do
    name="$("$PY" -m experiments.transport.arms name "$spec")"
    mapfile -t flags < <("$PY" -m experiments.transport.arms flags "$spec")
    gate_step "integration-$name" env JAX_ENABLE_X64=0 "$PY" -u -m experiments.gp.rawat_benchmark \
      --mode integration --data_cache "$DISJOINT" --outdir "$ROOT/integration" "${flags[@]}"
  done
}

section_raw() {
  always_step raw-dataset "$PY" -m experiments.raw_audio.prepare_cache --verify_only \
    --data_root "$DATA_ROOT" --out_root "$CACHE_ROOT" --mfcc_cache "$DISJOINT"
  # x64 reads the state x32 saved: if x32 runs again, the ledger compares the
  # state file x64 read before (sha256) and reruns x64 unless it is identical
  gate_step raw-pilot-check-x32 env JAX_ENABLE_X64=0 "$PY" -u -m experiments.raw_audio.pilot_check \
    --require_gpu --cache "$RAW_DISJOINT" --state "$ROOT/probe/raw_pilot_state.npz" --out "$ROOT/probe/raw_pilot_check_x32.json"
  gate_step raw-pilot-check-x64 env JAX_ENABLE_X64=1 "$PY" -u -m experiments.raw_audio.pilot_check \
    --require_gpu --cache "$RAW_DISJOINT" --state "$ROOT/probe/raw_pilot_state.npz" --out "$ROOT/probe/raw_pilot_check_x64.json"
  local spec name flags
  for spec in $(group_arms raw-pilot) $(group_profile_extra raw-pilot); do
    name="$("$PY" -m experiments.transport.arms name "$spec")"
    mapfile -t flags < <("$PY" -m experiments.transport.arms flags "$spec")
    gate_step "integration-$name" env JAX_ENABLE_X64=0 "$PY" -u -m experiments.gp.rawat_benchmark \
      --mode integration --data_cache "$RAW_DISJOINT" --outdir "$ROOT/integration" "${flags[@]}"
  done
}

section_rawcampaign() {   # raw-waveform TSS / transport campaign (docs/RAW_AUDIO_CAMPAIGN.md)
  [[ " $GATE_SECTIONS " == *" raw "* ]] || always_step raw-dataset "$PY" -m experiments.raw_audio.prepare_cache \
    --verify_only --data_root "$DATA_ROOT" --out_root "$CACHE_ROOT" --mfcc_cache "$DISJOINT"
  # RAWCAMPAIGN_X32_SKIP=memory,runtime drops the profiling-only sections (they
  # record costs and fail nothing); default: every section, as before
  gate_step raw-campaign-check-x32 env JAX_ENABLE_X64=0 "$PY" -u -m experiments.raw_audio.campaign_check \
    --require_gpu --cache "$RAW_DISJOINT" --state "$ROOT/probe/raw_campaign_state.npz" --out "$ROOT/probe/raw_campaign_check_x32.json" \
    ${RAWCAMPAIGN_X32_SKIP:+--skip "$RAWCAMPAIGN_X32_SKIP"}
  gate_step raw-campaign-check-x64 env JAX_ENABLE_X64=1 "$PY" -u -m experiments.raw_audio.campaign_check \
    --require_gpu --cache "$RAW_DISJOINT" --state "$ROOT/probe/raw_campaign_state.npz" --out "$ROOT/probe/raw_campaign_check_x64.json" \
    --skip memory,runtime
  local spec name flags
  for spec in $RAW_CAMPAIGN_ARMS; do
    name="$("$PY" -m experiments.transport.arms name "$spec")"
    mapfile -t flags < <("$PY" -m experiments.transport.arms flags "$spec")
    gate_step "integration-$name" env JAX_ENABLE_X64=0 "$PY" -u -m experiments.gp.rawat_benchmark \
      --mode integration --data_cache "$RAW_DISJOINT" --outdir "$ROOT/integration" "${flags[@]}"
  done
}

for sec in $GATE_SECTIONS; do
  declare -F "section_$sec" >/dev/null || { echo "FAIL: unknown gate section $sec" >&2; exit 1; }
  "section_$sec"
done
for tag in x64 x32; do   # the aggregated logs that study_diagnose.sh reads
  cat "$ROOT"/logs/pytest-$tag-*.log > "$ROOT/logs/pytest-$tag.log" 2>/dev/null || true
done
GATE=PASS
for s in "$ROOT"/status/*; do [[ "$(cat "$s")" == PASS ]] || GATE=FAIL; done
echo "$GATE" > "$ROOT/GATE"
echo "==== gate summary (RAN = executed now; REUSED = PASS evidence carried over, see validation/reused/)"
"${VAL[@]}" summary --root "$ROOT" || for s in "$ROOT"/status/*; do printf '%-56s %s\n' "$(basename "$s")" "$(cat "$s")"; done
echo "steps=$(ls "$ROOT/status" | wc -l) reused=$(ls "$ROOT/validation/reused" 2>/dev/null | wc -l)"
echo "GATE=$GATE  root=$ROOT"
[[ "$GATE" == PASS ]] || { echo "GATE FAILED: inspect $ROOT/logs; no training may start" >&2; exit 1; }

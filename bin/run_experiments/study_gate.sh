#!/usr/bin/env bash
# MANDATORY CORRECTNESS GATE (one GPU; trains nothing; never reads the test split).
#   GPU=<index> EXPECTED_COMMIT=<sha> bash bin/run_experiments/study_gate.sh
# Steps (all must PASS for GATE=PASS; training refuses to start otherwise):
#   dataset            caches carry exactly the validated split file lists
#   gpu                JAX sees a CUDA device
#   pytest-x64/-x32    exactness suites ON THE GPU: transport, TSS + structured
#                      S5 engine, S5 RTRL/forward-mode, training/runner paths
#                      incl. the STREAMING training implementations vs the
#                      existing reverse mode (gradients, dropout, full update)
#   s5-gradcheck-x64/-x32, transport-validate-x64/-x32   measured errors (JSON);
#                      validate includes the priority arms at production size
#                      on a real batch (section "training")
#   integration-<arm>  two real updates on the speaker-disjoint cache, every arm
# With GATE_RAW=1 (raw-waveform pilot), additionally:
#   raw-dataset            the raw cache verifies and uses exactly the MFCC cache's files
#   raw-pilot-check-x32/-x64  experiments.raw_audio.pilot_check ON THE GPU at T = 16000:
#                      parallel vs sequential scan, streaming vs reverse, finite
#                      differences, layer vs reference, float32 vs float64, memory
#                      plans (T = 161 / 1600 / 16000) and step times
#   integration-<raw arm>  the raw-pilot arms and the streaming spatial variant
# The C++ oracle parity (transport, TSS) runs only where the archive sources are
# (laptop); its results are committed in docs/evidence/transport/cpu/.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/study_common.sh"
study_require_commit
: "${GPU:?set GPU to one device index, e.g. GPU=0}"
[[ "$GPU" =~ ^[0-9]$ ]] || { echo "FAIL: GPU must be a single index" >&2; exit 1; }
ROOT="$STUDY_RUNS/gate-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-nojob}"
[[ ! -e "$ROOT" ]] || { echo "FAIL: $ROOT exists" >&2; exit 1; }
mkdir -p "$ROOT"/{logs,status,probe,integration}
study_metadata "$ROOT" "correctness gate, GPU $GPU"
export CUDA_VISIBLE_DEVICES="$GPU" JAX_PLATFORMS=cuda SC_CACHE="$DISJOINT"
echo "gate -> $ROOT (GPU $GPU)"
study_step "$ROOT" dataset "$PY" -m experiments.transport.check_dataset --cache_root "$CACHE_ROOT"
study_step "$ROOT" gpu "$PY" -c 'import jax; d=jax.devices(); print(d); assert jax.default_backend()=="gpu"'
TESTS_EXACT="tests/test_online_gradients.py tests/test_transport_core.py tests/test_transport_clock_scale.py tests/test_structured.py tests/test_streaming_training.py"
TESTS_RUN="tests/test_online_training.py tests/test_online_hybrid.py tests/test_transport_training.py tests/test_raw_audio_pilot.py"
study_step "$ROOT" pytest-x64 env JAX_ENABLE_X64=1 "$PY" -m pytest -q -p no:cacheprovider $TESTS_EXACT
study_step "$ROOT" pytest-x32 env JAX_ENABLE_X64=0 "$PY" -m pytest -q -p no:cacheprovider $TESTS_EXACT $TESTS_RUN
for tag in x64 x32; do
  x=$([[ $tag == x64 ]] && echo 1 || echo 0)
  study_step "$ROOT" "s5-gradcheck-$tag" env JAX_ENABLE_X64=$x "$PY" -u -m experiments.s5_online.probe gradcheck \
    --require_gpu --out "$ROOT/probe/s5_gradcheck_$tag.json"
  study_step "$ROOT" "transport-validate-$tag" env JAX_ENABLE_X64=$x "$PY" -u -m experiments.transport.probe validate \
    --require_gpu --cache "$DISJOINT" --out "$ROOT/probe/validate_$tag.json"
done
for spec in ${GATE_ARMS:-$ALL_ARMS}; do
  name="$("$PY" -m experiments.transport.arms name "$spec")"
  mapfile -t flags < <("$PY" -m experiments.transport.arms flags "$spec")
  study_step "$ROOT" "integration-$name" env JAX_ENABLE_X64=0 "$PY" -u -m experiments.gp.rawat_benchmark \
    --mode integration --data_cache "$DISJOINT" --outdir "$ROOT/integration" "${flags[@]}"
done
if [[ "${GATE_RAW:-0}" == 1 ]]; then
  study_step "$ROOT" raw-dataset "$PY" -m experiments.raw_audio.prepare_cache --verify_only \
    --data_root "$DATA_ROOT" --out_root "$CACHE_ROOT" --mfcc_cache "$DISJOINT"
  study_step "$ROOT" raw-pilot-check-x32 env JAX_ENABLE_X64=0 "$PY" -u -m experiments.raw_audio.pilot_check \
    --require_gpu --cache "$RAW_DISJOINT" --state "$ROOT/probe/raw_pilot_state.npz" --out "$ROOT/probe/raw_pilot_check_x32.json"
  study_step "$ROOT" raw-pilot-check-x64 env JAX_ENABLE_X64=1 "$PY" -u -m experiments.raw_audio.pilot_check \
    --require_gpu --cache "$RAW_DISJOINT" --state "$ROOT/probe/raw_pilot_state.npz" --out "$ROOT/probe/raw_pilot_check_x64.json"
  for spec in $(group_arms raw-pilot) $(group_profile_extra raw-pilot); do
    name="$("$PY" -m experiments.transport.arms name "$spec")"
    mapfile -t flags < <("$PY" -m experiments.transport.arms flags "$spec")
    study_step "$ROOT" "integration-$name" env JAX_ENABLE_X64=0 "$PY" -u -m experiments.gp.rawat_benchmark \
      --mode integration --data_cache "$RAW_DISJOINT" --outdir "$ROOT/integration" "${flags[@]}"
  done
fi
GATE=PASS
for s in "$ROOT"/status/*; do [[ "$(cat "$s")" == PASS ]] || GATE=FAIL; done
echo "$GATE" > "$ROOT/GATE"
echo "==== gate summary"
for s in "$ROOT"/status/*; do printf '%-56s %s\n' "$(basename "$s")" "$(cat "$s")"; done
echo "GATE=$GATE  root=$ROOT"
[[ "$GATE" == PASS ]] || { echo "GATE FAILED: inspect $ROOT/logs; no training may start" >&2; exit 1; }

#!/usr/bin/env bash
# FOUR-ARM S5 ONLINE-LEARNING STUDY: DATA + NUMERICAL GATE + MEASUREMENTS.
# ONE RTX 4090. Trains nothing; never scores the test split.
#
#   data      MFCC caches for the published split (reproduction) and the
#             speaker-disjoint official lists (controlled study), idempotent.
#   GATE      (must pass before any training grid; cluster_s5_online_train.sh
#             refuses to start otherwise)
#               pytest-x64 / pytest-x32   online-gradient + training-path tests ON GPU
#               gradcheck-x64 / -x32      RTRL & forward mode vs BPTT; spatial-online
#                                         vs the stop-gradient surrogate
#               integration-<cache>-<arm>-<rule>   two real updates per arm, finite
#               pytest-transport-x64 / -x32   transport exactness + runner tests ON GPU
#               transport-validate-x64 / -x32  measured online-vs-BPTT errors incl. a
#                                         real speaker-disjoint batch (the C++ oracle
#                                         parity is a laptop check: docs/evidence/transport)
#               integration-speaker_disjoint-transport-<rule>-U<n>
#   measure   (recorded; failures mark the job INCOMPLETE but do not open the gate)
#               online-scaling, scaling-published, scaling-matched,
#               gradients-<cache>   spatial vs full gradient accuracy per group
#               transport-resources  compiled memory, step time, length scaling
#                                    (transport rules, streaming rule, S5 arms)
# Status per step in $RUN_ROOT/status: PASS or "FAIL exit=N".
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd -P)"
export PROSPECTIVE_REPO="$REPO_ROOT"
source "$HERE/cluster_env.sh"
cd "$REPO_ROOT"
: "${EXPECTED_COMMIT:?set EXPECTED_COMMIT to the pinned full sha}"
[[ "$(git rev-parse HEAD)" == "$EXPECTED_COMMIT" ]] || { echo "FAIL: wrong commit" >&2; exit 1; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "FAIL: modified checkout" >&2; exit 1; }
[[ -x "$PY" ]] || { echo "FAIL: missing Python: $PY" >&2; exit 1; }
ALLOCATION="${SLURM_JOB_ID:-}"
[[ "$ALLOCATION" =~ ^[0-9]+$ ]] || { echo "FAIL: numeric Slurm job required" >&2; exit 1; }
IFS=',' read -r -a TOKENS <<< "${CUDA_VISIBLE_DEVICES:-}"
[[ "${#TOKENS[@]}" == 1 && -n "${TOKENS[0]//[[:space:]]/}" ]] || {
  echo "FAIL: need exactly one allocated GPU token, got '${CUDA_VISIBLE_DEVICES:-}'" >&2; exit 1; }
unset JAX_PLATFORM_NAME
DRY_RUN="${DRY_RUN:-0}"
DATA_ROOT="${DATA_ROOT:-/Local/durso/speech_commands_v0.02}"
CACHE_ROOT="${CACHE_ROOT:-$PROSPECTIVE_RUNS/s5-online-data}"
RUN_ROOT="$PROSPECTIVE_RUNS/s5-online/gate-job-$ALLOCATION"
[[ ! -e "$RUN_ROOT" ]] || { echo "FAIL: run root exists: $RUN_ROOT" >&2; exit 1; }
# paper Table 2 shapes (residual S5, width 64, MFCC): depth 2 = 50.1k, depth 6 = 100.7k
SHAPES="${SHAPES:-64:64:2 64:64:6}"
# transport bank sizes: 20 lines ~ parameter-matched to 64/64/2 S5, 12 lines ~ to 64/64/1
TRANSPORT_LINES="${TRANSPORT_LINES:-12 20}"
echo "S5 online gate: allocation $ALLOCATION, GPU ${TOKENS[0]}, commit $EXPECTED_COMMIT"
echo "  data root: $DATA_ROOT   caches: $CACHE_ROOT   output: $RUN_ROOT"
if [[ "$DRY_RUN" == 1 ]]; then
  echo "DRY_RUN data: prepare_caches published,speaker_disjoint"
  echo "DRY_RUN gate: pytest-x64 pytest-x32 gradcheck-x64 gradcheck-x32 integration x {published,speaker_disjoint} x {native_s5,alpha_p_s5} x {full,spatial}"
  echo "DRY_RUN gate (transport): pytest-transport-x64 pytest-transport-x32 transport-validate-x64 transport-validate-x32 integration speaker_disjoint x transport x {full,online,current} x U{$TRANSPORT_LINES}"
  echo "DRY_RUN measure: online-scaling scaling-published scaling-matched gradients (shapes: $SHAPES) transport-resources"
  exit 0
fi
mkdir -p "$RUN_ROOT"/{logs,status,probe}
printf 'commit=%s\njob=%s\ngpu_token=%s\ndata_root=%s\ncache_root=%s\npurpose=four-arm S5 + transport online gate; no training\n' \
  "$EXPECTED_COMMIT" "$ALLOCATION" "${TOKENS[0]}" "$DATA_ROOT" "$CACHE_ROOT" > "$RUN_ROOT/run_metadata.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$RUN_ROOT/gpu.csv" 2>&1 || true
"$PY" -c 'import jax,jaxlib,flax,optax,numpy;print(jax.__version__,jaxlib.__version__,flax.__version__,optax.__version__,numpy.__version__)' \
  > "$RUN_ROOT/versions.txt" 2>&1 || true
export TMPDIR="$RUN_ROOT/tmp" JAX_COMPILATION_CACHE_DIR="$RUN_ROOT/jax-cache"
mkdir -p "$TMPDIR" "$JAX_COMPILATION_CACHE_DIR"

step() {   # step NAME COMMAND...  -> status/NAME = PASS | FAIL exit=N
  local name="$1"; shift
  echo "[$name]"
  if "$@" > "$RUN_ROOT/logs/$name.log" 2>&1; then echo PASS > "$RUN_ROOT/status/$name"
  else echo "FAIL exit=$?" > "$RUN_ROOT/status/$name"; fi
}
gpu() { env JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false "$@"; }

# ---- data (CPU work on this node)
if [[ ! -d "$DATA_ROOT/yes" ]]; then
  step fetch-data env DEST="$DATA_ROOT" bash "$HERE/cluster_fetch_data.sh"
fi
step data env JAX_PLATFORMS=cpu "$PY" -u -m experiments.s5_online.prepare_caches \
  --data_root "$DATA_ROOT" --out_root "$CACHE_ROOT"

# ---- numerical gate (on the GPU)
step pytest-x64 gpu env JAX_ENABLE_X64=1 "$PY" -m pytest -q -p no:cacheprovider \
  tests/test_online_gradients.py tests/test_online_training.py
step pytest-x32 gpu env JAX_ENABLE_X64=0 "$PY" -m pytest -q -p no:cacheprovider \
  tests/test_online_gradients.py tests/test_online_training.py tests/test_online_hybrid.py
step gradcheck-x64 gpu env JAX_ENABLE_X64=1 "$PY" -u -m experiments.s5_online.probe gradcheck \
  --require_gpu --out "$RUN_ROOT/probe/gradcheck_x64.json"
step gradcheck-x32 gpu env JAX_ENABLE_X64=0 "$PY" -u -m experiments.s5_online.probe gradcheck \
  --require_gpu --out "$RUN_ROOT/probe/gradcheck_x32.json"
for scheme in published speaker_disjoint; do
  cache="$CACHE_ROOT/sc10_mfcc_$scheme"
  [[ "$scheme" == published ]] && norm=batch || norm=layer
  for arm in native_s5 alpha_p_s5; do
    for rule in full spatial; do
      step "integration-$scheme-$arm-$rule" gpu env JAX_ENABLE_X64=0 "$PY" -u -m experiments.gp.rawat_benchmark \
        --mode integration --arm "$arm" --learning "$rule" --data_cache "$cache" \
        --expect_split_scheme "$scheme" --norm "$norm" --final_norm layer \
        --d_model 64 --ssm_size 64 --n_layers 2 --outdir "$RUN_ROOT/integration"
    done
  done
done

# ---- transport arm (same gate; one causal protocol: speaker-disjoint, LayerNorm)
DISJOINT="$CACHE_ROOT/sc10_mfcc_speaker_disjoint"
step pytest-transport-x64 gpu env JAX_ENABLE_X64=1 SC_CACHE="$DISJOINT" "$PY" -m pytest -q -p no:cacheprovider \
  tests/test_transport_core.py
step pytest-transport-x32 gpu env JAX_ENABLE_X64=0 SC_CACHE="$DISJOINT" "$PY" -m pytest -q -p no:cacheprovider \
  tests/test_transport_core.py tests/test_transport_training.py
step transport-validate-x64 gpu env JAX_ENABLE_X64=1 "$PY" -u -m experiments.transport.probe validate \
  --require_gpu --cache "$DISJOINT" --out "$RUN_ROOT/probe/transport_validate_x64.json"
step transport-validate-x32 gpu env JAX_ENABLE_X64=0 "$PY" -u -m experiments.transport.probe validate \
  --require_gpu --cache "$DISJOINT" --out "$RUN_ROOT/probe/transport_validate_x32.json"
for U in $TRANSPORT_LINES; do
  for rule in full online current; do
    step "integration-speaker_disjoint-transport-$rule-U$U" gpu env JAX_ENABLE_X64=0 "$PY" -u -m experiments.gp.rawat_benchmark \
      --mode integration --arm transport --lines "$U" --learning "$rule" --objective per_step \
      --data_cache "$DISJOINT" --expect_split_scheme speaker_disjoint --norm layer --final_norm layer \
      --outdir "$RUN_ROOT/integration"
  done
done

GATE=PASS
for s in "$RUN_ROOT"/status/*; do
  case "$(basename "$s")" in data|fetch-data|pytest-*|gradcheck-*|integration-*|transport-validate-*)
    [[ "$(cat "$s")" == PASS ]] || GATE=FAIL;; esac
done
echo "$GATE" > "$RUN_ROOT/GATE"
echo "GATE=$GATE"

# ---- measurements (recorded; do not change the gate)
step online-scaling gpu env JAX_ENABLE_X64=0 "$PY" -u -m experiments.s5_online.probe online_scaling \
  --require_gpu --lengths 161,322,644,1288 --out "$RUN_ROOT/probe/online_scaling.json"
for shape in $SHAPES; do
  IFS=: read -r D S L <<< "$shape"
  step "scaling-published-L$L" gpu env JAX_ENABLE_X64=0 "$PY" -u -m experiments.s5_online.probe scaling \
    --require_gpu --norm batch --final_norm layer --d_model "$D" --ssm_size "$S" --n_layers "$L" \
    --out "$RUN_ROOT/probe/scaling_published_L$L.json"
  step "scaling-matched-L$L" gpu env JAX_ENABLE_X64=0 "$PY" -u -m experiments.s5_online.probe scaling \
    --require_gpu --matched --objective per_step --norm layer --final_norm layer \
    --d_model "$D" --ssm_size "$S" --n_layers "$L" --out "$RUN_ROOT/probe/scaling_matched_L$L.json"
  for scheme in published speaker_disjoint; do
    [[ "$scheme" == published ]] && norm=batch || norm=layer
    for obj in per_step pooled_features; do
      step "gradients-$scheme-$obj-L$L" gpu env JAX_ENABLE_X64=0 "$PY" -u -m experiments.s5_online.probe gradients \
        --require_gpu --data_cache "$CACHE_ROOT/sc10_mfcc_$scheme" --objective "$obj" --norm "$norm" \
        --final_norm layer --d_model "$D" --ssm_size "$S" --n_layers "$L" \
        --out "$RUN_ROOT/probe/gradients_${scheme}_${obj}_L$L.json"
    done
  done
done

step transport-resources gpu env JAX_ENABLE_X64=0 "$PY" -u -m experiments.transport.probe resources \
  --require_gpu --out "$RUN_ROOT/probe/transport_resources.json"

echo "==== gate summary ($RUN_ROOT)"
INCOMPLETE=0
for s in "$RUN_ROOT"/status/*; do
  printf '%-48s %s\n' "$(basename "$s")" "$(cat "$s")"
  [[ "$(cat "$s")" == PASS ]] || INCOMPLETE=1
done
"$PY" -m experiments.s5_online.report gate "$RUN_ROOT" || echo "WARNING: report formatting failed" >&2
if [[ "$GATE" != PASS ]]; then echo "GATE FAILED: no training may start" >&2; exit 1; fi
if [[ "$INCOMPLETE" != 0 ]]; then echo "GATE PASSED, some measurements failed: see $RUN_ROOT/status" >&2; exit 1; fi
echo "Gate passed: $RUN_ROOT"

#!/usr/bin/env bash
# FOUR-ARM S5 ONLINE-LEARNING STUDY: TRAINING. One RTX 4090 per arm, ONE seed.
# Default ARMS (4 GPUs): native_s5:full native_s5:spatial alpha_p_s5:full alpha_p_s5:spatial
# ARMS may name any subset, e.g. the priority pair "native_s5:full native_s5:spatial"
# (2 GPUs), or selective-temporal-credit diagnostics "native_s5:hybrid:poles"
# (exact BPTT gradient for the named groups, spatial-only elsewhere; groups
# poles,B,C,D,glu,norm,input,readout, '+'-joined, optionally L<i>.-qualified).
# Transport arms (PROTOCOL=controlled only): "transport:<rule>:<lines>", rule
# full (BPTT) | online (exact historical steering credit) | current (the
# archive's approximate current-write-only control); PROJECTION_SEED (default 0)
# fixes the per-line input projections.
# The number of distinct GPU tokens must equal the number of arms.
# INIT_FROM=<run_dir>:<checkpoint> starts every arm from that checkpoint.
# Refuses to start unless a gate job PASSED at this commit.
#
# PROTOCOL=published   reproduction: published split, training-mode BatchNorm,
#                      official final LayerNorm, the published objective pairing
#                      (full -> pooled_features, spatial -> per_step).
# PROTOCOL=controlled  our evaluation: speaker-disjoint split, causal LayerNorm,
#                      ONE matched objective for all four arms ($OBJECTIVE).
# Shapes default to paper Table 2 (width 64, state 64); depth N_LAYERS (2 first).
# Recipe: AdamW lr 1e-3 wd 1e-4, batch 32, clip 1.0, label smoothing 0.1, cosine
# to 1e-6 over 300 epochs, early stop after 20 epochs without improved
# validation accuracy, best-validation checkpoint. The test split is never read.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd -P)"
export PROSPECTIVE_REPO="$REPO_ROOT"
source "$HERE/cluster_env.sh"
cd "$REPO_ROOT"
: "${EXPECTED_COMMIT:?set EXPECTED_COMMIT to the pinned full sha}"
: "${GATE_ROOT:?set GATE_ROOT to a gate-job directory that PASSED at this commit}"
[[ "$(git rev-parse HEAD)" == "$EXPECTED_COMMIT" ]] || { echo "FAIL: wrong commit" >&2; exit 1; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "FAIL: modified checkout" >&2; exit 1; }
[[ -x "$PY" ]] || { echo "FAIL: missing Python: $PY" >&2; exit 1; }
case "${JAX_ENABLE_X64:-0}" in 0|false|False|FALSE|"") ;; *) echo "FAIL: x64 must be off" >&2; exit 1;; esac
export JAX_ENABLE_X64=0
unset JAX_PLATFORM_NAME
ALLOCATION="${SLURM_JOB_ID:-}"
[[ "$ALLOCATION" =~ ^[0-9]+$ ]] || { echo "FAIL: numeric Slurm job required" >&2; exit 1; }
IFS=',' read -r -a TOKENS <<< "${CUDA_VISIBLE_DEVICES:-}"
UNIQUE=()
for t in "${TOKENS[@]}"; do
  t="${t//[[:space:]]/}"; [[ -n "$t" ]] || continue
  dup=0; for u in "${UNIQUE[@]:-}"; do [[ "$u" == "$t" ]] && dup=1; done
  [[ "$dup" == 0 ]] && UNIQUE+=("$t")
done
read -r -a ARMS <<< "${ARMS:-native_s5:full native_s5:spatial alpha_p_s5:full alpha_p_s5:spatial}"
N_ARMS="${#ARMS[@]}"
[[ "$N_ARMS" -ge 1 && "${#UNIQUE[@]}" == "$N_ARMS" && "${#TOKENS[@]}" == "$N_ARMS" ]] || {
  echo "FAIL: need exactly $N_ARMS distinct GPU tokens (one per arm), got '${CUDA_VISIBLE_DEVICES:-}'" >&2; exit 1; }
HAS_TRANSPORT=0
for a in "${ARMS[@]}"; do
  IFS=: read -r arm rule groups <<< "$a"
  case "$arm" in native_s5|alpha_p_s5) ;;
    transport) HAS_TRANSPORT=1
      [[ "$rule" =~ ^(full|online|current)$ ]] || { echo "FAIL: transport rule must be full|online|current: '$a'" >&2; exit 1; }
      [[ "$groups" =~ ^[1-9][0-9]*$ ]] || { echo "FAIL: transport needs a line count: '$a'" >&2; exit 1; }
      continue;;
    *) echo "FAIL: unknown arm in '$a'" >&2; exit 1;; esac
  case "$rule" in
    full|spatial) [[ -z "$groups" ]] || { echo "FAIL: groups only with hybrid: '$a'" >&2; exit 1; };;
    hybrid) [[ "$groups" =~ ^[A-Za-z0-9_.+]+$ ]] || { echo "FAIL: hybrid needs groups: '$a'" >&2; exit 1; };;
    *) echo "FAIL: unknown rule in '$a'" >&2; exit 1;;
  esac
done
INIT_FROM="${INIT_FROM:-}"
if [[ -n "$INIT_FROM" ]]; then
  [[ -f "${INIT_FROM%:*}/${INIT_FROM##*:}.msgpack" ]] || [[ "${DRY_RUN:-0}" == 1 ]] || {
    echo "FAIL: INIT_FROM checkpoint not found: $INIT_FROM" >&2; exit 1; }
fi

PROTOCOL="${PROTOCOL:?set PROTOCOL=published or PROTOCOL=controlled}"
PROJECTION_SEED="${PROJECTION_SEED:-0}"
[[ "$PROJECTION_SEED" =~ ^[0-9]+$ ]] || { echo "FAIL: PROJECTION_SEED must be a non-negative integer" >&2; exit 1; }
SEED="${SEED:?set SEED (paper S5 seeds: 0..4)}"
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "FAIL: SEED must be a non-negative integer" >&2; exit 1; }
D_MODEL="${D_MODEL:-64}"; SSM_SIZE="${SSM_SIZE:-64}"; N_LAYERS="${N_LAYERS:-2}"
EPOCHS="${EPOCHS:-300}"; PATIENCE="${PATIENCE:-20}"
MAX_EPOCHS_THIS_JOB="${MAX_EPOCHS_THIS_JOB:-}"
CACHE_ROOT="${CACHE_ROOT:-$PROSPECTIVE_RUNS/s5-online-data}"
HAS_HYBRID=0; for a in "${ARMS[@]}"; do [[ "$a" == *:hybrid:* ]] && HAS_HYBRID=1; done
case "$PROTOCOL" in
  published)  SCHEME=published; NORM=batch; OBJ_FULL=pooled_features; OBJ_SPATIAL=per_step
              [[ "$HAS_HYBRID" == 0 ]] || { echo "FAIL: hybrid arms need one matched objective (PROTOCOL=controlled)" >&2; exit 1; }
              [[ "$HAS_TRANSPORT" == 0 ]] || { echo "FAIL: transport arms belong to PROTOCOL=controlled" >&2; exit 1; }
              [[ -z "${OBJECTIVE:-}" ]] || { echo "FAIL: PROTOCOL=published fixes the objectives" >&2; exit 1; };;
  controlled) SCHEME=speaker_disjoint; NORM=layer; OBJ_FULL="${OBJECTIVE:-per_step}"; OBJ_SPATIAL="$OBJ_FULL";;
  *) echo "FAIL: unknown PROTOCOL '$PROTOCOL'" >&2; exit 1;;
esac
CACHE="$CACHE_ROOT/sc10_mfcc_$SCHEME"
TAG="$PROTOCOL-${OBJ_FULL}-L$N_LAYERS-w$D_MODEL"
[[ -z "$INIT_FROM" ]] || TAG="$TAG-cont"
RUN_ROOT="${RESUME_ROOT:-$PROSPECTIVE_RUNS/s5-online/train-$TAG-seed$SEED-job-$ALLOCATION}"
if [[ -z "${RESUME_ROOT:-}" ]]; then
  [[ ! -e "$RUN_ROOT" ]] || { echo "FAIL: run root exists: $RUN_ROOT" >&2; exit 1; }
else
  [[ -f "$RUN_ROOT/run_metadata.txt" ]] || { echo "FAIL: RESUME_ROOT has no run_metadata.txt" >&2; exit 1; }
  grep -q "^tag=$TAG$" "$RUN_ROOT/run_metadata.txt" && grep -q "^seed=$SEED$" "$RUN_ROOT/run_metadata.txt" || {
    echo "FAIL: RESUME_ROOT was started with another protocol, shape or seed" >&2; exit 1; }
fi
arm_name() { local arm rule groups; IFS=: read -r arm rule groups <<< "$1"
  if [[ "$arm" == transport ]]; then echo "transport-$rule-U$groups"
  elif [[ -n "$groups" ]]; then echo "$arm-$rule-${groups//+/_}"; else echo "$arm-$rule"; fi; }
echo "S5 online training: $TAG seed $SEED, allocation $ALLOCATION, GPUs ${UNIQUE[*]}"
echo "  cache: $CACHE   output: $RUN_ROOT"
[[ -z "$INIT_FROM" ]] || echo "  every arm starts from: $INIT_FROM"
for ((i = 0; i < N_ARMS; i++)); do
  IFS=: read -r arm rule groups <<< "${ARMS[$i]}"
  [[ "$rule" == full ]] && obj="$OBJ_FULL" || obj="$OBJ_SPATIAL"
  echo "  GPU ${UNIQUE[$i]}: $arm $rule${groups:+ exact=$groups} objective=$obj norm=$NORM"
done
if [[ "${DRY_RUN:-0}" == 1 ]]; then echo "DRY_RUN: gate check, then $N_ARMS train workers"; exit 0; fi
"$PY" -m experiments.s5_online.report check-gate "$GATE_ROOT" "$EXPECTED_COMMIT"

mkdir -p "$RUN_ROOT"/{logs,status}
if [[ -z "${RESUME_ROOT:-}" ]]; then
  printf 'commit=%s\njob=%s\ntag=%s\nseed=%s\nprotocol=%s\ncache=%s\ngate_root=%s\narms=%s\ninit_from=%s\nprojection_seed=%s\n' \
    "$EXPECTED_COMMIT" "$ALLOCATION" "$TAG" "$SEED" "$PROTOCOL" "$CACHE" "$GATE_ROOT" "${ARMS[*]}" "$INIT_FROM" "$PROJECTION_SEED" > "$RUN_ROOT/run_metadata.txt"
else
  printf 'resumed_commit=%s\nresumed_job=%s\n' "$EXPECTED_COMMIT" "$ALLOCATION" >> "$RUN_ROOT/run_metadata.txt"
fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false

PIDS=()
cleanup() { for p in "${PIDS[@]:-}"; do kill -TERM "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for ((i = 0; i < N_ARMS; i++)); do
  IFS=: read -r arm rule groups <<< "${ARMS[$i]}"
  [[ "$rule" == full ]] && obj="$OBJ_FULL" || obj="$OBJ_SPATIAL"
  name="$(arm_name "${ARMS[$i]}")"; dir="$RUN_ROOT/$name/seed$SEED"; mkdir -p "$dir"
  extra=(); [[ -n "$MAX_EPOCHS_THIS_JOB" ]] && extra=(--max_epochs_this_job "$MAX_EPOCHS_THIS_JOB")
  [[ "$rule" == hybrid ]] && extra+=(--exact_groups "$groups")
  [[ "$arm" == transport ]] && extra+=(--lines "$groups" --projection_seed "$PROJECTION_SEED")
  [[ -n "$INIT_FROM" ]] && extra+=(--init_from "$INIT_FROM")
  ( export CUDA_VISIBLE_DEVICES="${UNIQUE[$i]}" JAX_PLATFORMS=cuda
    if "$PY" -u -m experiments.gp.rawat_benchmark --mode train --arm "$arm" --learning "$rule" \
         --objective "$obj" --norm "$NORM" --final_norm layer --expect_split_scheme "$SCHEME" \
         --data_cache "$CACHE" --run_dir "$dir" --seed "$SEED" --d_model "$D_MODEL" \
         --ssm_size "$SSM_SIZE" --n_layers "$N_LAYERS" --epochs "$EPOCHS" --patience "$PATIENCE" \
         ${extra[@]+"${extra[@]}"} > "$RUN_ROOT/logs/$name.log" 2>&1; then
      echo PASS > "$RUN_ROOT/status/$name"
    else
      echo "FAIL exit=$?" > "$RUN_ROOT/status/$name"
    fi ) &
  PIDS+=("$!")
done
for p in "${PIDS[@]}"; do wait "$p" || true; done
PIDS=()
echo "==== training summary ($RUN_ROOT)"
FAILED=0
for ((i = 0; i < N_ARMS; i++)); do
  n="$(arm_name "${ARMS[$i]}")"
  s="$(cat "$RUN_ROOT/status/$n" 2>/dev/null || echo 'missing')"
  printf '%-22s %s\n' "$n" "$s"; [[ "$s" == PASS ]] || FAILED=1
done
"$PY" -m experiments.s5_online.report train "$RUN_ROOT" || echo "WARNING: report formatting failed" >&2
[[ "$FAILED" == 0 ]] || { echo "INCOMPLETE: see $RUN_ROOT/logs" >&2; exit 1; }
echo "Training finished: $RUN_ROOT"

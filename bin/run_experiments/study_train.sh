#!/usr/bin/env bash
# ONE TRAINING GROUP: at most four concurrent runs, one GPU each, ONE seed.
#   GROUP=g1-pilot-shallow GPUS="0 1 2 3" SEED=0 GATE_ROOT=<passed gate dir> \
#     EXPECTED_COMMIT=<sha> bash bin/run_experiments/study_train.sh
# GROUP names a preset in study_common.sh (or set ARMS explicitly with a new
# GROUP name). Arm i runs on GPU i of GPUS. Controlled protocol for every arm:
# speaker-disjoint split, causal LayerNorm, per_step objective, AdamW 1e-3,
# wd 1e-4 (recurrent pole/steering coordinates excluded where declared), batch
# 32, cosine to 1e-6 over EPOCHS (300), early stop after PATIENCE (20) epochs,
# best-validation checkpoint. The test split is never read.
# RESUME=1 continues an interrupted group from its "last" checkpoints; arms whose
# summary.json says completed (early stop or EPOCHS reached) are not restarted.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/study_common.sh"
study_require_commit
: "${GROUP:?set GROUP (preset name or a new name with ARMS)}"
: "${GPUS:?set GPUS, e.g. GPUS=\"0 1 2 3\"}"
: "${SEED:?set SEED}"
: "${GATE_ROOT:?set GATE_ROOT to a gate directory that PASSED at this commit}"
[[ "$GROUP" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "FAIL: bad GROUP" >&2; exit 1; }
ARMS="${ARMS:-$(group_arms "$GROUP")}"
[[ -n "$ARMS" ]] || { echo "FAIL: unknown preset $GROUP and no ARMS given" >&2; exit 1; }
read -r -a A <<< "$ARMS"; read -r -a G <<< "$GPUS"
[[ "${#A[@]}" -le 4 ]] || { echo "FAIL: at most four concurrent runs" >&2; exit 1; }
[[ "${#A[@]}" == "${#G[@]}" ]] || { echo "FAIL: ${#A[@]} arms but ${#G[@]} GPUs" >&2; exit 1; }
[[ "$(( $(printf '%s\n' "${G[@]}" | sort -u | wc -l) ))" == "${#G[@]}" ]] || { echo "FAIL: repeated GPU" >&2; exit 1; }
"$PY" -m experiments.transport.arms check "${A[@]}"
EPOCHS="${EPOCHS:-300}"; PATIENCE="${PATIENCE:-20}"; N_LAYERS="${N_LAYERS:-2}"
ROOT="$STUDY_RUNS/train-$GROUP-seed$SEED"
if [[ "${RESUME:-0}" == 1 ]]; then
  [[ -f "$ROOT/run_metadata.txt" ]] || { echo "FAIL: nothing to resume at $ROOT" >&2; exit 1; }
  grep -q "^arms=$ARMS$" "$ROOT/run_metadata.txt" || { echo "FAIL: $ROOT has other arms" >&2; exit 1; }
else
  [[ ! -e "$ROOT" ]] || { echo "FAIL: $ROOT exists (RESUME=1 to continue it)" >&2; exit 1; }
fi
echo "group $GROUP seed $SEED -> $ROOT"
for i in "${!A[@]}"; do echo "  GPU ${G[$i]}: ${A[$i]}"; done
[[ "${DRY_RUN:-0}" == 1 ]] && exit 0
"$PY" -m experiments.s5_online.report check-gate "$GATE_ROOT" "$EXPECTED_COMMIT"
if [[ " $ARMS" == *" raw:alpha_p_s5:"* || " $ARMS" == *" raw:native_s5:"* ]]; then   # raw S5 arms: the gate's raw-audio (pilot) section
  for s in raw-dataset raw-pilot-check-x32 raw-pilot-check-x64; do
    [[ "$(cat "$GATE_ROOT/status/$s" 2>/dev/null)" == PASS ]] || {
      echo "FAIL: gate $GATE_ROOT has no PASS $s (submit the gate with GATE_RAW=1)" >&2; exit 1; }
  done
fi
if [[ " $ARMS" == *" raw:tss:"* || " $ARMS" == *" raw:transport:"* ]]; then   # raw campaign checks
  for s in raw-campaign-check-x32 raw-campaign-check-x64; do
    [[ "$(cat "$GATE_ROOT/status/$s" 2>/dev/null)" == PASS ]] || {
      echo "FAIL: gate $GATE_ROOT has no PASS $s (gate section rawcampaign)" >&2; exit 1; }
  done
fi
mkdir -p "$ROOT/logs" "$ROOT/status"
if [[ "${RESUME:-0}" != 1 ]]; then
  study_metadata "$ROOT" "training group $GROUP"
  printf 'arms=%s\ngpus=%s\nseed=%s\ngate_root=%s\nepochs=%s\npatience=%s\n' \
    "$ARMS" "$GPUS" "$SEED" "$GATE_ROOT" "$EPOCHS" "$PATIENCE" >> "$ROOT/run_metadata.txt"
else
  echo "resumed_job=${SLURM_JOB_ID:-none} resumed_utc=$(date -u +%FT%TZ)" >> "$ROOT/run_metadata.txt"
fi
PIDS=()
cleanup() { for p in "${PIDS[@]:-}"; do kill -TERM "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; }
trap cleanup EXIT; trap 'exit 130' INT; trap 'exit 143' TERM
for i in "${!A[@]}"; do
  spec="${A[$i]}"; gpu="${G[$i]}"
  name="$("$PY" -m experiments.transport.arms name --n_layers "$N_LAYERS" "$spec")"
  mapfile -t flags < <("$PY" -m experiments.transport.arms flags --n_layers "$N_LAYERS" "$spec")
  dir="$ROOT/$name"; mkdir -p "$dir"
  if [[ "${RESUME:-0}" == 1 && -f "$dir/summary.json" ]] && "$PY" -c \
       'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("completed") else 1)' "$dir/summary.json"; then
    echo "  $name: already completed; not restarted"; echo PASS > "$ROOT/status/$name"; continue
  fi
  extra=(); [[ -n "${MAX_EPOCHS_THIS_JOB:-}" ]] && extra=(--max_epochs_this_job "$MAX_EPOCHS_THIS_JOB")
  ( export CUDA_VISIBLE_DEVICES="$gpu" JAX_PLATFORMS=cuda JAX_ENABLE_X64=0
    if "$PY" -u -m experiments.gp.rawat_benchmark --mode train --data_cache "$(arm_cache "$spec")" \
         --run_dir "$dir" --seed "$SEED" --epochs "$EPOCHS" --patience "$PATIENCE" \
         "${flags[@]}" ${extra[@]+"${extra[@]}"} >> "$ROOT/logs/$name.log" 2>&1; then
      echo PASS > "$ROOT/status/$name"
    else echo "FAIL exit=$?" > "$ROOT/status/$name"; fi ) &
  PIDS+=("$!")
done
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv -l 60 \
  > "$ROOT/logs/nvidia-smi.csv" 2>&1 & SMI=$!
for p in "${PIDS[@]}"; do wait "$p" || true; done
PIDS=(); kill "$SMI" 2>/dev/null || true
echo "==== group $GROUP summary"
for s in "$ROOT"/status/*; do printf '%-44s %s\n' "$(basename "$s")" "$(cat "$s")"; done
"$PY" -m experiments.transport.summarize "$ROOT" || echo "WARNING: summary failed" >&2

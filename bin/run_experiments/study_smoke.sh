#!/bin/bash
# TRAINING SMOKE TEST of the priority group (not a result; trains nothing kept):
#   GPUS="0 1 2 3" EXPECTED_COMMIT=<sha> GATE_ROOT=<PASS gate> [SMOKE_GROUP=g5-clock] \
#     bash bin/run_experiments/study_smoke.sh
# For each arm of SMOKE_GROUP (default g0-priority), on its own GPU, with the EXACT runner flags of the
# campaign (batch 32, real optimizer schedule, real data, float32) and
# --smoke_batches N (default 20) updates per epoch:
#   split/       2 epochs, then a second process RESUMES for epoch 3
#   continuous/  3 epochs in one process
# experiments/transport/smoke_check.py checks compilation, the gradient
# implementation, finite metrics, N/2N/3N updates, changing parameters,
# validation, checkpoints, and that resume reproduces the uninterrupted run.
# ROOT/SMOKE = PASS when every arm passes.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/study_common.sh"
study_require_commit
: "${GPUS:?set GPUS}"
: "${GATE_ROOT:?set GATE_ROOT to a PASS gate at this commit}"
"$PY" -m experiments.s5_online.report check-gate "$GATE_ROOT" "$EXPECTED_COMMIT"
N="${SMOKE_BATCHES:-20}"; N_LAYERS="${N_LAYERS:-2}"
SMOKE_GROUP="${SMOKE_GROUP:-g0-priority}"
SMOKE_ARMS="$(group_arms "$SMOKE_GROUP")"
[[ -n "$SMOKE_ARMS" ]] || { echo "FAIL: unknown group $SMOKE_GROUP" >&2; exit 1; }
read -r -a A <<< "$SMOKE_ARMS"; read -r -a G <<< "$GPUS"
[[ "${#A[@]}" == "${#G[@]}" ]] || { echo "FAIL: ${#A[@]} arms but ${#G[@]} GPUs" >&2; exit 1; }
ROOT="$STUDY_RUNS/smoke-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-nojob}"
[[ ! -e "$ROOT" ]] || { echo "FAIL: $ROOT exists" >&2; exit 1; }
mkdir -p "$ROOT"/{logs,status}
study_metadata "$ROOT" "training smoke test of $SMOKE_GROUP, gate $GATE_ROOT, $N batches per epoch"
echo "smoke -> $ROOT ($N batches/epoch)"
run() {  # run DIR GPU EPOCHS_THIS_PROCESS LOG FLAGS...
  local dir="$1" gpu="$2" ep="$3" log="$4"; shift 4
  env CUDA_VISIBLE_DEVICES="$gpu" JAX_PLATFORMS=cuda JAX_ENABLE_X64=0 \
    "$PY" -u -m experiments.gp.rawat_benchmark --mode train --data_cache "$ARM_CACHE" \
    --run_dir "$dir" --seed 0 --epochs 300 --patience 20 --smoke_batches "$N" \
    --max_epochs_this_job "$ep" "$@" >> "$log" 2>&1
}
PIDS=()
for i in "${!A[@]}"; do
  spec="${A[$i]}"; gpu="${G[$i]}"
  name="$("$PY" -m experiments.transport.arms name --n_layers "$N_LAYERS" "$spec")"
  mapfile -t flags < <("$PY" -m experiments.transport.arms flags --n_layers "$N_LAYERS" "$spec")
  impl=reverse; [[ " ${flags[*]} " == *" --grad_impl streaming "* ]] && impl=streaming
  d="$ROOT/$name"; log="$ROOT/logs/$name.log"; mkdir -p "$d"; ARM_CACHE="$(arm_cache "$spec")"
  echo "  GPU $gpu: $name ($impl)"
  ( set +e
    run "$d/split" "$gpu" 2 "$log" "${flags[@]}" && \
    run "$d/split" "$gpu" 1 "$log" "${flags[@]}" && \
    grep -q "resumed from epoch 2" "$log" && \
    run "$d/continuous" "$gpu" 3 "$log" "${flags[@]}" && \
    "$PY" -m experiments.transport.smoke_check "$d/split" "$d/continuous" --batches "$N" \
      --grad_impl "$impl" --out "$d/smoke.json" >> "$log" 2>&1
    rc=$?
    if [[ $rc == 0 ]]; then echo PASS > "$ROOT/status/$name"; else echo "FAIL exit=$rc" > "$ROOT/status/$name"; fi
  ) &
  PIDS+=("$!")
done
for p in "${PIDS[@]}"; do wait "$p" || true; done
SMOKE=PASS
echo "==== smoke summary"
for s in "$ROOT"/status/*; do printf '%-44s %s\n' "$(basename "$s")" "$(cat "$s")"; [[ "$(cat "$s")" == PASS ]] || SMOKE=FAIL; done
(( $(ls "$ROOT"/status | wc -l) == ${#A[@]} )) || SMOKE=FAIL
echo "$SMOKE" > "$ROOT/SMOKE"
echo "SMOKE=$SMOKE  root=$ROOT"
[[ "$SMOKE" == PASS ]] || { echo "SMOKE FAILED: inspect $ROOT/logs" >&2; exit 1; }

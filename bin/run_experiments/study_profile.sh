#!/usr/bin/env bash
# RESOURCE PROFILING (one otherwise idle GPU; trains nothing). Run after the gate.
# executed-<arm>: the runner's OWN training step of each priority arm (the
#   implementation training executes: streaming or reverse), compiled ahead of
#   time on the real batch shape - XLA temp memory, steady-state step time over
#   TIMING_STEPS steps, process peak device memory. One process per arm.
# resources: separate engine micro-benchmarks (not the training step).
#   GPU=<index> EXPECTED_COMMIT=<sha> bash bin/run_experiments/study_profile.sh
# Per training step (batch 32, T=161, per_step): compiled temporary memory,
# synchronised step time, throughput, and T in {161, 322, 644} scaling for the
# transport rules (incl. the streaming exact rule), TSS (reverse mode, streaming
# structured RTRL), single-layer structured S5, and the S5 arms; plus the
# logical persistent-storage table and the MFCC input statistics.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/study_common.sh"
study_require_commit
: "${GPU:?set GPU to one device index}"
ROOT="$STUDY_RUNS/profile-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-nojob}"
mkdir -p "$ROOT"/{logs,status,probe}
study_metadata "$ROOT" "resource profiling, GPU $GPU"
export CUDA_VISIBLE_DEVICES="$GPU" JAX_PLATFORMS=cuda JAX_ENABLE_X64=0
echo "profile -> $ROOT (GPU $GPU)"
mkdir -p "$ROOT/executed"
if [[ -n "${PROFILE_GROUP:-}" ]]; then
  PROFILE_ARMS="$(group_arms "$PROFILE_GROUP") $(group_profile_extra "$PROFILE_GROUP")"
  [[ -n "$PROFILE_ARMS" ]] || { echo "FAIL: unknown group $PROFILE_GROUP" >&2; exit 1; }
fi
for spec in ${PROFILE_ARMS:-$PRIORITY_ARMS}; do
  name="$("$PY" -m experiments.transport.arms name "$spec")"
  mapfile -t flags < <("$PY" -m experiments.transport.arms flags "$spec")
  study_step "$ROOT" "executed-$name" "$PY" -u -m experiments.gp.rawat_benchmark \
    --mode integration --data_cache "$(arm_cache "$spec")" --outdir "$ROOT/executed" \
    --timing_steps "${TIMING_STEPS:-50}" "${flags[@]}"
done
study_step "$ROOT" resources "$PY" -u -m experiments.transport.probe resources --require_gpu \
  --out "$ROOT/probe/resources_gpu.json"
study_step "$ROOT" inputs env JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 "$PY" -u -m experiments.transport.probe inputs \
  --cache "$DISJOINT" --out "$ROOT/probe/inputs.json"
for s in "$ROOT"/status/*; do printf '%-20s %s\n' "$(basename "$s")" "$(cat "$s")"; done
echo "profile root=$ROOT"

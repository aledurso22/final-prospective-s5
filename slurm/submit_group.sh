#!/bin/bash
# ONE TRAINING GROUP behind its own complete checks, on pgi15-gpu13. Each stage
# starts only if the previous one PASSED (afterok); a failure cancels the rest
# (--kill-on-invalid-dep). Nothing is reinstalled or rebuilt:
#   0 rawcache (raw-* groups only) raw-waveform cache, train + val (1 GPU, <= 4 h)
#   1 gate     the complete correctness gate at this commit  (1 GPU, <= 8 h;
#              raw-* groups: GATE_RAW=1 adds the T = 16000 checks)
#   2 smoke    the group's arms: compile, finite multi-update training,
#              validation, checkpoint/resume                  (4 GPUs, <= 2 h)
#   3 profile  executed-step profiling of the group's arms   (4 GPUs, <= 4 h)
#   4 train    the group, seed SEED                          (4 GPUs, <= 24 h; resubmit to resume)
# Run where `sbatch` works and this checkout is readable:
#   bash slurm/submit_group.sh <full sha> <group> [seed, default 0]
set -euo pipefail
SHA="${1:?usage: bash slurm/submit_group.sh <full sha> <group> [seed]}"
GROUP="${2:?usage: bash slurm/submit_group.sh <full sha> <group> [seed]}"
SEED="${3:-0}"
[[ "$SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "FAIL: give the full 40-character sha" >&2; exit 2; }
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "FAIL: seed must be an integer" >&2; exit 2; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ "$(git -C "$HERE" rev-parse HEAD)" == "$SHA" ]] || {
  echo "FAIL: this checkout is at $(git -C "$HERE" rev-parse HEAD), not $SHA" >&2; exit 2; }
# group presets only (study_common.sh also creates its node-local tmp dir: point it elsewhere here)
ARMS="$(STUDY_TMP="$(mktemp -d)" bash -c 'source "$1/../bin/run_experiments/study_common.sh" >/dev/null; group_arms "$2"' _ "$HERE" "$GROUP")"
[[ -n "$ARMS" ]] || { echo "FAIL: unknown group $GROUP (bin/run_experiments/study_common.sh)" >&2; exit 2; }
STUDY_RUNS="${STUDY_RUNS:-/Users/durso/s5-runs/transport-study}"
mkdir -p "$STUDY_RUNS/slurm/scripts"
cp "$HERE"/*.sbatch "$STUDY_RUNS/slurm/scripts/"
echo "$SHA" > "$STUDY_RUNS/slurm/scripts/COMMIT"
echo "group $GROUP: $ARMS"
sb() { sbatch --parsable --kill-on-invalid-dep=yes "$@"; }
if [[ "$GROUP" == raw-* ]]; then
  # raw-waveform groups: build/verify the raw cache first; the gate adds its raw-audio section
  R=$(sb "$HERE/raw_cache.sbatch" "$SHA");                               echo "rawcache $R"
  G=$(sb --dependency=afterok:$R --export=ALL,GATE_RAW=1 "$HERE/gate.sbatch" "$SHA"); echo "gate     $G (GATE_RAW=1)"
else
  G=$(sb "$HERE/gate.sbatch" "$SHA");                                    echo "gate     $G"
fi
S=$(sb --dependency=afterok:$G "$HERE/smoke.sbatch" "$SHA" "$GROUP");    echo "smoke    $S"
P=$(sb --dependency=afterok:$S "$HERE/profile.sbatch" "$SHA" "$GROUP");  echo "profile  $P"
T=$(sb --dependency=afterok:$P "$HERE/train.sbatch" "$SHA" "$GROUP" "$SEED"); echo "train    $T"
echo "logs: $STUDY_RUNS/slurm/<job-name>-<jobid>.out   queue: squeue -u $USER"

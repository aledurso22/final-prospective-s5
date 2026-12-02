#!/bin/bash
# THE CONSOLIDATED CHAIN on pgi15-gpu13 (no setup: the venv and MFCC caches
# already exist there; nothing is reinstalled or rebuilt). Each stage starts
# only if the previous one PASSED (afterok); a failure cancels the rest
# (--kill-on-invalid-dep):
#   1 verify   slurm/diagnose_gate.sbatch: the failed gate's tests at matmul
#              precision "highest" + the precision/Adam/memory diagnostics + the
#              float32 transport probe validate              (1 GPU, <= 2 h)
#   2 gate     the complete correctness gate                 (1 GPU, <= 8 h)
#   3 smoke    the four g0-priority training configurations  (4 GPUs, <= 2 h)
#   4 profile  executed-step profiling                       (4 GPUs, <= 4 h)
#   5 train    g0-priority, seed 0                           (4 GPUs, <= 24 h; resubmit to resume)
# Run where `sbatch` works and this checkout is readable:
#   bash slurm/submit_chain.sh <full sha> <failed gate root>
set -euo pipefail
SHA="${1:?usage: bash slurm/submit_chain.sh <full sha> <failed gate root>}"
FAILED_GATE="${2:?usage: bash slurm/submit_chain.sh <full sha> <failed gate root>}"
[[ "$SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "FAIL: give the full 40-character sha" >&2; exit 2; }
[[ -d "$FAILED_GATE/logs" ]] || { echo "FAIL: $FAILED_GATE/logs not found" >&2; exit 2; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ "$(git -C "$HERE" rev-parse HEAD)" == "$SHA" ]] || {
  echo "FAIL: this checkout is at $(git -C "$HERE" rev-parse HEAD), not $SHA" >&2; exit 2; }
STUDY_RUNS="${STUDY_RUNS:-/Users/durso/s5-runs/transport-study}"
mkdir -p "$STUDY_RUNS/slurm/scripts"
cp "$HERE"/*.sbatch "$STUDY_RUNS/slurm/scripts/"
echo "$SHA" > "$STUDY_RUNS/slurm/scripts/COMMIT"
sb() { sbatch --parsable --kill-on-invalid-dep=yes "$@"; }
V=$(sb "$HERE/diagnose_gate.sbatch" "$SHA" "$FAILED_GATE");          echo "verify   $V"
G=$(sb --dependency=afterok:$V "$HERE/gate.sbatch" "$SHA");          echo "gate     $G"
S=$(sb --dependency=afterok:$G "$HERE/smoke.sbatch" "$SHA");         echo "smoke    $S"
P=$(sb --dependency=afterok:$S "$HERE/profile.sbatch" "$SHA");       echo "profile  $P"
T=$(sb --dependency=afterok:$P "$HERE/train.sbatch" "$SHA" g0-priority 0); echo "train    $T"
echo "logs: $STUDY_RUNS/slurm/<job-name>-<jobid>.out   queue: squeue -u $USER"

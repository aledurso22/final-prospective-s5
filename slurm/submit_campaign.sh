#!/bin/bash
# Submit the whole campaign as a dependency chain (run where `sbatch` works and
# this checkout is readable, e.g. a shell on pgi15-gpu13):
#   bash slurm/submit_campaign.sh <full sha>
# setup -> gate -> smoke -> profile -> g0-priority   (seed 0; the first campaign)
# START_AT=gate skips setup (venv and caches already PASSed on this node; no
# reinstall, no cache rebuild):  START_AT=gate bash slurm/submit_campaign.sh <sha>
# The retained groups g1-g4 are NOT submitted; add them later with
#   sbatch slurm/train.sbatch <sha> <group>
# - every later job needs the gate to PASS (afterok); if it fails, Slurm
#   cancels the rest (--kill-on-invalid-dep);
# - the first group needs smoke and profile to PASS; later groups follow each
#   other whatever the previous group's exit (afterany);
#   each group job re-checks the gate itself.
# It also copies the job scripts to $STUDY_RUNS/slurm/scripts so that later
# (re)submissions also work from the head node, where /Local is not visible.
set -euo pipefail
SHA="${1:?usage: bash slurm/submit_campaign.sh <full 40-character sha>}"
[[ "$SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "FAIL: give the full 40-character sha" >&2; exit 2; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ "$(git -C "$HERE" rev-parse HEAD)" == "$SHA" ]] || {
  echo "FAIL: this checkout is at $(git -C "$HERE" rev-parse HEAD), not $SHA" >&2; exit 2; }
STUDY_RUNS="${STUDY_RUNS:-/Users/durso/s5-runs/transport-study}"
mkdir -p "$STUDY_RUNS/slurm/scripts"            # the #SBATCH --output directory
cp "$HERE"/*.sbatch "$STUDY_RUNS/slurm/scripts/"
echo "$SHA" > "$STUDY_RUNS/slurm/scripts/COMMIT"
sb() { sbatch --parsable --kill-on-invalid-dep=yes "$@"; }
case "${START_AT:-setup}" in
  setup) S=$(sb "$HERE/setup.sbatch" "$SHA");                           echo "setup    $S"
         G=$(sb --dependency=afterok:$S "$HERE/gate.sbatch" "$SHA") ;;
  gate)  echo "setup    skipped (START_AT=gate)"
         G=$(sb "$HERE/gate.sbatch" "$SHA") ;;
  *) echo "FAIL: START_AT must be setup or gate" >&2; exit 2 ;;
esac
echo "gate     $G"
K=$(sb --dependency=afterok:$G "$HERE/smoke.sbatch" "$SHA");            echo "smoke    $K"
P=$(sb --dependency=afterok:$K "$HERE/profile.sbatch" "$SHA");          echo "profile  $P"
PREV="afterok:$P"
for grp in ${CAMPAIGN_GROUPS:-g0-priority}; do
  J=$(sb --dependency=afterok:$G,$PREV "$HERE/train.sbatch" "$SHA" "$grp" 0)
  echo "$grp $J"; PREV="afterany:$J"
done
echo "logs: $STUDY_RUNS/slurm/<job-name>-<jobid>.out   queue: squeue -u $USER"

#!/bin/bash
#SBATCH --job-name=ts-train
#SBATCH --partition=pgi15
#SBATCH --nodelist=pgi15-gpu13
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --gres=gpu:4
#SBATCH --time=24:00:00
#SBATCH --output=/Users/durso/s5-runs/transport-study/slurm/%x-%j.out
# ONE TRAINING GROUP: its four arms run concurrently, one allocated GPU each.
#   sbatch slurm/train.sbatch <full sha> <group> [seed, default 0]
# groups: g0-priority (first campaign: transport U20 online, TSS P177 rtrl,
#         alpha-P S5 64/64/2 spatial and full); retained for later:
#         g1-pilot-shallow g2-pilot-s5 g3-shallow-controls g4-matched-reference;
#         g5-clock (transport with fixed clock multipliers beta, control = g0 transport);
#         raw-pilot (RAW WAVEFORM alpha-P S5: full/spatial x per_step/pooled; docs/RAW_AUDIO_PILOT.md)
# - refuses without a PASS gate at the same commit (newest one is used);
# - AUTOMATIC RESUME: if the group directory already exists (time limit, node
#   failure, cancellation), resubmitting the same command continues every
#   unfinished arm from its "last" checkpoint and leaves completed arms alone.
#   A group directory written at another commit is refused, not mixed.
# Output: /Users/durso/s5-runs/transport-study/train-<group>-seed<seed>/
REPO="${REPO:-/Local/durso/final-prospective-s5-transport}"
source "$REPO/slurm/job_env.sh"
GROUP="${2:?usage: sbatch slurm/train.sbatch <full sha> <group> [seed]}"
SEED="${3:-0}"
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "FAIL: seed must be an integer" >&2; exit 2; }
STUDY_RUNS="${STUDY_RUNS:-/Users/durso/s5-runs/transport-study}"
source slurm/find_gate.sh
ROOT="$STUDY_RUNS/train-$GROUP-seed$SEED"
RESUME=0
if [[ -f "$ROOT/run_metadata.txt" ]]; then
  grep -qx "commit=$EXPECTED_COMMIT" "$ROOT/run_metadata.txt" || {
    echo "FAIL: $ROOT was started at another commit; not resuming it" >&2; exit 3; }
  RESUME=1; echo "resuming $ROOT"
elif [[ -e "$ROOT" ]]; then
  echo "FAIL: $ROOT exists without run_metadata.txt; inspect it" >&2; exit 3
fi
GPUS="$(slurm_gpus)"
GROUP="$GROUP" SEED="$SEED" GPUS="$GPUS" RESUME="$RESUME" GATE_ROOT="$GATE_ROOT" \
  bash bin/run_experiments/study_train.sh
echo "==== $GROUP seed $SEED finished $(date -u +%FT%TZ)"

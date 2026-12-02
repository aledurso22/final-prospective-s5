#!/bin/bash
#SBATCH --job-name=ts-smoke
#SBATCH --partition=pgi15
#SBATCH --nodelist=pgi15-gpu13
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --gres=gpu:4
#SBATCH --time=02:00:00
#SBATCH --output=/Users/durso/s5-runs/transport-study/slurm/%x-%j.out
# TRAINING SMOKE TEST of the four g0-priority configurations (batch 32, real data,
# compile -> 3 short epochs -> validation -> checkpoint -> resume == uninterrupted):
#   sbatch slurm/smoke.sbatch <full sha> [group, default g0-priority]
# Refuses without a PASS gate at this commit. Writes
# /Users/durso/s5-runs/transport-study/smoke-<time>-<job>/SMOKE = PASS | FAIL.
REPO="${REPO:-/Local/durso/final-prospective-s5-transport}"
source "$REPO/slurm/job_env.sh"
STUDY_RUNS="${STUDY_RUNS:-/Users/durso/s5-runs/transport-study}"
source slurm/find_gate.sh
GPUS="$(slurm_gpus)" GATE_ROOT="$GATE_ROOT" SMOKE_GROUP="${2:-g0-priority}" \
  bash bin/run_experiments/study_smoke.sh

#!/bin/bash
#SBATCH --job-name=ts-gate
#SBATCH --partition=pgi15
#SBATCH --nodelist=pgi15-gpu13
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=/Users/durso/s5-runs/transport-study/slurm/%x-%j.out
# MANDATORY CORRECTNESS GATE on the GPU Slurm allocates (trains nothing).
#   sbatch slurm/gate.sbatch <full sha>
# Runs bin/run_experiments/study_gate.sh; writes
# /Users/durso/s5-runs/transport-study/gate-<time>-<job>/GATE = PASS | FAIL.
# Training jobs refuse to start without a PASS gate at the same commit.
REPO="${REPO:-/Local/durso/final-prospective-s5-transport}"
source "$REPO/slurm/job_env.sh"
read -r -a G <<< "$(slurm_gpus)"
GPU="${G[0]}" bash bin/run_experiments/study_gate.sh

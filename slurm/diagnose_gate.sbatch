#!/bin/bash
#SBATCH --job-name=ts-diagnose
#SBATCH --partition=pgi15
#SBATCH --nodelist=pgi15-gpu13
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/Users/durso/s5-runs/transport-study/slurm/%x-%j.out
# TARGETED DIAGNOSIS of a failed correctness gate (trains nothing; not a gate):
#   sbatch slurm/diagnose_gate.sbatch <full sha> <failed gate root>
# Reruns only the failed tests (matmul precision "default" vs "highest"), the
# Adam-amplification and memory-slope diagnostics, and the float32 transport
# probe validate. Writes
# /Users/durso/s5-runs/transport-study/diagnose-<time>-<job>/DIAGNOSIS = PASS | FAIL.
# Training still needs a full PASS gate at the same commit (slurm/gate.sbatch).
REPO="${REPO:-/Local/durso/final-prospective-s5-transport}"
source "$REPO/slurm/job_env.sh"
FAILED_GATE="${2:?usage: sbatch slurm/diagnose_gate.sbatch <full sha> <failed gate root>}"
read -r -a G <<< "$(slurm_gpus)"
GPU="${G[0]}" bash bin/run_experiments/study_diagnose.sh "$FAILED_GATE"

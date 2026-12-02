#!/bin/bash
#SBATCH --job-name=ts-profile
#SBATCH --partition=pgi15
#SBATCH --nodelist=pgi15-gpu13
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:4
#SBATCH --time=04:00:00
#SBATCH --output=/Users/durso/s5-runs/transport-study/slurm/%x-%j.out
# RESOURCE PROFILING (trains nothing). Holds all four GPUs so that none of our
# own jobs shares the node while timing; measures on the first one: the
# runner's own training step of each g0-priority arm (the executed streaming /
# reverse implementation, 50 timed steps, XLA temp memory, process peak), then
# the engine micro-benchmarks and the MFCC input statistics.
#   sbatch slurm/profile.sbatch <full sha> [group, default g0-priority]
# Refuses to run without a PASS gate at this commit.
REPO="${REPO:-/Local/durso/final-prospective-s5-transport}"
source "$REPO/slurm/job_env.sh"
STUDY_RUNS="${STUDY_RUNS:-/Users/durso/s5-runs/transport-study}"
source slurm/find_gate.sh
read -r -a G <<< "$(slurm_gpus)"
GPU="${G[0]}" PROFILE_GROUP="${2:-}" bash bin/run_experiments/study_profile.sh

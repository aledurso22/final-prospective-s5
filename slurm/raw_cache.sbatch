#!/bin/bash
#SBATCH --job-name=ts-rawcache
#SBATCH --partition=pgi15
#SBATCH --nodelist=pgi15-gpu13
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=/Users/durso/s5-runs/transport-study/slurm/%x-%j.out
# RAW-WAVEFORM CACHE of the alpha-P-S5 pilot (idempotent; trains nothing):
#   sbatch slurm/raw_cache.sbatch <full sha>
# Decodes the TRAIN and VAL clips of /Local/datasets/GSC (read only) to
# /Local/durso/s5-caches/sc10_raw_speaker_disjoint ((N, 16000, 1) float32,
# training-split standardization). The test audio is never decoded. Refuses
# unless its split file lists equal the MFCC cache's. An existing cache is
# verified, never overwritten. Ends with RAW_CACHE=PASS.
REPO="${REPO:-/Local/durso/final-prospective-s5-transport}"
source "$REPO/slurm/job_env.sh"
DATA_ROOT="${DATA_ROOT:-/Local/datasets/GSC}"
CACHE_ROOT="${CACHE_ROOT:-/Local/durso/s5-caches}"
export PYTHONPATH="$REPO" TMPDIR=/Local/durso/tmp
JAX_PLATFORMS=cpu .venv/bin/python -u -m experiments.raw_audio.prepare_cache \
  --data_root "$DATA_ROOT" --out_root "$CACHE_ROOT" --mfcc_cache "$CACHE_ROOT/sc10_mfcc_speaker_disjoint"

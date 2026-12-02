#!/bin/bash
#SBATCH --job-name=ts-setup
#SBATCH --partition=pgi15
#SBATCH --nodelist=pgi15-gpu13
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=/Users/durso/s5-runs/transport-study/slurm/%x-%j.out
# ENVIRONMENT + DATA SETUP (idempotent; safe to resubmit).
#   sbatch slurm/setup.sbatch <full sha>
# 1. .venv inside the repo from system python3.12; pinned requirements_transport_cuda12.txt
# 2. versions + JAX sees the GPU
# 3. /Local/datasets/GSC (read only) yields exactly the validated splits
# 4. MFCC cache (speaker-disjoint) in /Local/durso/s5-caches; split lists verified
# Ends with SETUP=PASS. A torchaudio failure in step 4 is reported, not hidden.
REPO="${REPO:-/Local/durso/final-prospective-s5-transport}"
source "$REPO/slurm/job_env.sh"
DATA_ROOT="${DATA_ROOT:-/Local/datasets/GSC}"
CACHE_ROOT="${CACHE_ROOT:-/Local/durso/s5-caches}"
export PIP_CACHE_DIR=/Local/durso/pip-cache TMPDIR=/Local/durso/tmp PYTHONPATH="$REPO"
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR" "$CACHE_ROOT"

echo "== 1. venv"
python3 -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
[[ -x .venv/bin/python ]] || python3 -m venv .venv
.venv/bin/python -m pip install --disable-pip-version-check -r requirements_transport_cuda12.txt
.venv/bin/python -m pip check

echo "== 2. versions and GPU"
.venv/bin/python - <<'PY'
import jax, jaxlib, flax, optax, numpy, torch, torchaudio
print("jax", jax.__version__, "jaxlib", jaxlib.__version__, "flax", flax.__version__,
      "optax", optax.__version__, "numpy", numpy.__version__,
      "torch", torch.__version__, "torchaudio", torchaudio.__version__)
want = dict(jax="0.11.1", flax="0.12.9", optax="0.2.8", numpy="2.5.2")
got = dict(jax=jax.__version__, flax=flax.__version__, optax=optax.__version__, numpy=numpy.__version__)
assert got == want, (got, want)
print(jax.devices())
assert jax.default_backend() == "gpu", jax.default_backend()
import jax.numpy as jnp
print("gpu matmul ok", float(jnp.ones((256, 256)).dot(jnp.ones((256, 256)))[0, 0]))
PY

echo "== 3. dataset $DATA_ROOT (read only)"
.venv/bin/python -m experiments.transport.check_dataset --data_root "$DATA_ROOT"

echo "== 4. MFCC cache -> $CACHE_ROOT"
JAX_PLATFORMS=cpu .venv/bin/python -u -m experiments.s5_online.prepare_caches \
  --data_root "$DATA_ROOT" --out_root "$CACHE_ROOT" --schemes speaker_disjoint
.venv/bin/python -m experiments.transport.check_dataset --cache_root "$CACHE_ROOT"

echo "SETUP=PASS commit=$EXPECTED_COMMIT $(date -u +%FT%TZ)"

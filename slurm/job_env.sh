# Preamble of every slurm/*.sbatch job of the transport / TSS / S5 campaign.
# SOURCED on the job node (pgi15-gpu13) by the job itself (never submitted). The job's first
# argument must be the full 40-hex commit; the checkout must be exactly that
# commit with no modified tracked file, or the job stops before doing anything.
set -euo pipefail
: "${REPO:=/Local/durso/final-prospective-s5-transport}"
EXPECTED_COMMIT="${1:-}"
[[ "$EXPECTED_COMMIT" =~ ^[0-9a-f]{40}$ ]] || {
  echo "FAIL: the first job argument must be the full 40-character commit sha" >&2; exit 2; }
export EXPECTED_COMMIT
cd "$REPO"
HEAD_NOW="$(git rev-parse HEAD)"
[[ "$HEAD_NOW" == "$EXPECTED_COMMIT" ]] || {
  echo "FAIL: $REPO is at $HEAD_NOW, not $EXPECTED_COMMIT" >&2
  echo "      run: git -C $REPO fetch origin && git -C $REPO checkout --detach $EXPECTED_COMMIT" >&2; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || {
  echo "FAIL: tracked files of $REPO are modified" >&2; exit 2; }
# JAX ships its own CUDA 12 / cuDNN libraries; a site CUDA on the library path
# can shadow them.
unset LD_LIBRARY_PATH
echo "job ${SLURM_JOB_ID:-none} (${SLURM_JOB_NAME:-}) on $(hostname) commit $EXPECTED_COMMIT"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}  start $(date -u +%FT%TZ)"

slurm_gpus() {   # the GPUs Slurm allocated to this job, space separated
  local v="${CUDA_VISIBLE_DEVICES:-}"
  [[ "$v" =~ ^[0-9]+(,[0-9]+)*$ ]] || {
    echo "FAIL: CUDA_VISIBLE_DEVICES='$v' is not a list of GPU indices" >&2; exit 2; }
  echo "${v//,/ }"
}

#!/bin/bash
# ONE TRAINING GROUP behind its own complete checks, on pgi15-gpu13. Each stage
# starts only if the previous one PASSED (afterok); a failure cancels the rest
# (--kill-on-invalid-dep). Nothing is reinstalled or rebuilt:
#   0 rawcache (raw-* groups only) raw-waveform cache, train + val (1 GPU, <= 4 h)
#   1 gate     the complete correctness gate at this commit  (1 GPU, <= 8 h;
#              raw-* groups: GATE_RAW=1 adds the T = 16000 checks)
#   2 smoke    the group's arms: compile, finite multi-update training,
#              validation, checkpoint/resume                  (4 GPUs, <= 2 h)
#   3 profile  executed-step profiling of the group's arms   (4 GPUs, <= 4 h)
#   4 train    the group, seed SEED                          (4 GPUs, <= 24 h; resubmit to resume)
# The gate is incremental (docs/VALIDATION_PIPELINE.md): it always runs as a job,
# but reuses earlier PASS steps that nothing in the commit range can affect.
# Smoke and profile are NOT submitted again only for an IDENTICAL resubmission:
# a PASS smoke/profile at this exact commit, for this group's exact arms, whose
# recorded environment equals this node's (and the fingerprint of the newest
# PASS gate at this commit). Any new commit or configuration runs them.
# REUSE_STAGES=0 always submits them.
# Run where `sbatch` works and this checkout is readable:
#   bash slurm/submit_group.sh <full sha> <group> [seed, default 0]
set -euo pipefail
SHA="${1:?usage: bash slurm/submit_group.sh <full sha> <group> [seed]}"
GROUP="${2:?usage: bash slurm/submit_group.sh <full sha> <group> [seed]}"
SEED="${3:-0}"
[[ "$SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "FAIL: give the full 40-character sha" >&2; exit 2; }
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "FAIL: seed must be an integer" >&2; exit 2; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ "$(git -C "$HERE" rev-parse HEAD)" == "$SHA" ]] || {
  echo "FAIL: this checkout is at $(git -C "$HERE" rev-parse HEAD), not $SHA" >&2; exit 2; }
# group presets only (study_common.sh also creates its node-local tmp dir: point it elsewhere here)
ARMS="$(STUDY_TMP="$(mktemp -d)" bash -c 'source "$1/../bin/run_experiments/study_common.sh" >/dev/null; group_arms "$2"' _ "$HERE" "$GROUP")"
[[ -n "$ARMS" ]] || { echo "FAIL: unknown group $GROUP (bin/run_experiments/study_common.sh)" >&2; exit 2; }
STUDY_RUNS="${STUDY_RUNS:-/Users/durso/s5-runs/transport-study}"
mkdir -p "$STUDY_RUNS/slurm/scripts"
cp "$HERE"/*.sbatch "$STUDY_RUNS/slurm/scripts/"
echo "$SHA" > "$STUDY_RUNS/slurm/scripts/COMMIT"
echo "group $GROUP: $ARMS"
sb() { sbatch --parsable --kill-on-invalid-dep=yes "$@"; }
if [[ "$GROUP" == raw-* ]]; then
  # raw-waveform groups: build/verify the raw cache first; the gate adds its raw-audio section
  R=$(sb "$HERE/raw_cache.sbatch" "$SHA");                               echo "rawcache $R"
  if [[ "$GROUP" == raw-c* ]]; then   # raw TSS / transport campaign: its own checks (docs/RAW_AUDIO_CAMPAIGN.md)
    SECS="core rawcampaign"   # raw S5 arms (raw-c3) also need the pilot checks study_train.sh requires
    [[ " $ARMS" == *" raw:alpha_p_s5:"* || " $ARMS" == *" raw:native_s5:"* ]] && SECS="core raw rawcampaign"
    G=$(sb --dependency=afterok:$R --export=ALL,GATE_SECTIONS="$SECS" "$HERE/gate.sbatch" "$SHA"); echo "gate     $G ($SECS)"
  else
    G=$(sb --dependency=afterok:$R --export=ALL,GATE_RAW=1 "$HERE/gate.sbatch" "$SHA"); echo "gate     $G (GATE_RAW=1)"
  fi
else
  G=$(sb "$HERE/gate.sbatch" "$SHA");                                    echo "gate     $G"
fi
# identical resubmission? (needs this checkout's venv to fingerprint the environment)
VPY="$HERE/../.venv/bin/python"
prior_stage() {   # prior_stage KIND "NAMES" -> prints the reusable root, else fails
  [[ "${REUSE_STAGES:-1}" == 1 && -x "$VPY" ]] || return 1
  ( cd "$HERE/.." && PYTHONPATH="$PWD" "$VPY" -m experiments.validation.ledger prior-stage \
      --kind "$1" --runs "$STUDY_RUNS" --commit "$SHA" --group "$GROUP" --names "$2" --repo . )
}
arm_names() {     # arm_names SPEC... -> run names
  local s; for s in "$@"; do ( cd "$HERE/.." && PYTHONPATH="$PWD" "$VPY" -m experiments.transport.arms name "$s" ); done | tr '\n' ' '
}
LAST=$G
if [[ -x "$VPY" ]] && SR=$(prior_stage smoke "$(arm_names $ARMS)"); then
  echo "smoke    not resubmitted: $SR passed at this commit, group and environment"
else
  S=$(sb --dependency=afterok:$LAST "$HERE/smoke.sbatch" "$SHA" "$GROUP"); echo "smoke    $S"; LAST=$S
fi
EXTRA="$(STUDY_TMP="$(mktemp -d)" bash -c 'source "$1/../bin/run_experiments/study_common.sh" >/dev/null; group_profile_extra "$2"' _ "$HERE" "$GROUP")"
if [[ -x "$VPY" ]] && PR=$(prior_stage profile "$(arm_names $ARMS $EXTRA)"); then
  echo "profile  not resubmitted: $PR passed at this commit, group and environment"
else
  P=$(sb --dependency=afterok:$LAST "$HERE/profile.sbatch" "$SHA" "$GROUP"); echo "profile  $P"; LAST=$P
fi
T=$(sb --dependency=afterok:$LAST "$HERE/train.sbatch" "$SHA" "$GROUP" "$SEED"); echo "train    $T"
echo "logs: $STUDY_RUNS/slurm/<job-name>-<jobid>.out   queue: squeue -u $USER"

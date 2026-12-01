# Sourced after job_env.sh: sets GATE_ROOT to the newest gate directory under
# $STUDY_RUNS whose GATE is PASS and whose metadata records EXPECTED_COMMIT;
# stops the job if there is none.
GATE_ROOT=""
for g in $(ls -d "$STUDY_RUNS"/gate-* 2>/dev/null | sort -r); do
  if [[ -f "$g/GATE" && "$(cat "$g/GATE")" == PASS ]] \
     && grep -qx "commit=$EXPECTED_COMMIT" "$g/run_metadata.txt" 2>/dev/null; then
    GATE_ROOT="$g"; break
  fi
done
[[ -n "$GATE_ROOT" ]] || {
  echo "FAIL: no PASS gate at $EXPECTED_COMMIT under $STUDY_RUNS (sbatch slurm/gate.sbatch first)" >&2; exit 3; }
export GATE_ROOT
echo "gate: $GATE_ROOT"

#!/bin/bash
# Targeted re-check of a FAILED correctness gate (does not replace the gate;
# trains nothing; never reads the test split). Called by slurm/diagnose_gate.sbatch:
#   GPU=<index> bash bin/run_experiments/study_diagnose.sh <failed gate root>
# Steps (ROOT = $STUDY_RUNS/diagnose-<time>-<job>):
#   env                    devices, versions, precision
#   previous-validate      the failed gate's validate_x32.json failures, printed
#   reproduce-x32-default  the gate's failed float32 tests, matmul precision
#                          "default" (XLA's GPU default, TF32 allowed): expected
#                          to FAIL again if TF32 is the cause      [informational]
#   failed-x32-highest     the same tests at "highest" (what training uses) [required]
#   failed-x64             the gate's failed float64 tests (memory criterion) [required]
#   adam-default/-highest  gate_diagnostic precision: gradient vs update error,
#                          Adam sign-flip amplification   [default informational]
#   memory-x64/-x32        gate_diagnostic memory: slope + intercept per arm [required]
#   validate-x32-highest   the full transport probe validate, float32   [required]
# ROOT/DIAGNOSIS = PASS when every required step passes.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/study_common.sh"
study_require_commit
FAILED_GATE="${1:?usage: study_diagnose.sh <failed gate root>}"
[[ -d "$FAILED_GATE/logs" ]] || { echo "FAIL: $FAILED_GATE/logs does not exist" >&2; exit 1; }
[[ "$GPU" =~ ^[0-9]$ ]] || { echo "FAIL: GPU must be a single index" >&2; exit 1; }
ROOT="$STUDY_RUNS/diagnose-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-nojob}"
[[ ! -e "$ROOT" ]] || { echo "FAIL: $ROOT exists" >&2; exit 1; }
mkdir -p "$ROOT"/{logs,status,out}
study_metadata "$ROOT" "gate diagnosis of $FAILED_GATE, GPU $GPU"
export CUDA_VISIBLE_DEVICES="$GPU" JAX_PLATFORMS=cuda
echo "diagnose -> $ROOT (GPU $GPU) failed gate $FAILED_GATE"

failed_ids() {   # the node ids pytest printed as FAILED in a gate log
  [[ -f "$1" ]] || return 0
  grep -oE '^FAILED [^ ]+' "$1" | cut -d' ' -f2 | sort -u
}
F32=$(failed_ids "$FAILED_GATE/logs/pytest-x32.log")
F64=$(failed_ids "$FAILED_GATE/logs/pytest-x64.log")
printf '%s\n' $F32 > "$ROOT/out/failed_x32.txt"
printf '%s\n' $F64 > "$ROOT/out/failed_x64.txt"
echo "failed tests in the gate: $(echo $F32 | wc -w) float32, $(echo $F64 | wc -w) float64"
PT=("$PY" -m pytest -q -p no:cacheprovider -rfE)

study_step "$ROOT" env "$PY" -c '
import jax, jaxlib, flax, optax, os
print(jax.devices(), [d.device_kind for d in jax.devices()])
print("jax", jax.__version__, "jaxlib", jaxlib.__version__, "flax", flax.__version__, "optax", optax.__version__)
print("JAX_DEFAULT_MATMUL_PRECISION", os.environ.get("JAX_DEFAULT_MATMUL_PRECISION"))
print("XLA_FLAGS", os.environ.get("XLA_FLAGS"))
assert jax.default_backend() == "gpu"'
study_step "$ROOT" previous-validate "$PY" -c '
import json, sys
p = sys.argv[1]
try:
    d = json.load(open(p))
except FileNotFoundError:
    print("no", p); sys.exit(0)
print("passed", d.get("passed"), "matmul_precision", d.get("matmul_precision", "unrecorded (default)"))
for f in d.get("failures", []):
    print(json.dumps(f))
print("training rows:")
for r in d.get("training", []):
    print(json.dumps(r))' "$FAILED_GATE/probe/validate_x32.json"

if [[ -n "$F32" ]]; then
  study_step "$ROOT" reproduce-x32-default env JAX_ENABLE_X64=0 JAX_DEFAULT_MATMUL_PRECISION=default \
    "${PT[@]}" --junitxml="$ROOT/out/x32_default.xml" $F32
  study_step "$ROOT" failed-x32-highest env JAX_ENABLE_X64=0 JAX_DEFAULT_MATMUL_PRECISION=highest \
    "${PT[@]}" --junitxml="$ROOT/out/x32_highest.xml" $F32
fi
if [[ -n "$F64" ]]; then
  study_step "$ROOT" failed-x64 env JAX_ENABLE_X64=1 JAX_DEFAULT_MATMUL_PRECISION=highest \
    "${PT[@]}" --junitxml="$ROOT/out/x64.xml" $F64
fi
for prec in default highest; do
  study_step "$ROOT" "adam-$prec" env JAX_ENABLE_X64=0 JAX_DEFAULT_MATMUL_PRECISION=$prec \
    "$PY" -u -m experiments.transport.gate_diagnostic precision --cache "$DISJOINT" \
    --out "$ROOT/out/precision_$prec.json"
done
for tag in x64 x32; do
  x=$([[ $tag == x64 ]] && echo 1 || echo 0)
  study_step "$ROOT" "memory-$tag" env JAX_ENABLE_X64=$x JAX_DEFAULT_MATMUL_PRECISION=highest \
    "$PY" -u -m experiments.transport.gate_diagnostic memory --out "$ROOT/out/memory_$tag.json"
done
study_step "$ROOT" validate-x32-highest env JAX_ENABLE_X64=0 "$PY" -u -m experiments.transport.probe \
  validate --require_gpu --matmul_precision highest --cache "$DISJOINT" --out "$ROOT/out/validate_x32.json"

OPTIONAL=" env previous-validate reproduce-x32-default adam-default "
DIAG=PASS
echo "==== diagnosis (required steps decide; [info] steps only explain)"
for s in "$ROOT"/status/*; do
  n="$(basename "$s")"; v="$(cat "$s")"
  if [[ "$OPTIONAL" == *" $n "* ]]; then printf '%-28s %s [info]\n' "$n" "$v"
  else printf '%-28s %s\n' "$n" "$v"; [[ "$v" == PASS ]] || DIAG=FAIL; fi
done
"$PY" - "$ROOT/out" <<'EOF' | tee "$ROOT/out/summary.txt"
import json, os, sys
o = sys.argv[1]
for prec in ("default", "highest"):
    p = os.path.join(o, f"precision_{prec}.json")
    if not os.path.exists(p):
        continue
    d = json.load(open(p))
    print(f"-- {prec} ({d['device']}): grad_rel  update_rel  pipeline_rel  unstable_frac  "
          f"unstable_share  stable_update_rel  max/bound")
    for r in d["rows"]:
        print(f"   {r['arm']:24s} {r['grad_rel']:.2e}  {r['update_rel']:.2e}  {r['pipeline_rel']:.2e}  "
              f"{r['sign_unstable_fraction']:.2e}  {r['sign_unstable_share_of_update_diff']:.2f}  "
              f"{(r['update_rel_stable_entries'] or 0):.2e}  {r['max_update_diff_over_bound']:.2f}")
for tag in ("x64", "x32"):
    p = os.path.join(o, f"memory_{tag}.json")
    if not os.path.exists(p):
        continue
    print(f"-- memory {tag}: slope/(input+map)  reverse slope/input  intercepts (stream, reverse)")
    for r in json.load(open(p))["rows"]:
        print(f"   {r['arm']:24s} {r.get('streaming_slope_over_input_and_map', float('nan')):.2f}  "
              f"{r.get('reverse_slope_over_input_frame', float('nan')):.1f}  "
              f"{r.get('streaming_intercept_bytes', float('nan')):.3g}  {r.get('reverse_intercept_bytes', float('nan')):.3g}")
EOF
echo "$DIAG" > "$ROOT/DIAGNOSIS"
echo "DIAGNOSIS=$DIAG  root=$ROOT"
[[ "$DIAG" == PASS ]] || { echo "a required step failed at matmul precision highest: inspect $ROOT/logs" >&2; exit 1; }

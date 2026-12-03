# Incremental validation: reusing gate results without weakening them

Status: implemented and tested on CPU (`tests/test_validation_ledger.py`); not yet run on the cluster.

## 1. What changes and what does not

The GPU gate (`bin/run_experiments/study_gate.sh`, 40–46 minutes) used to repeat every step for every commit. It now **reuses** a step only when that step, with the identical command and in the identical environment, already **passed**, and nothing it depends on has changed since.

These do not change:
- what each check computes;
- every tolerance;
- `GATE` is still PASS only if every step's status is PASS;
- training still refuses without a PASS gate at its exact commit.

A reused step's original evidence (log, JSON, integration outputs) is copied into the new gate directory. It is marked with `validation/reused/<step>.json`, which names the source gate, the source commit and the ledger record. `check-gate` (`experiments/s5_online/report.py`) verifies every marker:
- the source step is a PASS in its source gate;
- it was reused for this commit;
- the step's own status is PASS.

The gate summary prints `RAN` or `REUSED <gate> @ <commit>` for every step.

**Overrides:**
- `GATE_FULL=1` runs every step, as before.
- `dataset`, `gpu` and `raw-dataset` (cheap checks of the node, device and caches) always run.

## 2. How a step is reused

Every step that runs is executed under a tracer (`experiments/validation/hook/sitecustomize.py`, enabled only by `VALIDATION_TRACE_DIR`). It is then recorded in the ledger `$STUDY_RUNS/validation-ledger/`:
- `records.jsonl` is append-only, one line per executed or reused step;
- `traces/<id>.json.gz` holds the merged trace.

### What the trace records, per Python process (every child inherits the environment)

- **Code executed.** Every repository code object that started, as (file, qualified name, first line). On Python ≥ 3.12 this uses `sys.monitoring` PY_START with `DISABLE`: one callback per code object per process. Older Pythons fall back to `sys.setprofile`. A module's `<module>` code marks the file as **loaded**.
- **Files read** (audit hook), below the repository or a watched root:
  - watched roots: the caches, the dataset, the gate root, `$STUDY_RUNS`;
  - not recorded here: Python source opened by the import system (covered by code executed), and reads for warning or traceback display;
  - recorded as a whole-file dependency: source read as text (inspect, linecache).
- **Directories listed.** Import-system and pytest-collection walks are excluded.
- **Subprocesses:**
  - Python children record themselves.
  - A shell child makes the step depend on every `bin/`, `slurm/` and `.sh` file.
  - `git` beyond read-only queries makes the step depend on the whole tree. Read-only queries are `rev-parse`, `status`, `diff`, `log` and similar: provenance and launcher guards, on a checkout the gate requires to be clean and at `EXPECTED_COMMIT`.
  - A child started **without** the trace environment marks the trace **incomplete**, so the step is never reused.
  - A process that did not reach its exit handler also leaves the trace incomplete.

### Reuse conditions

Step S is reused at commit N only if **all** of the following hold. Otherwise it runs.

1. **Same command.** An executed PASS record of S exists with the identical command key: the argv, with the gate root and repository paths normalised. It was written by the same validation version, and its trace is complete.
2. **Same environment.** The fingerprint is identical (`experiments/validation/fingerprint.py`):
   - Python version;
   - the sha256 of the full installed package list (jax, jaxlib, the CUDA/cuDNN wheels, flax, optax, numpy, …);
   - machine, CPU model, GPU names and driver;
   - every `JAX_`, `XLA_`, `TF_`, `NVIDIA_`, `CUDA_`, `OMP_`, `MKL_` and `OPENBLAS_` variable, plus `PYTHONHASHSEED`, `SC_CACHE` and `WANDB_MODE`. The device index and the compilation-cache path are excluded.
3. **Full-validation policy** (`experiments/validation/policy.py`). The range from the record's commit to N changes no line of:
   - a **kernel file**: S5 / αP-S5 layers, scans, init, norm and model; the transport lines and classifier; TSS; the structured RTRL engine; the streaming training engine; `s5/online`; `s5/pooled_online.py`;
   - a **kernel function** of the runner: model construction, objective, loss, optimizer, train/eval/hybrid/streaming steps, update, initialisation;
   - a **full-validation file**: `conftest.py`, pytest/pyproject/setup configuration, requirements and lock files, `*.pth`, `sitecustomize`, `slurm/job_env.sh`, and this validation machinery itself.

   If any of these changed, **nothing** recorded before that change is reused. Every step reruns, which is the previous full gate.
4. **Nothing the step depends on changed.** The changed lines are mapped to the old file's syntax tree (`experiments/validation/impact.py`):
   - A changed line inside a function body belongs to that function. The step depends on it if the step executed it.
   - Module-level code, class bodies, and def headers (decorators, signatures, defaults) belong to the enclosing scope. They count as soon as the file was loaded.
   - Insertions are anchored to both neighbouring lines.
   - The step also depends on: any changed, deleted or retyped file it loaded or read; a file added or removed in a directory it listed; and the shell and git rules above.
   - Anything that does not parse counts as changed.
5. **Same inputs.**
   - Every data file it read outside the repository is unchanged: size and sha256 up to 8 MiB, otherwise size and mtime.
   - Every directory it listed there has the same entries.
   - Every input it read from the gate root (written by an earlier step, for example the state x64 reads from x32) has the same sha256 now.
6. **Evidence available.** The evidence files still exist in the source gate.

**Uncertainty resolves to "run".** That covers an unknown commit, a decision error, a missing record or trace, and more than 5,000 external inputs.

## 3. What can no longer be skipped

- **Shared kernels or gradient implementations changed:** full gate (condition 3).
- **Smoke test** (`slurm/submit_group.sh`): always submitted for a new commit or a new group or configuration. It is skipped only for an identical resubmission, which requires all of:
  - a PASS smoke at this exact commit, for this group's exact arm names;
  - recorded GPU names and driver equal to this node's;
  - this node's software and hardware fingerprint equal to that of the newest PASS gate at this commit.
- **Profile:** the same rule, with the group's profiled arms plus `resources` and `inputs`.
- `REUSE_STAGES=0` always submits both.

## 4. Gate layout (step registry)

The gate is a list of sections; each section calls `gate_step NAME COMMAND...`.
- `core` (default): `dataset`, `gpu`, one pytest step per test file and precision (`pytest-x64-<file>`, `pytest-x32-<file>`), `s5-gradcheck-x64/x32`, `transport-validate-x64/x32`, and `integration-<arm>` for every arm.
- `raw` (`GATE_RAW=1`): `raw-dataset`, `raw-pilot-check-x32/x64`, and the raw-pilot integration steps.

Splitting pytest by file runs exactly the same tests with the same flags. It lets a change in one test file rerun that file only. `logs/pytest-x64.log` and `pytest-x32.log` are still written, as concatenations, for `study_diagnose.sh`.

**Adding checks for a new campaign:**
1. Define `section_<name>() { gate_step <stable-step-name> <command...>; ...; }` in `study_gate.sh`.
2. Request it with `GATE_SECTIONS="core <name>"`, for example `sbatch --export=ALL,GATE_SECTIONS="core raw <name>" slurm/gate.sbatch <sha>`, or map a group prefix to it in `slurm/submit_group.sh`, as `raw-*` maps to `GATE_RAW=1`.
3. Step names must be unique and stable: the name and the exact command are the ledger key.
4. Register any new shared kernel or gradient implementation in `policy.py`, in the same commit. `test_policy_paths_exist` checks that the list matches the tree.

## 5. Commands

    # laptop or node: what would run vs be reused at NEW (environment assumed identical,
    # data/evidence not checked unless --check-data / --env-json)
    python -m experiments.validation.ledger plan --repo . --commit <NEW> --ledger <ledger dir>
    python -m experiments.validation.ledger policy          # the kernel / full-validation lists
    GATE_FULL=1 sbatch slurm/gate.sbatch <sha>              # force everything (export GATE_FULL)

## 6. Validation of the mechanism

**Unit tests** (`tests/test_validation_ledger.py`) use throw-away git repositories and real traced subprocesses. They cover:
- the executed set, including decorated functions, and the reads;
- identical commit, so reused with a marker and evidence;
- a change in an unexecuted function, so reused;
- a change in an executed function or a decorated function, so the step runs;
- a module-level constant or class attribute change, so the step runs;
- doc and unrelated new files, so reused;
- a kernel file change, or an added `conftest.py`, so the full gate runs;
- a software or variable environment change, so the step runs;
- a change to an external data file, or to a tracked file the step read, so the step runs;
- a different command, a failed step, or an untraced child (incomplete trace), so the step runs;
- a traced Python child, which is merged;
- an input from the gate root written by an earlier step;
- scope attribution: signature, nested header, one-line def, class body;
- kernel-function granularity in the runner;
- smoke and profile reuse only at the identical commit, group and environment;
- `check-gate` verifying reuse markers;
- that every listed kernel path exists.

**CPU demonstration** (laptop, the gate's step commands without the GPU flags, real MFCC cache):

| scenario | steps reused / recorded | why the rest ran |
|---|---|---|
| a6f65d4 → 6269e52 (raw pilot: runner input plumbing) | 0 / 17 | FULL: kernel functions `init_everything`, `input_shape` of the runner changed |
| 6269e52 → 6269e52 (identical resubmission) | 18 / 18 | — (408 s of CPU steps → 1.4 s) |
| doc-only commit | 18 / 18 | — |
| a new test file | 18 / 18 | — (the gate runs explicit test files) |
| arms grammar addition (`arms.py`, +16 lines) | 16 / 18 | the two test files that execute `arms.parse` (`test_raw_audio_pilot`, `test_transport_clock_scale`) |
| new raw campaign (`s5/pooled_online.py` added, `s5/streaming_training.py` and runner kernels changed) | 0 / 18 | FULL: kernel files and functions changed |

The integration traces confirm what each step reads: `manifest.json`, `train_x/y.npy` and `val_x/y.npy` of the cache. **No test-split file is opened.**

Tracing overhead: `pytest tests/test_transport_core.py` took 18.1 s without the tracer and 17.8 s with it (within noise). Recording a step takes ≤ 1 s, and a reuse decision about 0.1 s.

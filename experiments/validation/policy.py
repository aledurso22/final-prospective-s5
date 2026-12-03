"""FULL-VALIDATION POLICY: shared numerical kernels and gradient implementations.

A step's earlier PASS is never reused across a commit range that changes any
line of a kernel file or kernel function below, whatever the trace says: the
user's rule "retain full validation whenever shared numerical kernels or
gradient implementations change". Files matching FULL_FILES (test/runtime
configuration and this validation machinery itself) have the same effect.
Checks (probes, pilot_check, the tests) are not kernels: a change there reruns
exactly the steps that executed or read them.
"""
from __future__ import annotations

import fnmatch

KERNEL_FILES = (
    # S5 / alpha-P S5 layers, scans, initialisation, normalisation, model
    "s5/rawat_s5.py", "s5/rawat_model.py", "s5/ssm.py", "s5/ssm_init.py", "s5/layers.py",
    "s5/seq_model.py", "s5/norm.py",
    # transport lines and their classifier / exact streaming gradient
    "s5/transport/*.py",
    # TSS memory, structured RTRL engine
    "s5/tss/*.py", "s5/structured/*.py",
    # streaming training implementations, online estimators / objectives,
    # exact online gradients of pooled objectives
    "s5/streaming_training.py", "s5/online/*.py", "s5/pooled_online.py",
    # fixed causal acoustic front end (its arithmetic feeds every front-end arm)
    "s5/acoustic_frontend.py",
)
# A NEW shared numerical kernel or gradient implementation must be added here in
# the commit that introduces it (tests/test_validation_ledger.py checks that
# every listed path exists or is a pattern).

#: gradient, loss, optimizer, model-construction and step functions of the
#: runner (function granularity: other runner functions, e.g. argument parsing
#: and reporting, are ordinary code)
KERNEL_FUNCTIONS = {
    "experiments/gp/rawat_benchmark.py": (
        "ssm_kwargs", "build_model", "objective_loss", "make_optimizer", "loss_and_logits",
        "train_step", "_group_of", "exact_group_mask", "hybrid_train_step", "eval_step",
        "evaluate_split", "model_options", "apply_update", "streaming_train_step",
        "make_step", "canonical_state", "init_everything", "input_shape",
    ),
}

FULL_FILES = (
    "conftest.py", "*/conftest.py", "pytest.ini", "pyproject.toml", "setup.cfg", "tox.ini",
    "setup.py", "requirements*.txt", "*/requirements*.txt", "*.lock", "*.pth",
    "sitecustomize.py", "*/sitecustomize.py", "usercustomize.py",
    "experiments/validation/*", "experiments/validation/*/*",
    "slurm/job_env.sh",
)


def is_kernel_file(path):
    return any(fnmatch.fnmatchcase(path, p) for p in KERNEL_FILES)


def is_full_file(path):
    return any(fnmatch.fnmatchcase(path, p) for p in FULL_FILES)


def describe():
    return dict(kernel_files=list(KERNEL_FILES),
                kernel_functions={k: list(v) for k, v in KERNEL_FUNCTIONS.items()},
                full_files=list(FULL_FILES))

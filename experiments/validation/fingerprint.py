"""Environment fingerprint and file fingerprints (hostname-independent).

software  Python version and implementation, the sha256 of every installed
          distribution name==version (the venv's full package list, which
          includes jax, jaxlib, the CUDA/cuDNN wheels, flax, optax, numpy)
hardware  machine, CPU model, and the sorted (GPU name, driver) of every GPU
          nvidia-smi reports (indices dropped: identical boards are equal)
variables every JAX_/XLA_/TF_/NVIDIA_/CUDA_/OMP_/MKL_/OPENBLAS_ variable and
          PYTHONHASHSEED, SC_CACHE, WANDB_MODE (the gate's exported settings), except paths and device selection that do not change
          numerics (JAX_COMPILATION_CACHE_DIR, CUDA_VISIBLE_DEVICES)
"""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import os
import platform
import re
import subprocess
import sys

_VARS = re.compile(r"^(JAX_|XLA_|TF_|NVIDIA_|CUDA_|OMP_|MKL_|OPENBLAS_|PYTHONHASHSEED$"
                   r"|SC_CACHE$|WANDB_MODE$)")
_IGNORED_VARS = {"JAX_COMPILATION_CACHE_DIR", "CUDA_VISIBLE_DEVICES"}


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                              text=True, timeout=10).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _gpus():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return ["none"]
    if r.returncode != 0:
        return ["none"]
    return sorted({l.strip() for l in r.stdout.splitlines() if l.strip()})


def software():
    dists = sorted({f"{(d.metadata['Name'] or '').lower()}=={d.version}" for d in md.distributions()})
    key = {}
    for name in ("jax", "jaxlib", "flax", "optax", "numpy", "torch", "torchaudio", "pytest"):
        try:
            key[name] = md.version(name)
        except md.PackageNotFoundError:
            key[name] = None
    return dict(python=sys.version.split()[0], implementation=platform.python_implementation(),
                distributions_sha256=hashlib.sha256("\n".join(dists).encode()).hexdigest(),
                n_distributions=len(dists), key_versions=key)


def hardware():
    return dict(machine=platform.machine(), cpu=_cpu_model(), gpus=_gpus())


def variables(environ=None):
    environ = os.environ if environ is None else environ
    return {k: environ[k] for k in sorted(environ) if _VARS.match(k) and k not in _IGNORED_VARS}


def environment():
    return dict(software=software(), hardware=hardware(), variables=variables())


def file_stat(path, hash_limit=8 << 20):
    st = os.stat(path)
    out = dict(size=st.st_size, mtime_ns=st.st_mtime_ns)
    if st.st_size <= hash_limit:
        out["sha256"] = sha256_file(path)
    return out


def same_file(path, rec):
    try:
        now = file_stat(path, hash_limit=rec["size"] if "sha256" in rec else -1)
    except OSError:
        return False
    if now["size"] != rec["size"]:
        return False
    if "sha256" in rec:
        return now.get("sha256") == rec["sha256"]
    return now["mtime_ns"] == rec["mtime_ns"]

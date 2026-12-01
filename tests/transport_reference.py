"""Build and call the ORIGINAL transport learner (C++), executed as an oracle.

The user's validated multi-line study lives outside this repository:

    TRANSPORT_REFERENCE_ROOT=~/Documents/Codex/2026-11-30/new-chat/work/transport_tss_cpu

Its sources are compiled into a temporary directory (the original tree is
never written to) after their SHA-256 digests are checked against the
versions validated here. `transport_step.hpp` carries the fused h/l/w write
of writephase/b/phase_final12/transport_full.cpp (sha256 e376a932...).
"""
import ctypes as ct
import hashlib
import os
import subprocess
from pathlib import Path

import numpy as np

ROOT = os.environ.get("TRANSPORT_REFERENCE_ROOT")
SOURCES = {
    "transport_step.hpp": "12a4a0899e508cb1b186ce9b78d5138b3b0fd8605b8b1e4596abfaad86e3d754",
    "kernels.cpp": "f3c6510440ef2b4edba8bed1f026ca6840beecf41598eed84a2ac5e2ccd86a66",
    "ad_reference.cpp": "36a56b96e575224e5ea5886644fa81471f0f3f7bacc9d00f5ac214732cb9b40c",
    "vendor/writephase/b/phase_final12/transport_full.cpp":
        "e376a932ab213bee642c49c7704af214cc59c9b3f4377196a825f4da879c1444",
}
D = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
I = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")


def check_sources(root=ROOT):
    bad = {}
    for name, want in SOURCES.items():
        got = hashlib.sha256((Path(root) / name).read_bytes()).hexdigest()
        if got != want:
            bad[name] = got
    if bad:
        raise RuntimeError(f"reference sources differ from the validated versions: {bad}")


class Reference:
    def __init__(self, build_dir, root=ROOT):
        check_sources(root)
        root, build_dir = Path(root), Path(build_dir)
        build_dir.mkdir(parents=True, exist_ok=True)
        libs = {}
        for src in ("kernels.cpp", "ad_reference.cpp"):
            so = build_dir / (Path(src).stem + ".so")
            subprocess.run(["c++", "-O2", "-std=c++17", "-shared", "-fPIC",
                            "-I", str(root), str(root / src), "-o", str(so)], check=True)
            libs[src] = ct.CDLL(str(so))
        self._eval = libs["kernels.cpp"].evaluate
        self._eval.argtypes = [D, D, I, D, D] + [ct.c_int] * 8 + [D, D]
        self._eval.restype = None
        self._feat = libs["kernels.cpp"].features
        self._feat.argtypes = [D, D] + [ct.c_int] * 4 + [D, D]
        self._feat.restype = None
        self._ad = libs["ad_reference.cpp"].reference
        self._ad.argtypes = [D, D, I, D, D] + [ct.c_int] * 6 + [D, D]
        self._ad.restype = ct.c_longlong

    def features(self, theta, x, frozen=False):
        """x (T, 3) raw zero-sum frames -> features, responses (T, U, 24)."""
        theta = np.ascontiguousarray(theta, np.float64)
        x = np.ascontiguousarray(x, np.float64)
        T, U = x.shape[0], theta.size
        out, der = np.zeros((T, U, 24)), np.zeros((T, U, 24))
        self._feat(theta, x, T, U, int(frozen), 0, out, der)
        return out, der

    def evaluate(self, p, x, n, y, m, U, H, rule, frozen=False):
        """rule 1 exact historical, 2 current-write-only, 3 BPTT. -> (out, grad)."""
        out, g = np.zeros_like(y), np.zeros_like(p)
        self._eval(p, x, n, y, m, len(n), x.shape[1], 0, U, H, rule, int(frozen), 0, out, g)
        return out, g

    def ad(self, p, x, n, y, m, U, H, frozen=False):
        out, g = np.zeros_like(y), np.zeros_like(p)
        self._ad(p, x, n, y, m, len(n), x.shape[1], U, H, int(frozen), 0, out, g)
        return out, g


def zero_sum_frames(rng, count, T):
    """The archive's sensory frames (data.frames): de-meaned, unit RMS."""
    x = rng.normal(size=(count, T, 3))
    x -= x.mean(-1, keepdims=True)
    x /= np.sqrt(np.mean(x * x, -1, keepdims=True) + 1e-12)
    return np.ascontiguousarray(x)

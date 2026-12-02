"""Run the numerical tests at the matmul precision TRAINING uses.

The runner (`experiments/gp/rawat_benchmark.py --matmul_precision`, default
"highest") trains at full float32 matmul precision. XLA's default on Ampere /
Ada GPUs (RTX 4090) allows TF32 for float32 matmuls (about 10 mantissa bits),
a precision no training run uses; the first GPU gate (2fdbb77, 2026-12-02)
failed its float32 suites under that default. An explicit
JAX_DEFAULT_MATMUL_PRECISION in the environment is respected, so the TF32
behaviour can still be reproduced on purpose (slurm/diagnose_gate.sbatch).
"""
import os

import jax

if not os.environ.get("JAX_DEFAULT_MATMUL_PRECISION"):
    jax.config.update("jax_default_matmul_precision", "highest")


def pytest_report_header(config):
    return (f"jax_default_matmul_precision={jax.config.jax_default_matmul_precision} "
            f"backend={jax.default_backend()} x64={jax.config.jax_enable_x64}")

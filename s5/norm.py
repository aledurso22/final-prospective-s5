"""The LayerNorm of every causal-LayerNorm arm (S5 blocks and final norm,
transport and TSS readouts).

Mathematically this is flax's `nn.LayerNorm()` (epsilon 1e-6, scale and bias,
the same parameter tree). It evaluates the variance in two passes,
E[(x - mu)^2], instead of flax's default single-pass E[x^2] - E[x]^2
(`use_fast_variance=True`).

Why. LayerNorm's input cotangent is a difference of two O(1/sigma) terms. When
the features are few, the true value is small, e.g. eps / (d^2 + eps)^(3/2)
for two features with d = (a - b)/2. In float32, the single-pass variance's
rounding is then large relative to that value. Measured on the 1-cell TSS
readout (two features, Re h and Im h), against float64:
- feature cotangent error 5.1e-2 single-pass, 1.6e-5 two-pass;
- in float64 the two forms agree to 8e-11.
This is what made the reverse-mode reference miss the exact streaming RTRL
gradient (4e-3 to 5e-3 relative) in tests/test_structured.py, GPU gate
2026-12-02. The streaming engines' own LayerNorm (`s5.structured.rtrl._ln`)
has always been two-pass.
"""
from flax import linen as nn


def layer_norm():
    return nn.LayerNorm(use_fast_variance=False)

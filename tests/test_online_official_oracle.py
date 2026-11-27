"""Our causal S5 layer against the official PyTorch S5 layer (executed, not copied).

The official prospective-rqf code is CC BY-NC-SA 4.0 and lives OUTSIDE this
repository. It is imported from a pinned checkout only when RQF_OFFICIAL_ROOT
points to it; otherwise this module is skipped.

    RQF_OFFICIAL_ROOT=~/Documents/rqf-official/prospective-rqf JAX_ENABLE_X64=1 \
        JAX_PLATFORMS=cpu python -m pytest tests/test_online_official_oracle.py -q

Checks, for native S5, Rawat alpha-P-S5 (decay_gain) and P-S5 (direct): forward
output, full-BPTT gradients, and the official TBPTT(1) spatial-only gradients
against our stop-gradient-carry surrogate. The official layer runs in float32 /
complex64, so agreement is at float32 level.
"""
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from s5.online import network as N

ROOT = os.environ.get("RQF_OFFICIAL_ROOT")
PINNED = "d4bc09aa1c35a37a1e58deac71a85e39f20731e1"
X64 = jax.config.read("jax_enable_x64")
# The oracle compares a float64 reference against the official float32 layer.
# With BOTH sides in float32, pole gradients differ by up to 0.45% relative
# (summation order through near-cancelling terms; measured 2026-11-27), which
# is recorded in docs/S5_ONLINE_LEARNING.md rather than hidden by a loose tolerance.
pytestmark = [pytest.mark.skipif(not ROOT, reason="RQF_OFFICIAL_ROOT not set"),
              pytest.mark.skipif(not X64, reason="float64 reference against official float32")]

MODES = {"none": dict(prospective_input=False, clip_eigs=False),
         "alpha": dict(prospective_input=True, prospective_mode="decay_gain", clip_eigs=True),
         "direct": dict(prospective_input=True, prospective_mode="direct", clip_eigs=False)}
NAMES = {"Lambda_re": "Lambda_re", "Lambda_im": "Lambda_im", "B_re": "B_re", "B_im": "B_im",
         "C_re": "C_re", "C_im": "C_im", "D": "D", "log_step": "log_step",
         "glu_W": "out2.weight", "glu_b": "out2.bias"}


@pytest.fixture(scope="module")
def official():
    root = Path(ROOT).expanduser()
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    assert head == PINNED, f"official checkout is at {head}, expected the pinned {PINNED}"
    sys.path.insert(0, str(root))
    import torch
    from rqf_models.backbones.s5.layer import S5Layer
    return torch, S5Layer


def _ours(layer, x, w, cfg, spatial):
    def body(c, xt):
        c = jax.lax.stop_gradient(c) if spatial else c
        c, out = N.layer_step(layer, c, xt, cfg)
        return c, out - xt                          # the S5Layer output (no residual)
    _, g = jax.lax.scan(body, N.init_carry(cfg, x.dtype)[0], x)
    return (g * w).sum(), g


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("spatial", [False, True])
def test_layer_matches_official(official, mode, spatial):
    torch, S5Layer = official
    H, P, T = 4, 4, 11
    cfg = N.NetConfig(d_model=H, n_modes=P, n_layers=1, norm="none",
                      prospective=mode, clip_eigs=MODES[mode]["clip_eigs"])
    layer = N.init_params(jax.random.PRNGKey(5), cfg)["layers"][0]
    x = jax.random.normal(jax.random.PRNGKey(6), (T, H))
    w = jax.random.normal(jax.random.PRNGKey(7), (T, H))

    torch.manual_seed(0)
    ref = S5Layer(d_model=H, d_state=2 * P, blocks=1, use_parallel_scan=True,
                  scan_grad_mode="tbptt1" if spatial else "full", **MODES[mode])
    with torch.no_grad():
        for ours, theirs in NAMES.items():
            ref.get_parameter(theirs).copy_(torch.tensor(np.asarray(layer[ours]), dtype=torch.float32))
    xt = torch.tensor(np.asarray(x), dtype=torch.float32)[None]
    out = ref(xt)
    (out * torch.tensor(np.asarray(w), dtype=torch.float32)[None]).sum().backward()

    (loss, g), grads = jax.value_and_grad(_ours, has_aux=True)(layer, x, w, cfg, spatial)
    np.testing.assert_allclose(out[0].detach().numpy(), np.asarray(g), rtol=2e-4, atol=2e-5)
    for ours, theirs in NAMES.items():
        a = np.asarray(grads[ours]).ravel()
        b = ref.get_parameter(theirs).grad.numpy().ravel().astype(np.float64)
        rel = np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12)
        assert rel < 5e-4, (mode, spatial, ours, rel)

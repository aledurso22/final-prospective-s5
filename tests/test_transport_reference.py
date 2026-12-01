"""The JAX transport port against the ORIGINAL C++ learner (executed, not copied).

    TRANSPORT_REFERENCE_ROOT=~/Documents/Codex/2026-11-30/new-chat/work/transport_tss_cpu \
        JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -m pytest tests/test_transport_reference.py -q

Checks, all in float64 against the original double-precision code:
  * forward features R and exact steering responses b w (`features`), including
    the frozen-profile control, at the archive length (45) and at T = 161;
  * the complete gradient (steering angles AND the ReLU head) of the archive's
    masked half-MSE objective with variable lengths and several scored reads:
      JAX exact online (custom VJP, w register)  vs C++ rule 1 (exact historical),
      JAX AD through the two-register program    vs C++ rule 3 (optimised BPTT)
                                                  and the independent scalar-AD tape,
      JAX current-write-only                     vs C++ rule 2 (approximate control).
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from s5.transport import line as TL
from tests import transport_reference as REF

X64 = jax.config.read("jax_enable_x64")
pytestmark = [pytest.mark.skipif(not REF.ROOT, reason="TRANSPORT_REFERENCE_ROOT not set"),
              pytest.mark.skipif(not X64, reason="float64 parity with the float64 original")]


@pytest.fixture(scope="module")
def ref(tmp_path_factory):
    return REF.Reference(tmp_path_factory.mktemp("transport_ref"))


def _xy(x, U):
    X, Y = TL.archived_coordinates(jnp.asarray(x))
    return jnp.repeat(X[:, None], U, 1), jnp.repeat(Y[:, None], U, 1)


@pytest.mark.parametrize("U,T,frozen", [(1, 45, False), (1, 45, True), (4, 161, False),
                                        (3, 161, True), (8, 161, False)])
def test_features_and_responses_match_original(ref, U, T, frozen):
    rng = np.random.default_rng(100 + U + T)
    x = REF.zero_sum_frames(rng, 1, T)[0]
    theta = rng.uniform(-np.pi, np.pi, U)
    out, der = ref.features(theta, x, frozen)
    feat, resp = TL.run(jnp.asarray(theta), *_xy(x, U), registers=3, frozen=frozen)
    np.testing.assert_allclose(feat, out, rtol=0, atol=1e-13)
    np.testing.assert_allclose(resp, der, rtol=0, atol=1e-13)
    assert np.abs(out).max() > .1 and np.abs(der).max() > .1


def _archived_loss(p, x, n, y, m, U, H, rule, frozen):
    """The archive's ReLU head and masked half-MSE (kernels.cpp `head`), in JAX."""
    F = 24 * U
    theta, W = p[:U], p[U:U + H * F].reshape(H, F)
    b, v, o = p[U + H * F:U + H * F + H], p[U + H * F + H:U + H * F + 2 * H], p[-1]
    denom = jnp.maximum(m.sum(), 1.)
    total = 0.
    for row in range(x.shape[0]):
        feat = TL.bank(theta, *_xy(x[row], U), rule=rule, frozen=frozen)     # (T, U, 24)
        r = feat.reshape(x.shape[1], F)
        pred = o + jax.nn.relu(r @ W.T + b) @ v
        live = jnp.arange(x.shape[1]) < n[row]
        total = total + jnp.sum(jnp.where(live, m[row] * (pred - y[row]) ** 2, 0.))
    return .5 * total / denom


def _dataset(rng, B, T, reads):
    x = REF.zero_sum_frames(rng, B, T)
    n = rng.integers(max(reads, T // 2), T + 1, B).astype(np.int32)
    y, m = rng.normal(size=(B, T)), np.zeros((B, T))
    for i, L in enumerate(n):
        m[i, rng.choice(L, size=reads, replace=False)] = rng.uniform(.5, 1.5, reads)
    return x, n, y, m


@pytest.mark.parametrize("U,H,T,frozen", [(1, 6, 45, False), (2, 6, 45, True),
                                          (4, 5, 45, False), (2, 4, 161, False)])
def test_full_gradient_matches_original(ref, U, H, T, frozen):
    rng = np.random.default_rng(7 * U + H + T)
    x, n, y, m = _dataset(rng, 3, T, reads=4)
    P = U + H * (24 * U + 2) + 1
    p = rng.normal(size=P) * .4
    p[:U] = rng.uniform(-np.pi, np.pi) + 2 * np.pi * np.arange(U) / U
    _, g1 = ref.evaluate(p, x, n, y, m, U, H, 1, frozen)
    _, g2 = ref.evaluate(p, x, n, y, m, U, H, 2, frozen)
    _, g3 = ref.evaluate(p, x, n, y, m, U, H, 3, frozen)
    _, gad = ref.ad(p, x, n, y, m, U, H, frozen)
    J = {rule: np.asarray(jax.grad(_archived_loss)(jnp.asarray(p), x, n, y, m, U, H, rule, frozen))
         for rule in TL.RULES}
    scale = np.abs(g3).max()
    for name, mine, theirs in [("online vs rule1", J["online"], g1), ("full vs rule3", J["full"], g3),
                               ("full vs scalar AD", J["full"], gad),
                               ("current vs rule2", J["current"], g2)]:
        assert np.abs(mine - theirs).max() < 1e-12 * max(1., scale), name
    # the exact rule really is exact, and the current-write-only control really is not
    assert np.abs(J["online"] - J["full"]).max() < 1e-12 * max(1., scale)
    assert np.abs(J["current"][:U] - J["full"][:U]).max() > 1e-6 * np.abs(J["full"][:U]).max()

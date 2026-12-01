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


# -- the two sensory maps, on inputs the archive never used --------------------------

import os

from s5.transport import model as TMOD
from s5.tss import model as TSSM

CACHE = os.environ.get("SC_CACHE")


def _mfcc(n=2, T=161):
    if CACHE:
        X = np.load(os.path.join(CACHE, "train_x.npy"), mmap_mode="r")
        return np.asarray(X[:n], np.float64)
    return np.random.default_rng(5).normal(size=(n, T, 20))


def _planar_cases(input_map, U=4):
    """(X, Y) per line (T, U): projected MFCC, plus near-zero, exact-zero and
    unit-radius frames and constant padding."""
    x = _mfcc(2)
    P = np.asarray(TMOD.make_projection(input_map, 0, U, 20, jnp.float64))
    scale = TL.disc_scale(x, P) if input_map == "disc" else None
    cases = []
    for seq in x:
        X, Y = TL.project(jnp.asarray(seq), jnp.asarray(P), input_map, scale)
        cases.append((np.asarray(X), np.asarray(Y)))
    X, Y = cases[0]
    Xs, Ys = X.copy(), Y.copy()
    Xs[:20], Ys[:20] = 1e-9 * Xs[:20], 1e-9 * Ys[:20]          # near-zero leading frames
    Xs[0], Ys[0] = 0., 0.                                       # exact zero first frame
    Xs[60:70], Ys[60:70] = Xs[59], Ys[59]                       # constant padding
    r = np.hypot(Xs[100:110], Ys[100:110])
    Xs[100:110], Ys[100:110] = Xs[100:110] / r, Ys[100:110] / r   # unit radius
    cases.append((Xs, Ys))
    return cases


@pytest.mark.parametrize("input_map", ["disc", "unit_circle"])
def test_both_sensory_maps_match_original_per_line(ref, input_map):
    U = 4
    theta = np.random.default_rng(1).uniform(-np.pi, np.pi, U)
    for X, Y in _planar_cases(input_map, U):
        assert np.hypot(X, Y).max() <= 1 + 1e-12
        for u in range(U):
            frames = REF.encode_xy(X[:, u], Y[:, u])
            out, der = ref.features(theta[u:u + 1], frames)
            Xa, Ya = TL.archived_coordinates(jnp.asarray(frames))
            f, r = TL.run(jnp.asarray(theta[u:u + 1]), Xa[:, None], Ya[:, None], 3)
            np.testing.assert_allclose(f, out, rtol=0, atol=1e-13)
            np.testing.assert_allclose(r, der, rtol=0, atol=1e-13)


@pytest.mark.parametrize("input_map", ["disc", "unit_circle"])
def test_complete_gradients_on_mapped_mfcc_match_original(ref, input_map):
    """Rules 1/2/3 and the scalar AD tape, with real (or MFCC-like) mapped inputs
    of one line shared by the bank, near-zero onset included."""
    U, H = 3, 5
    cases = _planar_cases(input_map, 1)
    x = np.stack([REF.encode_xy(X[:, 0], Y[:, 0]) for X, Y in cases])
    B, T = x.shape[:2]
    rng = np.random.default_rng(11)
    n = np.array([T, T - 17, T][:B], np.int32)
    y, m = rng.normal(size=(B, T)), np.zeros((B, T))
    for i, L in enumerate(n):
        m[i, rng.choice(L, 6, replace=False)] = 1.
    P = U + H * (24 * U + 2) + 1
    p = rng.normal(size=P) * .4
    p[:U] = rng.uniform(-np.pi, np.pi) + 2 * np.pi * np.arange(U) / U
    g = {k: ref.evaluate(p, x, n, y, m, U, H, k)[1] for k in (1, 2, 3)}
    gad = ref.ad(p, x, n, y, m, U, H)[1]
    J = {r: np.asarray(jax.grad(_archived_loss)(jnp.asarray(p), x, n, y, m, U, H, r, False))
         for r in TL.RULES}
    s = max(1., np.abs(g[3]).max())
    assert np.abs(J["online"] - g[1]).max() < 1e-12 * s
    assert np.abs(J["full"] - g[3]).max() < 1e-12 * s
    assert np.abs(J["full"] - gad).max() < 1e-12 * s
    assert np.abs(J["current"] - g[2]).max() < 1e-12 * s


# -- TSS against the archive's general-input and quotient kernels --------------------

def _tss_params(rng, M, H, d=3):
    tau = np.exp(rng.uniform(0, np.log(100), M))
    cells = np.zeros((M, 8))
    cells[:, 0], cells[:, 1] = np.log(tau), tau * rng.uniform(-.8, .8, M)
    cells[:, 2:2 + 2 * d] = rng.normal(size=(M, 2 * d)) * np.sqrt(tau[:, None] / 3)
    head = rng.normal(size=H * (2 * M + 2) + 1) * .3
    return np.concatenate([cells.ravel(), head])


def _tss_loss(p, x, n, y, mask, M, H, rule, terminal):
    cells = p[:8 * M].reshape(M, 8)
    mem = dict(log_tau=cells[:, 0], omega=cells[:, 1], W=cells[:, 2:8].reshape(M, 3, 2))
    wb = 8 * M
    Wh = p[wb:wb + 2 * M * H].reshape(H, 2 * M)
    b, v, o = p[wb + 2 * M * H:wb + 2 * M * H + H], p[wb + 2 * M * H + H:wb + 2 * M * H + 2 * H], p[-1]
    total = 0.
    for row in range(x.shape[0]):
        h = TSSM.memory(mem, x[row], rule)
        pred = o + jax.nn.relu(TSSM.features(h) @ Wh.T + b) @ v           # (T,)
        if terminal:
            total = total + .5 * (pred[n[row] - 1] - y[row]) ** 2 / x.shape[0]
        else:
            live = jnp.arange(x.shape[1]) < n[row]
            total = total + .5 * jnp.sum(jnp.where(live, mask[row] * (pred - y[row]) ** 2, 0.))
    return total if terminal else total / jnp.maximum(mask.sum(), 1.)


@pytest.mark.parametrize("M,H,T", [(6, 6, 21), (4, 10, 45), (5, 7, 161)])
def test_tss_matches_general_input_and_literal_kernels(ref, M, H, T):
    rng = np.random.default_rng(M * H + T)
    x = np.ascontiguousarray(rng.normal(size=(5, T, 3)))      # general (not zero-sum) input
    n = rng.integers(T // 2, T + 1, 5).astype(np.int32)
    y = rng.normal(size=5)
    p = _tss_params(rng, M, H)
    out_d, g_d = ref.tss_deferred(p, x, n, y, M, H)
    out_l, g_l = ref.tss_literal(p, x, n, y, M, H)
    g = np.asarray(jax.grad(_tss_loss)(jnp.asarray(p), x, n, y, None, M, H, "rtrl", True))
    s = max(1., np.abs(g_l).max())
    assert np.abs(g - g_d).max() < 1e-11 * s and np.abs(g - g_l).max() < 1e-11 * s
    gs = np.asarray(jax.grad(_tss_loss)(jnp.asarray(p), x, n, y, None, M, H, "spatial", True))
    assert np.abs(gs[:8 * M] - g[:8 * M]).max() > 1e-6 * np.abs(g[:8 * M]).max()


def test_tss_matches_quotient_kernel_with_dense_reads(ref):
    M, H, T = 5, 6, 45
    rng = np.random.default_rng(3)
    x = REF.zero_sum_frames(rng, 4, T)
    n = rng.integers(20, T + 1, 4).astype(np.int32)
    y, m = rng.normal(size=(4, T)), np.zeros((4, T))
    for i, L in enumerate(n):
        m[i, rng.choice(L, 7, replace=False)] = 1.
    p = _tss_params(rng, M, H)
    _, gq = ref.tss_quotient(p, x, n, y, m, M, H)
    g = np.asarray(jax.grad(_tss_loss)(jnp.asarray(p), x, n, y, m, M, H, "rtrl", False))
    assert np.abs(g - gq).max() < 1e-11 * max(1., np.abs(gq).max())

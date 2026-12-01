"""Independent 12-cell prospective transport lines, ported without change.

Source of truth (not copied here, executed as an oracle by the tests):

  transport_tss_cpu/transport_step.hpp   fused h/l/w write, `clock_at`
  writephase/b/phase_final12/transport_full.cpp   (sha256 e376a932..., mode 1)

Each line u carries a 12-cell field with three registers per cell,

  h      the transported payload,
  l      = h_theta / K            (first sensitivity; it is PART of the forward
                                   computation, because the public features use it),
  w      = K h + h_thetatheta / K (historical steering credit; never read forward),

with K = 8. Public features R = a h + b l with a = (cos phi, sin phi),
b = (-sin phi, cos phi), phi = K theta + chi, and the exact identity
dR/dtheta = b w. chi is the launch angle of the line's first input frame.

The update is explicit in the cells: cell k reads the OLD values of cells k-1,
k, k+1 (and the boundary inflow for k = 0, zero outflow gradient at k = 11),
so the 12-cell loop of the C++ source is vectorised here without reordering
any arithmetic that matters (each cell's expression is evaluated in the same
operand order).

Learning rules exposed by `bank`:

  "full"     plain reverse-mode AD through the two-register (h, l) program:
             full BPTT of the identical architecture. w is not computed.
  "online"   exact historical steering credit: the custom VJP returns
             theta_bar = sum_t <R_bar_t, b w_t>. No reverse pass in time.
  "current"  the archive's APPROXIMATE current-write-only control (rule 2):
             the response omits the transported w; still no reverse pass.

The sensory inputs (X, Y) are fixed (no gradient is returned to them): the
validated identity concerns independent lines and their steering parameters,
not learned input projections or stacked transport layers.
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

NC = 12          #: cells per line
WIND = 8.0       #: K, the steering winding of the public orientation
STRENGTH = 0.52  #: clock modulation strength (mode 1 of transport_full.cpp)
WIDTH = 1.52     #: clock normaliser
FROZEN_C = 0.6   #: fixed reconstruction Courant number of the frozen control
FEATURES = 2 * NC
RULES = ("full", "online", "current")


def clock(theta, X, Y, frozen=False):
    """`clock_at` of transport_step.hpp (historical=False). Returns 9 coefficients."""
    s = STRENGTH
    ax = jnp.cos(theta) * X + jnp.sin(theta) * Y
    bx = -jnp.sin(theta) * X + jnp.cos(theta) * Y
    c = (1. + s * ax) / WIDTH
    d = s * bx / WIDTH
    dd = -s * ax / WIDTH
    A = (c - 1) * (c - 2) / 6
    C = (c * c - 1) / 6
    sa = (3 * c * c - 6 * c + 2) / 6
    sc = (3 * c * c - 1) / 6
    wa, wc = c * A, c * C
    dwa, dwc = d * sa, d * sc
    ddwa, ddwc = (c - 1) * d * d + sa * dd, c * d * d + sc * dd
    if frozen:
        A0 = (FROZEN_C - 1) * (FROZEN_C - 2) / 6
        C0 = (FROZEN_C * FROZEN_C - 1) / 6
        wa, wc, dwa, dwc, ddwa, ddwc = c * A0, c * C0, d * A0, d * C0, dd * A0, dd * C0
    return c, wa, wc, d, dwa, dwc, dd, ddwa, ddwc


def payload(X):
    """Original cubic sensory payload."""
    return X * (1. - .2 * X * X)


def _shift_in(first, F):
    """[first, F[0], ..., F[NC-2]] along the cell axis (axis -2)."""
    return jnp.concatenate([first[..., None, :], F[..., :-1, :]], axis=-2)


def step(field, q, ac, as_, px, py, lastx, lasty, registers=3):
    """One tick of `transport_step<Hist>` for a batch of lines.

    field (..., NC, registers): h, l and (registers == 3) w. q: `clock` tuple,
    each (...). Returns (new field, feature (..., 24), response (..., 24) or None).
    registers == 3 gives the exact response b w; registers == 2 gives the
    current-write-only response (Hist = false in the C++ source).
    """
    c, wa, wc, d, dwa, dwc, dd, ddwa, ddwc = (jnp.asarray(v)[..., None, None] for v in q)
    zero = jnp.zeros_like(px)
    bprev = jnp.stack([ac * px + as_ * py, -as_ * px + ac * py, zero][:registers], -1)
    bmean = jnp.stack([.5 * (bprev[..., 0] + ac * lastx + as_ * lasty),
                       .5 * (bprev[..., 1] - as_ * lastx + ac * lasty), zero][:registers], -1)
    F = field
    now = F
    ra = jnp.concatenate([F[..., 1:, :] - F[..., :-1, :], jnp.zeros_like(F[..., :1, :])], -2)
    prev = _shift_in(bprev, F)
    lc = prev - now
    prev_mean = _shift_in(bmean, F)
    prev_A = _shift_in(jnp.zeros_like(bprev), ra)
    prev_C = _shift_in(jnp.zeros_like(bprev), lc)
    delta = prev_mean - now
    dA = prev_A - ra
    dC = prev_C - lc
    cw = now + c * delta + wa * dA + wc * dC
    am = d * delta[..., :2] + dwa * dA[..., :2] + dwc * dC[..., :2]
    cr = dd[..., 0] * delta[..., 0] + ddwa[..., 0] * dA[..., 0] + ddwc[..., 0] * dC[..., 0]
    h = cw[..., 0]
    l = cw[..., 1] + am[..., 0] / WIND
    z = 2. * am[..., 1] + cr / WIND
    if registers == 3:
        z = z + cw[..., 2]
        new = jnp.stack([h, l, z], -1)
    else:
        new = jnp.stack([h, l], -1)
    a_, s_ = ac[..., None], as_[..., None]
    feature = jnp.stack([a_ * h - s_ * l, s_ * h + a_ * l], -1).reshape(*h.shape[:-1], FEATURES)
    response = jnp.stack([-s_ * z, a_ * z], -1).reshape(*h.shape[:-1], FEATURES)
    return new, feature, response


def run(theta, X, Y, registers=3, frozen=False):
    """Scan a bank of U lines over one sequence.

    theta (U,), X, Y (T, U) fixed sensory coordinates. Returns features
    (T, U, 24) and responses (T, U, 24) (current-write-only when registers=2).
    """
    T, U = X.shape
    chi = jnp.arctan2(Y[0], X[0])
    phi = WIND * theta + chi
    ac, as_ = jnp.cos(phi), jnp.sin(phi)
    PX, PY = payload(X), payload(Y)
    field0 = jnp.zeros((U, NC, registers), X.dtype)

    def body(carry, inp):
        field, lx, ly = carry
        x, y, px, py = inp
        q = clock(theta, x, y, frozen)
        field, f, r = step(field, q, ac, as_, px, py, lx, ly, registers)
        return (field, px, py), (f, r)

    _, (feat, resp) = jax.lax.scan(body, (field0, PX[0], PY[0]), (X, Y, PX, PY))
    return feat, resp


def _features_full(theta, X, Y, frozen):
    return run(theta, X, Y, registers=2, frozen=frozen)[0]


def _make_credit_rule(registers):
    @partial(jax.custom_vjp, nondiff_argnums=(3,))
    def bank(theta, X, Y, frozen):
        return run(theta, X, Y, registers=2, frozen=frozen)[0]

    def fwd(theta, X, Y, frozen):
        feat, resp = run(theta, X, Y, registers=registers, frozen=frozen)
        return feat, (resp, X, Y)

    def bwd(frozen, res, g):
        resp, X, Y = res
        theta_bar = jnp.einsum("tuj,tuj->u", g, resp)
        # fixed sensory inputs: no gradient is claimed for them
        return theta_bar, jnp.zeros_like(X), jnp.zeros_like(Y)

    bank.defvjp(fwd, bwd)
    return bank


_ONLINE = _make_credit_rule(3)
_CURRENT = _make_credit_rule(2)


def bank(theta, X, Y, rule="online", frozen=False):
    """Public features (T, U, 24) whose theta-gradient follows `rule`."""
    if rule == "full":
        return _features_full(theta, X, Y, frozen)
    if rule == "online":
        return _ONLINE(theta, X, Y, frozen)
    if rule == "current":
        return _CURRENT(theta, X, Y, frozen)
    raise ValueError(f"rule must be one of {RULES}")


# -- sensory maps ----------------------------------------------------------------

def archived_coordinates(x):
    """The archive's map of a zero-sum three-channel frame to (X, Y)."""
    return .7071067811865475 * x[..., 0], .408248290463863 * (x[..., 1] - x[..., 2])


INPUT_MAPS = ("unit_circle",)


def project(x, P, input_map="unit_circle", floor=1e-20):
    """Fixed per-line projection of a (T, n_in) sequence to (X, Y) of shape (T, U).

    P (U, 2, n_in) is a constant. "unit_circle" normalises each projected frame
    to unit length, which is exactly the sensory domain of every validated
    archive task (per-frame de-meaned, unit-RMS three-channel frames lie on the
    unit circle in (X, Y)), so the Courant number stays in [0.48/1.52, 1].
    """
    if input_map != "unit_circle":
        raise ValueError(f"input_map must be one of {INPUT_MAPS}")
    v = jnp.einsum("uan,tn->tua", P, x)
    v = v / jnp.maximum(jnp.sqrt(jnp.sum(v * v, -1, keepdims=True)), floor)
    return v[..., 0], v[..., 1]


def init_theta(key, U, dtype=jnp.float32):
    """Archive multi-line initialisation: equally spaced, one shared random offset."""
    off = jax.random.uniform(key, (), dtype, -jnp.pi, jnp.pi)
    return off + 2 * jnp.pi * jnp.arange(U, dtype=dtype) / U


def init_projection(key, U, n_in, dtype=jnp.float32):
    """Fixed Gaussian projections, one 2 x n_in map per line (never trained)."""
    return jax.random.normal(key, (U, 2, n_in), dtype) / jnp.sqrt(n_in)

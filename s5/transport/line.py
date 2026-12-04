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

Clock multiplier (optional, `beta`): a FIXED per-line constant beta_u in (0, 1]
scales the writing clock, c -> beta c. Its steering derivatives scale with it
(d -> beta d, dd -> beta dd: beta does not depend on theta), and every other
coefficient (A, C, sa, sc, wa, wc and their derivatives) is the SAME function
of the scaled (c, d, dd) as before, so the three registers remain the exact
theta-derivatives and dR/dtheta = b w holds unchanged. Equivalently the clock
normaliser becomes WIDTH / beta. beta = None is the original learner, bit for bit
(the multiplication is skipped, not applied with 1).

Formation mode "log_clock_gain" (optional, `alpha` given): the trainable
per-line parameter is a log clock gain delta (initialised 0) instead of the
steering angle. The clock reads the input along the FROZEN initial angle alpha
(the original learner's initial theta) and the gain scales it,

    c = beta e^delta (1 + .52 (X cos alpha + Y sin alpha)) / 1.52,
    dc/ddelta = d^2c/ddelta^2 = c,

and the public orientation keeps phi = K (alpha + delta) + chi. The three
registers are then the exact delta-derivatives (l = h_delta / K,
w = K h + h_deltadelta / K: phi depends on delta with the same slope K, and
every clock coefficient is the same function of (c, d, dd) with d = dd = c), so
dR/ddelta = b w and the online / current / full rules carry over unchanged.
Stable bounds (`log_gain_bounds`): beta e^delta <= 1 keeps c <= 1, the
validated Courant domain, for every |(X, Y)| <= 1; the lower bound keeps the
nominal memory 12 x 1.52 / (beta e^delta) ticks within the sequence. delta is
projected onto them after every update (as TSS's log-tau clip), so the forward
pass never clips. At delta = 0 the clock and the payload register h equal the
original learner's; l and w differ (the parameter differs), so the initial
public representation is NOT the original's.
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


def clock(theta, X, Y, frozen=False, beta=None):
    """`clock_at` of transport_step.hpp (historical=False). Returns 9 coefficients.

    beta: optional fixed per-line clock multiplier (broadcast like theta),
    c = beta (1 + s ax) / WIDTH; see the module docstring."""
    s = STRENGTH
    ax = jnp.cos(theta) * X + jnp.sin(theta) * Y
    bx = -jnp.sin(theta) * X + jnp.cos(theta) * Y
    c = (1. + s * ax) / WIDTH
    d = s * bx / WIDTH
    dd = -s * ax / WIDTH
    if beta is not None:
        if frozen:
            raise ValueError("the frozen-profile control is defined for beta = 1 only")
        c, d, dd = beta * c, beta * d, beta * dd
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


FORMATIONS = ("steering", "log_clock_gain")


def gain_clock(delta, alpha, X, Y, beta=None):
    """The clock of formation mode log_clock_gain (module docstring): `clock`'s
    9 coefficients with c = beta e^delta (1 + s (X cos alpha + Y sin alpha)) / WIDTH
    and its delta-derivatives d = dd = c. alpha: the frozen angle."""
    s = STRENGTH
    ax = jnp.cos(alpha) * X + jnp.sin(alpha) * Y
    g = jnp.exp(delta)
    if beta is not None:
        g = beta * g
    c = g * ((1. + s * ax) / WIDTH)
    d = dd = c
    A = (c - 1) * (c - 2) / 6
    C = (c * c - 1) / 6
    sa = (3 * c * c - 6 * c + 2) / 6
    sc = (3 * c * c - 1) / 6
    wa, wc = c * A, c * C
    dwa, dwc = d * sa, d * sc
    ddwa, ddwc = (c - 1) * d * d + sa * dd, c * d * d + sc * dd
    return c, wa, wc, d, dwa, dwc, dd, ddwa, ddwc


def log_gain_bounds(beta, T):
    """Per-line (lo, hi) bounds of delta: beta e^delta in [NC WIDTH / T, 1]
    (upper: c <= 1 for |(X, Y)| <= 1; lower: nominal memory NC WIDTH / (beta e^delta)
    <= T ticks). beta: tuple of U floats (None entries = 1); T: ticks per sequence."""
    import math
    lo_gain = NC * WIDTH / T
    if lo_gain >= 1:
        raise ValueError(f"T = {T} ticks is shorter than the line's minimum memory")
    return tuple((math.log(lo_gain / b), -math.log(b)) for b in beta)


def memory_ticks(delta, beta=None):
    """Nominal memory of each line, NC / c at X = Y = 0 (ticks for the payload to
    cross the 12 cells), and its range over |(X, Y)| <= 1 along alpha."""
    g = jnp.exp(delta) if beta is None else jnp.asarray(beta) * jnp.exp(delta)
    nominal = NC * WIDTH / g
    return nominal, nominal / (1. + STRENGTH), nominal / (1. - STRENGTH)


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


def run(theta, X, Y, registers=3, frozen=False, beta=None, unroll=1, alpha=None):
    """Scan a bank of U lines over one sequence.

    theta (U,), X, Y (T, U) fixed sensory coordinates, beta (U,) optional fixed
    clock multipliers. Returns features (T, U, 24) and responses (T, U, 24)
    (current-write-only when registers=2). unroll: `lax.scan` unrolling, an
    execution option only (the same tick, the same order; 1 = no unrolling).
    alpha (U,): formation mode log_clock_gain (theta is then delta, the log
    clock gain; alpha the frozen angle); None = the original learner.
    """
    T, U = X.shape
    chi = jnp.arctan2(Y[0], X[0])
    if alpha is not None:
        if frozen:
            raise ValueError("the frozen-profile control is defined for the steering formation")
        phi = WIND * (alpha + theta) + chi
    else:
        phi = WIND * theta + chi
    ac, as_ = jnp.cos(phi), jnp.sin(phi)
    PX, PY = payload(X), payload(Y)
    field0 = jnp.zeros((U, NC, registers), X.dtype)

    def body(carry, inp):
        field, lx, ly = carry
        x, y, px, py = inp
        q = (clock(theta, x, y, frozen, beta) if alpha is None
             else gain_clock(theta, alpha, x, y, beta))
        field, f, r = step(field, q, ac, as_, px, py, lx, ly, registers)
        return (field, px, py), (f, r)

    _, (feat, resp) = jax.lax.scan(body, (field0, PX[0], PY[0]), (X, Y, PX, PY),
                                   unroll=unroll)
    return feat, resp


def conventional_step(field, q, px, py, lastx, lasty):
    """One tick of the CONVENTIONAL two-payload comparator: the two sensor
    payloads (px, py) are transported as two plain fields through the identical
    12-cell scheme, clock c(theta, X, Y) and inflow rule as `step`. It equals
    `step` with the orientation fixed at phi = 0 (a = (1, 0), b = (0, 1)) and
    WITHOUT the steering-sensitivity coupling am / K of the second register:
    no polarisation, so theta acts through the clock only. field (..., NC, 2);
    returns (new field, feature (..., 24) = (h_x, h_y) per cell)."""
    c, wa, wc = (jnp.asarray(v)[..., None, None] for v in q[:3])
    bprev = jnp.stack([px, py], -1)
    bmean = jnp.stack([.5 * (px + lastx), .5 * (py + lasty)], -1)
    F = field
    now = F
    ra = jnp.concatenate([F[..., 1:, :] - F[..., :-1, :], jnp.zeros_like(F[..., :1, :])], -2)
    prev = _shift_in(bprev, F)
    lc = prev - now
    prev_mean = _shift_in(bmean, F)
    prev_A = _shift_in(jnp.zeros_like(bprev), ra)
    prev_C = _shift_in(jnp.zeros_like(bprev), lc)
    new = now + c * (prev_mean - now) + wa * (prev_A - ra) + wc * (prev_C - lc)
    return new, new.reshape(*new.shape[:-2], FEATURES)


def conventional_run(theta, X, Y, beta=None, unroll=1):
    """Scan the conventional comparator: features (T, U, 24). Plain autodiff of
    this function is its (full BPTT) gradient."""
    T, U = X.shape
    PX, PY = payload(X), payload(Y)

    def body(carry, inp):
        field, lx, ly = carry
        x, y, px, py = inp
        field, f = conventional_step(field, clock(theta, x, y, False, beta), px, py, lx, ly)
        return (field, px, py), f

    _, feat = jax.lax.scan(body, (jnp.zeros((U, NC, 2), X.dtype), PX[0], PY[0]), (X, Y, PX, PY),
                           unroll=unroll)
    return feat


def conventional_tangent_step(field, sens, q, px, py, lastx, lasty):
    """One tick of the conventional comparator together with its EXACT steering
    tangent sens = d field / d theta (forward mode; nothing indexed by time).

    The comparator's update is linear in the field, with theta entering only
    through the clock coefficients (c, wa, wc):

        F' = F + c delta(F) + wa dA(F) + wc dC(F)        (inflow from the payloads)
        S' = S + c delta0(S) + wa dA0(S) + wc dC0(S)     (no inflow: payloads are fixed)
               + d delta(F) + dwa dA(F) + dwc dC(F)

    with d, dwa, dwc = dc/dtheta, dwa/dtheta, dwc/dtheta exactly as `clock` returns
    them (also under a fixed beta). The field and feature are those of
    `conventional_step` (called unchanged, so the forward pass is bit-identical).
    Returns (new field, new sens, feature (..., 24), response (..., 24) =
    d feature / d theta)."""
    new, feature = conventional_step(field, q, px, py, lastx, lasty)
    c, wa, wc, d, dwa, dwc = (jnp.asarray(v)[..., None, None] for v in q[:6])

    def parts(F, bprev, bmean):
        ra = jnp.concatenate([F[..., 1:, :] - F[..., :-1, :], jnp.zeros_like(F[..., :1, :])], -2)
        lc = _shift_in(bprev, F) - F
        delta = _shift_in(bmean, F) - F
        dA = _shift_in(jnp.zeros_like(bprev), ra) - ra
        dC = _shift_in(jnp.zeros_like(bprev), lc) - lc
        return delta, dA, dC

    bprev = jnp.stack([px, py], -1)
    bmean = jnp.stack([.5 * (px + lastx), .5 * (py + lasty)], -1)
    delta, dA, dC = parts(field, bprev, bmean)
    zero = jnp.zeros_like(bprev)
    s_delta, s_dA, s_dC = parts(sens, zero, zero)
    sens = (sens + c * s_delta + wa * s_dA + wc * s_dC
            + d * delta + dwa * dA + dwc * dC)
    return new, sens, feature, sens.reshape(*sens.shape[:-2], FEATURES)


def conventional_run_tangent(theta, X, Y, beta=None, unroll=1):
    """Features (T, U, 24) of `conventional_run` and their exact theta-tangents
    (T, U, 24), in one forward sweep."""
    T, U = X.shape
    PX, PY = payload(X), payload(Y)

    def body(carry, inp):
        field, sens, lx, ly = carry
        x, y, px, py = inp
        field, sens, f, r = conventional_tangent_step(
            field, sens, clock(theta, x, y, False, beta), px, py, lx, ly)
        return (field, sens, px, py), (f, r)

    z = jnp.zeros((U, NC, 2), X.dtype)
    _, (feat, resp) = jax.lax.scan(body, (z, z, PX[0], PY[0]), (X, Y, PX, PY),
                                   unroll=unroll)
    return feat, resp


@partial(jax.custom_vjp, nondiff_argnums=(4,))
def _conventional_online(theta, X, Y, beta, unroll=1):
    return conventional_run(theta, X, Y, beta, unroll)


def _conventional_online_fwd(theta, X, Y, beta, unroll):
    feat, resp = conventional_run_tangent(theta, X, Y, beta, unroll)
    return feat, (resp, X, Y, beta)


def _conventional_online_bwd(unroll, res, g):
    resp, X, Y, beta = res
    # fixed sensory inputs and fixed clock multipliers: no gradient is claimed
    return (jnp.einsum("tuj,tuj->u", g, resp), jnp.zeros_like(X), jnp.zeros_like(Y),
            None if beta is None else jnp.zeros_like(beta))


_conventional_online.defvjp(_conventional_online_fwd, _conventional_online_bwd)

#: learning rules of the conventional comparator: "full" = autodiff (BPTT) of
#: `conventional_run`; "online" = its exact forward tangent (custom VJP, no
#: reverse pass in time; the same gradient as "full")
CONVENTIONAL_RULES = ("full", "online")


def conventional_bank(theta, X, Y, rule="full", beta=None, unroll=1):
    """Conventional features (T, U, 24) whose theta-gradient follows `rule`."""
    if rule == "full":
        return conventional_run(theta, X, Y, beta, unroll)
    if rule == "online":
        return _conventional_online(theta, X, Y, beta, unroll)
    raise ValueError(f"conventional rule must be one of {CONVENTIONAL_RULES}")


def _features_full(theta, X, Y, frozen, beta=None, unroll=1, alpha=None):
    return run(theta, X, Y, registers=2, frozen=frozen, beta=beta, unroll=unroll,
               alpha=alpha)[0]


def _make_credit_rule(registers):
    @partial(jax.custom_vjp, nondiff_argnums=(3, 5))
    def bank(theta, X, Y, frozen, beta, unroll=1, alpha=None):
        return run(theta, X, Y, registers=2, frozen=frozen, beta=beta, unroll=unroll,
                   alpha=alpha)[0]

    def fwd(theta, X, Y, frozen, beta, unroll, alpha):
        feat, resp = run(theta, X, Y, registers=registers, frozen=frozen, beta=beta,
                         unroll=unroll, alpha=alpha)
        return feat, (resp, X, Y, beta, alpha)

    def bwd(frozen, unroll, res, g):
        resp, X, Y, beta, alpha = res
        theta_bar = jnp.einsum("tuj,tuj->u", g, resp)
        # fixed sensory inputs, clock multipliers and frozen angles: no gradient
        return (theta_bar, jnp.zeros_like(X), jnp.zeros_like(Y),
                None if beta is None else jnp.zeros_like(beta),
                None if alpha is None else jnp.zeros_like(alpha))

    bank.defvjp(fwd, bwd)
    return bank


_ONLINE = _make_credit_rule(3)
_CURRENT = _make_credit_rule(2)


def bank(theta, X, Y, rule="online", frozen=False, beta=None, unroll=1, alpha=None):
    """Public features (T, U, 24) whose theta-gradient follows `rule`.
    beta (U,): optional fixed clock multipliers (None = the original clock).
    unroll: scan unrolling (execution only; 1 = the original program).
    alpha (U,): formation mode log_clock_gain (theta = delta); None = original."""
    if alpha is not None:
        if rule == "full":
            return _features_full(theta, X, Y, frozen, beta, unroll, alpha)
        if rule == "online":
            return _ONLINE(theta, X, Y, frozen, beta, unroll, alpha)
        if rule == "current":
            return _CURRENT(theta, X, Y, frozen, beta, unroll, alpha)
        raise ValueError(f"rule must be one of {RULES}")
    if rule == "full":
        return _features_full(theta, X, Y, frozen, beta, unroll)
    if rule == "online":
        return _ONLINE(theta, X, Y, frozen, beta, unroll)
    if rule == "current":
        return _CURRENT(theta, X, Y, frozen, beta, unroll)
    raise ValueError(f"rule must be one of {RULES}")


def parse_clock_scale(spec, lines):
    """'1/2' -> every line 1/2; '1,1/2,1/4,1/8' -> line u gets entry u mod 4
    (interleaved, so every group spans the equally spaced initial angles).
    Returns a tuple of `lines` floats in (0, 1], or None for spec None."""
    if spec is None:
        return None
    from fractions import Fraction
    vals = [Fraction(v.strip()) for v in str(spec).split(",") if v.strip()]
    if not vals or lines % len(vals):
        raise ValueError(f"clock scale {spec!r}: need 1 value or a number of values "
                         f"dividing lines={lines}")
    if any(not (0 < v <= 1) for v in vals):
        raise ValueError(f"clock scale {spec!r}: every beta must lie in (0, 1] "
                         "(c = beta c_original stays inside the validated c <= 1)")
    return tuple(float(vals[u % len(vals)]) for u in range(lines))


# -- sensory maps ----------------------------------------------------------------

def archived_coordinates(x):
    """The archive's map of a zero-sum three-channel frame to (X, Y)."""
    return .7071067811865475 * x[..., 0], .408248290463863 * (x[..., 1] - x[..., 2])


INPUT_MAPS = ("disc", "unit_circle")


def project(x, P, input_map="unit_circle", scale=None, floor=1e-20):
    """Fixed per-line projection of a (T, n_in) sequence to (X, Y) of shape (T, U).

    P (U, 2, n_in) is a constant. Both maps keep (X, Y) inside the domain every
    validated archive task used, |(X, Y)| <= 1, where the Courant number
    c = (1 + 0.52 ax) / 1.52 stays in [0.48/1.52, 1]:

    "disc"         the reaching study's map: columns of P inside the unit disc
                   (`init_projection_disc`), divided by a fixed per-line scale
                   `scale` (U,) taken from the TRAINING split (`disc_scale`), so
                   that every training frame lies in the disc and the radius
                   keeps the frame's magnitude. A frame of another split that
                   would leave the disc is radially saturated onto its edge
                   (recorded by `saturation_fraction`); in training this guard
                   is inactive by construction.
    "unit_circle"  every projected frame normalised to unit length: the domain
                   of the latent-clock and ordered-history tasks (de-meaned,
                   unit-RMS frames). Magnitude is discarded.
    """
    v = jnp.einsum("uan,tn->tua", P, x)
    norm = jnp.sqrt(jnp.sum(v * v, -1, keepdims=True))
    if input_map == "unit_circle":
        v = v / jnp.maximum(norm, floor)
    elif input_map == "disc":
        if scale is None:
            raise ValueError("the disc map needs its fixed training-split scale")
        scale = jnp.asarray(scale, v.dtype)[None, :, None]
        v = v / scale
        v = v / jnp.maximum(1., norm / scale)
    else:
        raise ValueError(f"input_map must be one of {INPUT_MAPS}")
    return v[..., 0], v[..., 1]


def init_projection_disc(seed, U, n_in, dtype=jnp.float32):
    """The reaching study's generator (transport_tss_reaching/reaching.cpp):
    each (x, y) column uniform in [-1, 1]^2, divided by max(1, |column|).
    numpy's PCG64 replaces std::mt19937_64; the distribution is the same."""
    import numpy as onp
    r = onp.random.default_rng(seed)
    P = r.uniform(-1., 1., (U, n_in, 2))
    P = P / onp.maximum(1., onp.hypot(P[..., 0], P[..., 1]))[..., None]
    return jnp.asarray(onp.transpose(P, (0, 2, 1)), dtype)      # (U, 2, n_in)


def disc_scale(X, P, chunk=2048):
    """Per-line maximum projected radius over a (N, T, n_in) training array."""
    import numpy as onp
    P = onp.asarray(P, onp.float64)
    out = onp.zeros(P.shape[0])
    for i in range(0, X.shape[0], chunk):
        v = onp.einsum("uan,btn->btua", P, onp.asarray(X[i:i + chunk], onp.float64))
        out = onp.maximum(out, onp.sqrt((v * v).sum(-1)).max(axis=(0, 1)))
    return out


def saturation_fraction(X, P, scale, chunk=2048):
    """Fraction of frames (per line, pooled) the disc guard would saturate."""
    import numpy as onp
    P = onp.asarray(P, onp.float64)
    n = sat = 0
    for i in range(0, X.shape[0], chunk):
        v = onp.einsum("uan,btn->btua", P, onp.asarray(X[i:i + chunk], onp.float64))
        r = onp.sqrt((v * v).sum(-1)) / onp.asarray(scale)[None, None, :]
        sat += int((r > 1).sum()); n += r.size
    return sat / max(n, 1)


def init_theta(key, U, dtype=jnp.float32):
    """Archive multi-line initialisation: equally spaced, one shared random offset."""
    off = jax.random.uniform(key, (), dtype, -jnp.pi, jnp.pi)
    return off + 2 * jnp.pi * jnp.arange(U, dtype=dtype) / U


def init_projection(key, U, n_in, dtype=jnp.float32):
    """Fixed Gaussian projections for the unit-circle map (never trained)."""
    return jax.random.normal(key, (U, 2, n_in), dtype) / jnp.sqrt(n_in)

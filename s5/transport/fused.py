"""The fixed acoustic front end and the transport lines in ONE scan.

An EXECUTION option of `TransportClassifier` (`frontend_stats` set), not a new
model. The accelerated path otherwise runs two sequential scans of T = 16000
ticks per sequence: the front end (`s5.acoustic_frontend.run`) and then the
lines (`s5.transport.line.run`). On a GPU both are latency-bound (a few small
kernels per tick), so their tick count, not their arithmetic, sets the step
time. Here each tick computes, in the order of the original program,

    front-end sample (acoustic_frontend.step) -> fixed projection (line.project)
    -> clock (line.clock) -> line update (line.step / conventional_step)

reusing the per-tick source of the streaming engine (`s5.pooled_online._source`)
and its frame-by-frame projection. The tick functions are the existing ones,
unchanged; no (T, 20) or (T, U) buffer exists. The learning rules are those of
`s5.transport.line`: full = autodiff (BPTT) of the sweep; online / current = the
same custom VJP (theta_bar = sum_t <g_t, response_t>), the response from the
3-register (exact) or 2-register (current-write-only) tick; conventional online
= the comparator's exact forward tangent. Nothing upstream of the lines carries
a parameter, so no gradient enters the front end or the projection.

`unroll` is `lax.scan` unrolling (execution only; 1 = no unrolling).
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from s5.pooled_online import _source
from s5.transport import line as TL

KINDS = ("polarized2", "polarized3", "conventional", "conventional_tangent")


def sweep(theta, x, aux, imap, kind, unroll=1):
    """One sequence. x (T,) or (T, 1): the raw waveform. aux: dict(P (U, 2, 20)
    fixed projection, fe front-end constants, scale (U,) disc scale or None,
    beta (U,) clock multipliers or None). Returns (features (T, U, 24),
    responses (T, U, 24); None for kind "conventional")."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    P, beta = aux["P"], aux["beta"]
    x = x.reshape(x.shape[0])
    proj = lambda v: [c[0] for c in TL.project(v[None], P, imap, aux["scale"])]
    src0, src = _source(x, aux["fe"])
    X0, Y0 = proj(src(src0, x[0])[1])
    U = P.shape[0]
    zeros = jnp.zeros((U, TL.NC, 2), x.dtype)
    if kind.startswith("polarized"):
        registers = int(kind[-1])
        phi = TL.WIND * theta + jnp.arctan2(Y0, X0)
        ac, as_ = jnp.cos(phi), jnp.sin(phi)
        field0 = jnp.zeros((U, TL.NC, registers), x.dtype)
    else:
        field0 = (zeros, zeros) if kind == "conventional_tangent" else zeros

    def body(carry, xt):
        field, lx, ly, sc = carry
        sc, v = src(sc, xt)
        X, Y = proj(v)
        px, py = TL.payload(X), TL.payload(Y)
        q = TL.clock(theta, X, Y, beta=beta)
        if kind == "conventional":
            field, f = TL.conventional_step(field, q, px, py, lx, ly)
            r = None
        elif kind == "conventional_tangent":
            F, S, f, r = TL.conventional_tangent_step(field[0], field[1], q, px, py, lx, ly)
            field = (F, S)
        else:
            field, f, r = TL.step(field, q, ac, as_, px, py, lx, ly, registers)
        return (field, px, py, sc), (f, r)

    _, (feat, resp) = jax.lax.scan(body, (field0, TL.payload(X0), TL.payload(Y0), src0),
                                   x, unroll=unroll)
    return feat, resp


def _credit_rule(primal_kind, credit_kind):
    """Custom VJP: the forward value of `primal_kind`, theta_bar from the
    responses of `credit_kind` (as `line._make_credit_rule` and
    `line._conventional_online`)."""
    @partial(jax.custom_vjp, nondiff_argnums=(3, 4))
    def f(theta, x, aux, imap, unroll):
        return sweep(theta, x, aux, imap, primal_kind, unroll)[0]

    def fwd(theta, x, aux, imap, unroll):
        feat, resp = sweep(theta, x, aux, imap, credit_kind, unroll)
        return feat, (resp, x, aux)

    def bwd(imap, unroll, res, g):
        resp, x, aux = res
        # fixed waveform, front end, projection and clock multipliers: no gradient
        return (jnp.einsum("tuj,tuj->u", g, resp), jnp.zeros_like(x),
                jax.tree_util.tree_map(jnp.zeros_like, aux))

    f.defvjp(fwd, bwd)
    return f


_ONLINE = _credit_rule("polarized2", "polarized3")
_CURRENT = _credit_rule("polarized2", "polarized2")
_CONVENTIONAL_ONLINE = _credit_rule("conventional", "conventional_tangent")


def bank(theta, x, aux, imap, rule, representation="polarized", unroll=1):
    """Features (T, U, 24) of the raw waveform x through the front end and the
    lines; theta-gradient by `rule`, as `line.bank` / `line.conventional_bank`."""
    if representation == "conventional":
        if rule == "full":
            return sweep(theta, x, aux, imap, "conventional", unroll)[0]
        if rule == "online":
            return _CONVENTIONAL_ONLINE(theta, x, aux, imap, unroll)
        raise ValueError(f"conventional rule must be one of {TL.CONVENTIONAL_RULES}")
    if rule == "full":
        return sweep(theta, x, aux, imap, "polarized2", unroll)[0]
    if rule == "online":
        return _ONLINE(theta, x, aux, imap, unroll)
    if rule == "current":
        return _CURRENT(theta, x, aux, imap, unroll)
    raise ValueError(f"rule must be one of {TL.RULES}")

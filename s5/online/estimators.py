"""Gradient estimators on one causal step map, with a pluggable online rule.

Reference estimators (whole sequence, autodiff):
  ``bptt``              reverse mode through the full trajectory.
  ``forward_mode``      forward-mode (jacfwd) through the full trajectory; exact.
  ``spatial_stopgrad``  reverse mode with the carry stop-gradiented each step:
                        the official TBPTT(1)/spatial-only surrogate.

Online estimators (one pass forward in time, no stored trajectory):
  ``rtrl``              exact forward sensitivities S_t = d carry_t / d theta,
                          S_t = J_c S_{t-1} + J_theta,  de_t = E_c S_{t-1} + E_theta
  ``spatial_online``    the same driver with S_{t-1} := 0 (immediate Jacobians only)

A future rule (structured RTRL, selective eligibility cancellation, a new
neuronal principle) is a ``SensitivityRule``: it receives the step map and its
own state and returns the emission Jacobian ``de_t/dtheta``. The objective
accumulation, the comparison against BPTT and the training loop are shared.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from .network import NetConfig, features, init_carry, step


# ---------------------------------------------------------------- references

def _seq_loss(theta, u_seq, y, cfg, obj, stats):
    return obj.loss(theta, features(theta, u_seq, cfg, stats), y)


def bptt(theta, u_seq, y, cfg, obj, stats=None):
    return jax.grad(_seq_loss)(theta, u_seq, y, cfg, obj, stats)


def forward_mode(theta, u_seq, y, cfg, obj, stats=None):
    flat, unravel = ravel_pytree(theta)
    g = jax.jacfwd(lambda v: _seq_loss(unravel(v), u_seq, y, cfg, obj, stats))(flat)
    return unravel(g)


def spatial_stopgrad(theta, u_seq, y, cfg, obj, stats=None):
    def loss(th):
        def body(c, u):
            c, f = step(th, jax.lax.stop_gradient(c), u, cfg, stats)
            return c, f
        _, feats = jax.lax.scan(body, init_carry(cfg, u_seq.dtype), u_seq)
        return obj.loss(th, feats, y)
    return jax.grad(loss)(theta)


# ---------------------------------------------------------------- online rules

@dataclass(frozen=True)
class StepMap:
    """Flattened step map F(theta, c, u) -> (c', e) plus (un)ravel helpers."""
    fn: Callable
    unravel_theta: Callable
    n_theta: int
    n_carry: int


def make_step_map(theta, cfg: NetConfig, obj, stats=None, dtype=jnp.float64) -> StepMap:
    flat_t, unravel_t = ravel_pytree(theta)
    flat_c, unravel_c = ravel_pytree(init_carry(cfg, dtype))

    def fn(th_flat, c_flat, u):
        th = unravel_t(th_flat)
        c2, f = step(th, unravel_c(c_flat), u, cfg, stats)
        return ravel_pytree(c2)[0], obj.emit(th, f)
    return StepMap(fn, unravel_t, flat_t.size, flat_c.size)


class DenseRTRL:
    """Exact forward sensitivities with dense Jacobians (O(N P) memory)."""
    name = "rtrl"

    def init(self, sm: StepMap, dtype):
        return jnp.zeros((sm.n_carry, sm.n_theta), dtype)

    def step(self, sm: StepMap, th, c, u, S):
        (Jc_t, Jc_c), (Je_t, Je_c) = jax.jacfwd(sm.fn, argnums=(0, 1))(th, c, u)
        c2, e = sm.fn(th, c, u)
        return c2, e, Je_t + Je_c @ S, Jc_t + Jc_c @ S


class SpatialOnline:
    """Spatial-only: the carry is a constant, so de_t/dtheta is the immediate Jacobian."""
    name = "spatial_online"

    def init(self, sm: StepMap, dtype):
        return jnp.zeros((0,), dtype)

    def step(self, sm: StepMap, th, c, u, S):
        Je_t = jax.jacfwd(lambda t: sm.fn(t, c, u)[1])(th)
        c2, e = sm.fn(th, c, u)
        return c2, e, Je_t, S


RULES = {"rtrl": DenseRTRL, "spatial_online": SpatialOnline}


def online_gradient(rule, theta, u_seq, y, cfg, obj, stats=None):
    """Drive an online rule forward in time and contract with the objective."""
    dtype = u_seq.dtype
    sm = make_step_map(theta, cfg, obj, stats, dtype)
    th, _ = ravel_pytree(theta)
    c0, _ = ravel_pytree(init_carry(cfg, dtype))
    T = u_seq.shape[0]
    e_dim = jax.eval_shape(lambda: sm.fn(th, c0, u_seq[0])[1]).shape[0]

    def body(state, u):
        c, S, acc_e, acc_g = state
        c2, e, de, S2 = rule.step(sm, th, c, u, S)
        if obj.pooled:
            acc_e = acc_e + e / T
            acc_g = acc_g + de / T                      # running d(mean e)/dtheta
        else:
            dl = jax.grad(obj.step_loss)(e, y)
            acc_g = acc_g + (dl @ de) / T
        return (c2, S2, acc_e, acc_g), None

    acc_g0 = jnp.zeros((e_dim, sm.n_theta) if obj.pooled else (sm.n_theta,), dtype)
    state0 = (c0, rule.init(sm, dtype), jnp.zeros((e_dim,), dtype), acc_g0)
    (_, _, e_mean, acc_g), _ = jax.lax.scan(body, state0, u_seq)
    if obj.pooled:
        g_direct, g_e = jax.grad(lambda t, m: obj.final(sm.unravel_theta(t), m, y),
                                 argnums=(0, 1))(th, e_mean)
        return sm.unravel_theta(g_direct + g_e @ acc_g)
    return sm.unravel_theta(acc_g)


ESTIMATORS = {
    "bptt": bptt,
    "forward_mode": forward_mode,
    "spatial_stopgrad": spatial_stopgrad,
    "rtrl": lambda *a, **k: online_gradient(DenseRTRL(), *a, **k),
    "spatial_online": lambda *a, **k: online_gradient(SpatialOnline(), *a, **k),
}


def batch_gradient(name, theta, u_batch, y_batch, cfg, obj, stats=None):
    """Mean gradient over a batch (each sequence is independent: causal norms only)."""
    f = ESTIMATORS[name]
    g = jax.vmap(lambda u, y: f(theta, u, y, cfg, obj, stats))(u_batch, y_batch)
    return jax.tree_util.tree_map(lambda x: x.mean(0), g)

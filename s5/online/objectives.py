"""Sequence objectives, each written in two equivalent forms.

* ``loss(theta, feats, y)``: the whole-sequence loss (used by BPTT).
* An online form: a per-step emission ``e_t = emit(theta, f_t)`` and either
  - a pooled loss ``final(theta, mean_t e_t, y)``, or
  - a per-step loss ``(1/T) sum_t step_loss(e_t, y)``.

Every online learning rule only ever needs ``d e_t / d theta``; the objective
turns those into a parameter gradient. Matching the objective across learning
rules is therefore a configuration choice, not an implementation change.

Published pairings (Rawat et al., official code at d4bc09a):
  S5, full BPTT      -> ``pooled_features``: CE(head(mean_t f_t)), label smoothing 0.1
  S5, spatial-only   -> ``per_step``:        (1/T) sum_t CE(head(f_t))
  Evaluation         -> full BPTT: argmax head(mean f); spatial-only: argmax mean_t head(f_t)
``pooled_logits`` (CE(mean_t head(f_t))) is the RQF-paper readout, provided for
matched comparisons.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp

from .network import head


def smoothed_ce(logits, y, n_classes, smoothing):
    q = (1 - smoothing) * jax.nn.one_hot(y, n_classes, dtype=logits.dtype) + smoothing / n_classes
    return -(q * jax.nn.log_softmax(logits)).sum()


@dataclass(frozen=True)
class Objective:
    name: str
    pooled: bool
    emit: Callable          # (theta, f_t) -> e_t
    final: Callable | None  # (theta, e_mean, y) -> scalar, pooled objectives
    step_loss: Callable | None  # (e_t, y) -> scalar, per-step objectives

    def loss(self, theta, feats, y):
        e = jax.vmap(lambda f: self.emit(theta, f))(feats)
        if self.pooled:
            return self.final(theta, e.mean(0), y)
        return jax.vmap(lambda et: self.step_loss(et, y))(e).mean()

    def logits(self, theta, feats):
        """Evaluation logits under the protocol paired with this objective."""
        if self.name == "pooled_features":
            return head(theta, feats.mean(0))
        return jax.vmap(lambda f: head(theta, f))(feats).mean(0)


def make(name: str, n_classes: int, smoothing: float = 0.1) -> Objective:
    ce = lambda z, y: smoothed_ce(z, y, n_classes, smoothing)
    if name == "pooled_features":
        return Objective(name, True, lambda th, f: f, lambda th, m, y: ce(head(th, m), y), None)
    if name == "pooled_logits":
        return Objective(name, True, head, lambda th, m, y: ce(m, y), None)
    if name == "per_step":
        return Objective(name, False, head, None, ce)
    raise ValueError(f"unknown objective {name!r}")


OBJECTIVES = ("pooled_features", "pooled_logits", "per_step")

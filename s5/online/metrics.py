"""Gradient-accuracy metrics against a reference (normally BPTT)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

GROUPS = {
    "poles": ("Lambda_re", "Lambda_im", "log_step"),
    "input_B": ("B_re", "B_im"),
    "output_CD": ("C_re", "C_im", "D"),
    "glu": ("glu_W", "glu_b"),
    "norm": ("norm_scale", "norm_bias"),
}


def _leaves(tree):
    out = {}
    for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]:
        out[jax.tree_util.keystr(path)] = np.asarray(leaf, dtype=np.float64).ravel()
    return out


def group_of(key: str) -> str:
    if key.startswith("['encoder']"):
        return "encoder"
    if key.startswith("['readout']") or key.startswith("['head']"):
        return "readout_head"
    for g, names in GROUPS.items():
        if any(f"['{n}']" in key for n in names):
            return g
    return "other"


def _stats(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    err = np.linalg.norm(a - b)
    return {"rel_err": float(err / nb) if nb > 0 else float(err),
            "cosine": float(a @ b / (na * nb)) if na > 0 and nb > 0 else None,
            "norm_ratio": float(na / nb) if nb > 0 else None,
            "max_abs_err": float(np.max(np.abs(a - b))) if a.size else 0.0,
            "ref_norm": float(nb)}


def compare(est, ref) -> dict:
    ea, ra = _leaves(est), _leaves(ref)
    assert ea.keys() == ra.keys()
    groups: dict[str, tuple[list, list]] = {}
    for k in ra:
        g = groups.setdefault(group_of(k), ([], []))
        g[0].append(ea[k]); g[1].append(ra[k])
    out = {"all": _stats(np.concatenate(list(ea.values())), np.concatenate(list(ra.values())))}
    for g, (a, b) in sorted(groups.items()):
        out[g] = _stats(np.concatenate(a), np.concatenate(b))
    return out

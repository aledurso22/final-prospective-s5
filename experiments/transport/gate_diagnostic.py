"""Targeted diagnosis of the first GPU gate failure (2fdbb77, 2026-12-02).

Two hypotheses, each measured, none assumed:

precision  float32 matmuls at XLA's GPU default may run in TF32 (about 10
           mantissa bits) on Ampere/Ada. Training never does: the runner sets
           --matmul_precision highest. Run once per precision (one process
           each; the precision is read from JAX_DEFAULT_MATMUL_PRECISION or
           --matmul_precision) on the probe's real batch, and report, per
           priority arm:
             grad_rel     streaming vs existing reverse-mode gradient
             update_rel   first optimizer update, streaming vs reverse
             pipeline_rel apply_update(reverse grads) vs the existing
                          train_step (batched model, its own reverse pass):
                          the float32 floor of the comparison, i.e. what two
                          reverse-mode implementations of the same update
                          already differ by
             Adam amplification: the first AdamW step is -lr g/(|g|+eps) per
             entry (bias correction makes m_hat = g, v_hat = g^2), a sign-like
             map. An entry whose clipped gradient is smaller than the gradient
             error can flip its update by up to 2 lr. Reported: the fraction of
             such sign-unstable entries, their share of the update difference,
             update_rel on the stable entries, the update difference predicted
             by the Adam map from the two clipped gradients, and the maximum of
             |du_i| / (2 lr |dg_i| / (max(|g_s,i|, |g_r,i|) + eps)), which the
             map bounds by 1 (projections are non-expansive), after adding
             the float32 rounding of (p + u) - p, 4 ulp (|p| + lr).
memory     compiled temporary bytes of the streaming and reverse gradients at
           T = 161, 322, 644: least-squares slope (bytes per frame) and
           intercept (fixed compiler allocation, ignored by the criterion).
           The per-frame "input" is the raw frame (20 values) plus any
           parameter-independent input map the engine evaluates over the whole
           sequence before its scan: transport computes X, Y = project(x, P)
           and their payloads (4 U values per frame, P a constant), which is
           input, not a credit tape. Streaming passes at <= 2.5 such inputs per
           frame; reverse mode must grow by >= 10 raw input frames per frame.

Never reads the test split: the batch is the first B training sequences.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import jax
import jax.flatten_util
import jax.numpy as jnp
import numpy as np


def _flat(t):
    return np.asarray(jax.flatten_util.ravel_pytree(t)[0], np.float64)


def _rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def precision_rows(cache, B=8):
    from flax import linen as nn

    from experiments.gp import rawat_benchmark as RB
    from experiments.transport import probe as PR
    from s5 import streaming_training as ST
    x, y = PR._real(cache, B)
    rows = []
    for name in PR.PRIORITY:
        c = PR.priority_case(name, x, y)
        arm, single, st = c["arm"], c["single"], c["state"]
        m = jnp.broadcast_to(c["masks"][0], (B, 256))
        _, g_s, _ = jax.jit(lambda p_: ST.grad_fn(arm, single)(p_, x, y, m, 0.1))(st.params)
        _, g_r, _ = jax.jit(lambda p_: ST.reference_grads(single, p_, x, y, m, 0.1))(st.params)
        with nn.intercept_methods(ST._mask_interceptor(c["masks"][0])):
            ref, *_ = RB.train_step.__wrapped__(st, x, y, jax.random.PRNGKey(0),
                                                c["batched"], 0.1, "per_step")
        p0 = _flat(st.params)
        u_s = _flat(RB.apply_update(st, g_s).params) - p0
        u_r = _flat(RB.apply_update(st, g_r).params) - p0
        u_ref = _flat(ref.params) - p0
        gs, gr = _flat(g_s), _flat(g_r)
        cs = gs * min(1.0, c["clip"] / np.linalg.norm(gs))      # optax.clip_by_global_norm
        cr = gr * min(1.0, c["clip"] / np.linalg.norm(gr))
        dg, du = cs - cr, u_s - u_r
        eps, lr = 1e-8, c["lr0"]
        unstable = np.abs(dg) > np.abs(cr)          # the error can flip this entry's sign
        adam = lambda g: -lr * g / (np.abs(g) + eps)              # first AdamW step, wd cancels
        du_pred = adam(cs) - adam(cr)
        # the Adam map's bound, plus the float32 rounding of the update itself
        # ((p + u) - p in the parameter's precision: a few ulp of |p| and lr)
        ulp = float(jnp.finfo(jax.tree_util.tree_leaves(st.params)[0].dtype).eps)
        bound = 2 * lr * np.abs(dg) / (np.maximum(np.abs(cs), np.abs(cr)) + eps) \
            + 4 * ulp * (np.abs(p0) + lr)
        live = bound > 0
        stable = ~unstable
        rows.append(dict(
            arm=name, B=B, T=int(x.shape[1]), n_params=int(gs.size),
            grad_rel=_rel(gs, gr), clipped_grad_rel=_rel(cs, cr),
            grad_norm_reverse=float(np.linalg.norm(gr)),
            update_rel=_rel(u_s, u_r),
            pipeline_rel=_rel(u_r, u_ref),
            amplification=_rel(u_s, u_r) / max(_rel(cs, cr), 1e-300),
            sign_unstable_fraction=float(unstable.mean()),
            sign_unstable_share_of_update_diff=float((du[unstable] ** 2).sum() / max((du ** 2).sum(), 1e-300)),
            update_rel_stable_entries=_rel(u_s[stable], u_r[stable]) if stable.any() else None,
            predicted_vs_actual_update_diff=_rel(du_pred, du) if np.any(du) else 0.0,
            max_update_diff_over_bound=float(np.max(np.abs(du[live]) / bound[live])) if live.any() else 0.0,
            update_diff_outside_bound_entries=int(np.sum(np.abs(du[~live]) > 1e-12 * lr)),
        ))
        print("precision", json.dumps(rows[-1]), flush=True)
    return rows


def memory_rows(B=8, Ts=(161, 322, 644)):
    from experiments.transport import probe as PR
    from s5 import streaming_training as ST
    rows = []
    item = jnp.dtype(PR.DT).itemsize
    for name in PR.PRIORITY:
        temps = {"streaming": [], "reverse": []}
        for T in Ts:
            x = jax.random.normal(jax.random.PRNGKey(3), (B, T, 20), PR.DT)
            y = jnp.arange(B) % 10
            c = PR.priority_case(name, x, y)
            arm, single = c["arm"], c["single"]
            for impl, f in (("streaming", ST.grad_fn(arm, single)),
                            ("reverse", lambda *a: ST.reference_grads(single, *a))):
                comp = jax.jit(lambda p_, x_, y_, m_: f(p_, x_, y_, m_, 0.1)).lower(
                    c["params"], x, y, c["masks"]).compile()
                ma = comp.memory_analysis()
                temps[impl].append(None if ma is None else int(ma.temp_size_in_bytes))
        arm, o, _ = PR.PRIORITY[name]
        mapped = 4 * o["lines"] if arm == "transport" else 0     # X, Y, PX, PY
        row = dict(arm=name, B=B, T=list(Ts), input_bytes_per_frame=B * 20 * item,
                   input_map_bytes_per_frame=B * mapped * item)
        for impl, v in temps.items():
            row[impl + "_temp_bytes"] = v
            if None not in v:
                slope, icpt = np.polyfit(np.asarray(Ts, float), np.asarray(v, float), 1)
                row[impl + "_slope_bytes_per_frame"] = float(slope)
                row[impl + "_intercept_bytes"] = float(icpt)
                row[impl + "_slope_over_input_frame"] = float(slope) / row["input_bytes_per_frame"]
        if "streaming_slope_over_input_frame" in row:
            full = row["input_bytes_per_frame"] + row["input_map_bytes_per_frame"]
            row["streaming_slope_over_input_and_map"] = row["streaming_slope_bytes_per_frame"] / full
            row["streaming_ok"] = row["streaming_slope_over_input_and_map"] <= 2.5
            row["reverse_grows_with_T"] = row["reverse_slope_over_input_frame"] >= 10.0
        rows.append(row)
        print("memory", json.dumps(row), flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["precision", "memory"])
    ap.add_argument("--cache", default=None, help="feature cache (train split only)")
    ap.add_argument("--matmul_precision", default=None,
                    help="default: JAX_DEFAULT_MATMUL_PRECISION, else 'highest'")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.matmul_precision:
        jax.config.update("jax_default_matmul_precision", a.matmul_precision)
    elif not os.environ.get("JAX_DEFAULT_MATMUL_PRECISION"):
        jax.config.update("jax_default_matmul_precision", "highest")
    out = dict(mode=a.mode, backend=jax.default_backend(),
               device=str(jax.devices()[0].device_kind), jax=jax.__version__,
               x64=bool(jax.config.jax_enable_x64),
               matmul_precision=str(jax.config.jax_default_matmul_precision))
    print(json.dumps(out), flush=True)
    if a.mode == "precision":
        if not a.cache:
            ap.error("precision mode needs --cache (the real batch of the gate)")
        out["rows"] = precision_rows(a.cache)
        # the gate's own float32 thresholds (probe.validate), unchanged
        ttol, utol = (1e-10, 1e-7) if out["x64"] else (3e-3, 2e-2)
        out["thresholds"] = dict(grad_rel=ttol, update_rel=utol)
        out["pass"] = all(r["grad_rel"] <= ttol and r["update_rel"] <= utol for r in out["rows"])
    else:
        out["rows"] = memory_rows()
        out["pass"] = all(r.get("streaming_ok", True) and r.get("reverse_grows_with_T", True)
                          for r in out["rows"])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("DIAGNOSTIC", a.mode, out["matmul_precision"], "PASS" if out["pass"] else "FAIL", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

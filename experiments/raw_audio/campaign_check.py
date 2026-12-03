"""Pre-training validation of the raw-waveform TSS / transport campaign at T = 16000.

    JAX_ENABLE_X64=0 python -m experiments.raw_audio.campaign_check --cache C --state S.npz --out x32.json
    JAX_ENABLE_X64=1 python -m experiments.raw_audio.campaign_check --cache C --state S.npz --out x64.json

Reads TRAINING sequences only (`load_splits(cache, ("train",))`); never the test
split. Same tolerances as experiments/raw_audio/pilot_check.py (the existing
suites'): equal implementations 1e-10 float64 / 3e-3 float32 (max-abs per leaf
relative to the leaf), finite differences 1e-6, float32 vs float64 3e-3.

Sections
  params     TSS 218 cells on the raw sample (n_in = 1): 48,922 parameters
  gradients  B real training sequences at T = 16000:
             TSS (production size, the runner's modules)
               rtrl/pooled, spatial/pooled   pooled stream (s5.pooled_online) vs reverse
               rtrl/per_step                 RTRL stream (s5.structured.rtrl) vs reverse
               every reverse gradient: parallel vs sequential scan
               rtrl (exact) under both objectives: central finite differences (float64)
               spatial differs from rtrl (a genuine truncation)
             transport U20 (ALGORITHM CHECK on the current scalar disc map; the
             raw-waveform representation is not yet decided, so these numbers
             validate the pooled streams, not a training configuration)
               online/pooled, current/pooled  pooled stream vs the custom VJP
               online/pooled stream vs full BPTT of the same network (the exact
               identity dR/dtheta = b w: equal gradients)
               full/pooled: finite differences (float64)
             float32 against float64 (the same parameters, data, masks)
  memory     XLA plan of the runner's compiled training step (batch 32) at
             T = 161, 1600, 16000 per implementation
  runtime    steady-state step time at T = 16000 on this backend
"""
from __future__ import annotations

import argparse
import json
import os
import time
from argparse import Namespace

import jax
import jax.numpy as jnp
import numpy as onp
import optax
from flax import linen as nn

from dataloaders import speech_commands10 as SC
from experiments.gp import rawat_benchmark as RB
from experiments.raw_audio.pilot_check import rel, rel_global, leaves, sequential_scan
from s5 import pooled_online as PO
from s5 import streaming_training as ST
from s5.structured import rtrl as SR
from s5.transport import line as TL
from s5.transport import model as TM
from s5.tss import model as TSSM

X64 = jax.config.read("jax_enable_x64")
DT = jnp.float64 if X64 else jnp.float32
TOL_EQ = 1e-10 if X64 else 3e-3
TOL_FD = 1e-6
TOL_F32 = 3e-3
LS = 0.1
CELLS, LINES = 218, 20
TSS_CONFIGS = [("rtrl", "pooled_features"), ("spatial", "pooled_features"), ("rtrl", "per_step")]
TR_CONFIGS = [("online", "pooled_features"), ("current", "pooled_features"), ("full", "pooled_features")]


class sequential:
    """The TSS memory's diagonal scan runs sequentially (s5.tss.model imports
    diagonal_scan_drive by name, so its own reference is patched)."""
    def __enter__(self):
        self.saved = TSSM.diagonal_scan_drive
        TSSM.diagonal_scan_drive = sequential_scan

    def __exit__(self, *a):
        TSSM.diagonal_scan_drive = self.saved


def tss_model(rule, obj):
    return RB.build_model("tss", 64, 64, 1, True, learning=rule, objective=obj, norm="layer",
                          final_norm="layer", cells=CELLS, batched=False, n_in=1)


def tr_model(rule, obj, scale):
    return RB.build_model("transport", 64, 64, 1, True, learning=rule, objective=obj,
                          norm="layer", final_norm="layer", lines=LINES, input_map="disc",
                          disc_scale=scale, batched=False, n_in=1)


def reverse(m, params, x, y, masks, obj):
    def one(xs, ys, mk):
        def loss(p):
            with nn.intercept_methods(ST._mask_interceptor(mk)):
                lg = m.apply({"params": p}, xs, None, None, rngs={"dropout": jax.random.PRNGKey(0)})
            tgt = optax.smooth_labels(jax.nn.one_hot(ys, 10, dtype=lg.dtype), LS)
            if obj == "per_step":
                return optax.softmax_cross_entropy(lg, jnp.broadcast_to(tgt, lg.shape)).mean()
            return optax.softmax_cross_entropy(lg, tgt)
        return jax.value_and_grad(loss)(params)
    l, g = jax.vmap(one)(x, y, masks)
    return l.mean(), jax.tree_util.tree_map(lambda v: v.mean(0), g)


def cast(t):
    return jax.tree_util.tree_map(lambda v: jnp.asarray(v, DT), t)


def fd_check(lossf, params, g, n_dirs, seed):
    out = []
    names = jax.tree_util.tree_leaves(params)
    for k in range(n_dirs):
        ks = jax.random.split(jax.random.PRNGKey(seed + k), len(names))
        v = jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(params),
                                         [jax.random.normal(kk, a.shape, DT) * (jnp.std(a) + 1e-3)
                                          for kk, a in zip(ks, names)])
        eps = 1e-6
        lp = lossf(jax.tree_util.tree_map(lambda a, b: a + eps * b, params, v))
        lm = lossf(jax.tree_util.tree_map(lambda a, b: a - eps * b, params, v))
        fd = float((lp - lm) / (2 * eps))
        an = float(sum(jnp.vdot(a, b) for a, b in zip(jax.tree_util.tree_leaves(g),
                                                      jax.tree_util.tree_leaves(v))))
        out.append(dict(fd=fd, analytic=an, rel=abs(fd - an) / max(abs(an), 1e-30)))
    return out


def section_params():
    out = {}
    for rule, obj in TSS_CONFIGS:
        p = tss_model(rule, obj).init({"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)},
                                      jnp.zeros((16, 1)), None, None)["params"]
        out[f"tss/{rule}/{obj}"] = sum(int(v.size) for v in jax.tree_util.tree_leaves(p))
    return dict(counts=out, ok=set(out.values()) == {48922})


def section_gradients(Xtr, Ytr, state_path, B, fd_dirs):
    rec, fails, save = {}, [], {}
    T = Xtr.shape[1]
    have = bool(state_path) and os.path.exists(state_path)
    st = onp.load(state_path) if have else None
    if have:
        idx, masks = st["idx"], st["masks"]
    else:
        idx = onp.sort(onp.random.RandomState(0).choice(Xtr.shape[0], B, replace=False))
        masks = onp.asarray(ST.dropout_masks(jax.random.PRNGKey(5), B, 256, 0.1, jnp.float32))
    x = jnp.asarray(onp.asarray(Xtr[idx]), DT)
    y = jnp.asarray(onp.asarray(Ytr[idx]))
    mk = jnp.asarray(masks, DT)
    rec["batch"] = dict(B=int(len(idx)), T=int(T), train_indices=[int(i) for i in idx],
                        precision="float64" if X64 else "float32")
    save.update(idx=idx, masks=masks)

    def check(name, a, b, tol=TOL_EQ):
        r = rel(a, b)
        if not r <= tol:
            fails.append(f"{name} {r:.2e} > {tol}")
        return dict(rel=r, rel_global=rel_global(a, b))

    def compare32(tag, g):
        if have and X64:
            names = [n for n, _ in leaves(g)]
            g32 = jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(g),
                                               [st[f"g:{tag}:{n}"] for n in names])
            return check(f"float32 {tag} vs float64", g32, g, TOL_F32)
        save.update({f"g:{tag}:{n}": onp.asarray(v) for n, v in leaves(g)})
        return None

    # --- TSS, 218 cells, n_in = 1 -----------------------------------------------
    p0 = tss_model("rtrl", "per_step").init({"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)},
                                            jnp.zeros((16, 1), DT), None, None)["params"]
    if have:
        p0 = jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(p0),
                                          [st["p:tss:" + n] for n, _ in leaves(p0)])
    else:
        save.update({"p:tss:" + n: onp.asarray(v) for n, v in leaves(p0)})
    params = cast(p0)
    G = {}
    for rule, obj in TSS_CONFIGS:
        k = f"tss/{rule}/{obj}"
        m = tss_model(rule, obj)
        t0 = time.time()
        l, g = jax.jit(lambda p, m=m, o=obj: reverse(m, p, x, y, mk, o))(params)
        jax.block_until_ready(g)
        r = dict(loss=float(l), grad_norm=float(optax.global_norm(g)), reverse_s=time.time() - t0)
        with sequential():
            _, gs = jax.jit(lambda p, m=tss_model(rule, obj), o=obj: reverse(m, p, x, y, mk, o))(params)
        r["parallel_vs_sequential"] = check(f"{k} parallel vs sequential", g, gs)
        t0 = time.time()
        _, g_s, _ = jax.jit(lambda p, m=m: ST.tss_grads(m, p, x, y, mk, LS))(params)
        jax.block_until_ready(g_s)
        r["stream_s"] = time.time() - t0
        r["stream_vs_reverse"] = check(f"{k} stream vs reverse", g_s, g)
        r["float32_vs_float64_reverse"] = compare32(f"{k}/reverse", g)
        r["float32_vs_float64_stream"] = compare32(f"{k}/stream", g_s)
        if X64 and rule == "rtrl":
            lf = jax.jit(lambda p, m=m, o=obj: reverse(m, p, x, y, mk, o)[0])
            r["finite_differences"] = fd_check(lf, params, g, fd_dirs, 200)
            for e in r["finite_differences"]:
                if not e["rel"] <= TOL_FD:
                    fails.append(f"{k} finite differences {e['rel']:.2e} > {TOL_FD}")
        G[k] = g
        rec[k] = r
    d = rel_global(G["tss/spatial/pooled_features"]["tss"], G["tss/rtrl/pooled_features"]["tss"])
    rec["tss/spatial/pooled_features"]["differs_from_rtrl_rel_global"] = d
    if not d > 1e-3:
        fails.append(f"tss spatial equals rtrl ({d:.1e})")

    # --- transport U20, algorithm check on the scalar disc map -------------------
    P = onp.asarray(TM.make_projection("disc", 0, LINES, 1, jnp.float32))
    scale = [float(v) for v in TL.disc_scale(Xtr[:256], P)]
    rec["transport_input_note"] = ("algorithm check only: disc map of the raw sample with a "
                                   "per-line scale from the first 256 training rows; not a "
                                   "training configuration")
    q0 = tr_model("online", "pooled_features", scale).init(
        {"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)},
        jnp.zeros((16, 1), DT), None, None)["params"]
    if have:
        q0 = jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(q0),
                                          [st["p:tr:" + n] for n, _ in leaves(q0)])
    else:
        save.update({"p:tr:" + n: onp.asarray(v) for n, v in leaves(q0)})
    qp = cast(q0)
    GT = {}
    for rule, obj in TR_CONFIGS:
        k = f"transport/{rule}/{obj}"
        m = tr_model(rule, obj, scale)
        t0 = time.time()
        l, g = jax.jit(lambda p, m=m: reverse(m, p, x, y, mk, obj))(qp)
        jax.block_until_ready(g)
        r = dict(loss=float(l), grad_norm=float(optax.global_norm(g)), reverse_s=time.time() - t0)
        if rule != "full":
            t0 = time.time()
            _, g_s, _ = jax.jit(lambda p, m=m: ST.transport_grads(m, p, x, y, mk, LS))(qp)
            jax.block_until_ready(g_s)
            r["stream_s"] = time.time() - t0
            r["stream_vs_reverse"] = check(f"{k} stream vs custom VJP", g_s, g)
            r["float32_vs_float64_stream"] = compare32(f"{k}/stream", g_s)
            GT[f"{rule}/stream"] = g_s
        r["float32_vs_float64_reverse"] = compare32(f"{k}/reverse", g)
        if X64 and rule == "full":
            lf = jax.jit(lambda p, m=m: reverse(m, p, x, y, mk, obj)[0])
            r["finite_differences"] = fd_check(lf, qp, g, fd_dirs, 300)
            for e in r["finite_differences"]:
                if not e["rel"] <= TOL_FD:
                    fails.append(f"{k} finite differences {e['rel']:.2e} > {TOL_FD}")
        GT[rule] = g
        rec[k] = r
    rec["transport/online/pooled_features"]["stream_vs_full_bptt"] = check(
        "transport online stream vs full BPTT", GT["online/stream"], GT["full"])
    sd = float(jnp.linalg.norm(GT["current"]["steering"] - GT["full"]["steering"])
               / jnp.linalg.norm(GT["full"]["steering"]))
    rec["transport/current/pooled_features"]["steering_differs_from_exact_rel"] = sd
    if not X64 and state_path:
        onp.savez(state_path, **save)
        rec["state_saved"] = os.path.basename(state_path)
    return rec, fails


def _args(arm, rule, obj, impl, T):
    a = Namespace(arm=arm, d_model=64, ssm_size=64, n_layers=1, learning=rule, objective=obj,
                  norm="layer", final_norm="layer", grad_impl=impl, seed=0, lr=1e-3,
                  lr_final=1e-6, epochs=300, weight_decay=1e-4, ssm_weight_decay=None,
                  grad_clip=1.0, label_smoothing=LS, exact_groups="none", seq_len=T, n_in=1,
                  batch=32, cells=CELLS, lines=LINES, projection_seed=0, input_map="disc",
                  disc_scale=[1.0] * LINES, clock_scale=None)
    return a


EXECUTED = [("tss", "rtrl", "pooled_features", "reverse"), ("tss", "spatial", "pooled_features", "reverse"),
            ("tss", "rtrl", "pooled_features", "streaming"), ("tss", "spatial", "pooled_features", "streaming"),
            ("tss", "rtrl", "per_step", "streaming"),
            ("transport", "full", "pooled_features", "reverse"),
            ("transport", "online", "pooled_features", "reverse"),
            ("transport", "online", "pooled_features", "streaming"),
            ("transport", "current", "pooled_features", "streaming")]


def executed_step(arm, rule, obj, impl, T, B=32):
    args = _args(arm, rule, obj, impl, T)
    model_, _, state, _ = RB.init_everything(args, 961)
    step = RB.make_step(args, model_)
    state = RB.canonical_state(state)
    x = jax.random.normal(jax.random.PRNGKey(3), (B, T, 1), jnp.float32)
    y = jnp.arange(B) % 10
    rng = jax.random.PRNGKey(4)
    compiled, info = RB.compile_step(step, state, x, y, rng)
    return compiled, info, (state, x, y, rng)


def section_memory(Ts):
    out = {}
    for cfg in EXECUTED:
        row = {}
        for T in Ts:
            _, info, _ = executed_step(*cfg, T)
            row[str(T)] = dict(temp_bytes=info.get("temp_bytes"), compile_s=info["compile_s"])
        b0, b1 = row[str(Ts[-2])]["temp_bytes"], row[str(Ts[-1])]["temp_bytes"]
        if b0 is not None and b1 is not None:
            row["temp_bytes_per_step_per_sequence"] = (b1 - b0) / (Ts[-1] - Ts[-2]) / 32
        out["/".join(cfg)] = row
    return out


def section_runtime(T, steps, only=None):
    out = {}
    for cfg in EXECUTED:
        if only and "/".join(cfg) not in only:
            continue
        compiled, info, (state, x, y, rng) = executed_step(*cfg, T)
        s, loss, _, _ = compiled(state, x, y, rng)
        loss.block_until_ready()
        t0 = time.time()
        for _ in range(steps):
            s, loss, _, _ = compiled(s, x, y, rng)
        loss.block_until_ready()
        dt = (time.time() - t0) / steps
        out["/".join(cfg)] = dict(step_s=dt, projected_epoch_s=dt * 961,
                                  temp_bytes=info.get("temp_bytes"),
                                  finite=bool(jnp.isfinite(loss)),
                                  peak_memory_bytes=RB.peak_memory_bytes())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--state", default=None)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--fd_dirs", type=int, default=2)
    ap.add_argument("--memory_T", default="161,1600,16000")
    ap.add_argument("--runtime_steps", type=int, default=2)
    ap.add_argument("--runtime_only", default="", help="comma list of EXECUTED keys")
    ap.add_argument("--skip", default="")
    ap.add_argument("--require_gpu", action="store_true")
    a = ap.parse_args(argv)
    if a.require_gpu and jax.default_backend() != "gpu":
        raise SystemExit("FAIL: --require_gpu but the backend is " + jax.default_backend())
    jax.config.update("jax_default_matmul_precision", "highest")
    skip = set(filter(None, a.skip.split(",")))
    data, manifest = SC.load_splits(a.cache, ("train",))
    Xtr, Ytr = data["train"]
    if tuple(Xtr.shape[1:]) != (16000, 1):
        raise SystemExit(f"FAIL: expected the raw cache (16000, 1), got {Xtr.shape[1:]}")
    out = dict(backend=jax.default_backend(), x64=X64, tolerances=dict(
        equal=TOL_EQ, finite_differences=TOL_FD, float32_vs_float64=TOL_F32),
        test_array_absent=not os.path.exists(os.path.join(a.cache, "test_x.npy")))
    fails = []
    out["params"] = section_params()
    if not out["params"]["ok"]:
        fails.append(f"parameter counts {out['params']['counts']}")
    if "gradients" not in skip:
        out["gradients"], f = section_gradients(Xtr, Ytr, a.state, a.batch, a.fd_dirs)
        fails += f
    if "memory" not in skip:
        out["memory"] = section_memory([int(t) for t in a.memory_T.split(",")])
    if "runtime" not in skip:
        out["runtime"] = section_runtime(16000, a.runtime_steps,
                                         set(filter(None, a.runtime_only.split(","))))
    out["failures"] = fails
    out["passed"] = not fails
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(dict(passed=out["passed"], failures=fails), indent=2))
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

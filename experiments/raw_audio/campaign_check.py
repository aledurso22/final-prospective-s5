"""Pre-training validation of the raw-waveform TSS / transport campaign at T = 16000.

    JAX_ENABLE_X64=0 python -m experiments.raw_audio.campaign_check --cache C --state S.npz --out x32.json
    JAX_ENABLE_X64=1 python -m experiments.raw_audio.campaign_check --cache C --state S.npz --out x64.json

Reads TRAINING sequences only (`load_splits(cache, ("train",))`); never the test
split. Same tolerances as experiments/raw_audio/pilot_check.py (the existing
suites'): equal implementations 1e-10 float64 / 3e-3 float32 (max-abs per leaf
relative to the leaf), finite differences 1e-6, float32 vs float64 3e-3.

The front end's constants here come from the first `--fe_rows` training rows
(a run computes them from the whole training split); the gradient identities
do not depend on them. They are saved with the float32 state so the float64
run uses identical constants.

Sections
  params     parameter counts of every campaign configuration
  gradients  B real training sequences at T = 16000, production sizes:
    TSS 218 on the raw sample, and TSS 170 behind the front end (pooled):
      rtrl / spatial streams vs reverse; reverse parallel vs sequential scan;
      rtrl finite differences (float64); spatial differs from rtrl
    TSS 218 rtrl per_step: the RTRL stream vs reverse (raw sample)
    transport U20 behind the front end, beta = 1/200, disc map (pooled):
      online / current streams (front end per tick) vs their custom VJP;
      online stream vs full BPTT (the exact identity);
      full and the conventional two-payload comparator: finite differences;
      the conventional comparator's exact tangent (rule online): its stream and
      its custom VJP vs its full BPTT
    float32 against float64 for every gradient (the same parameters, data,
    masks and front-end constants)
  memory     XLA plan of the runner's compiled training step (batch 32) at
             T = 161, 1600, 16000, every executed implementation (front end
             included), with the logical per-sequence storage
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
from s5 import acoustic_frontend as FE
from s5 import streaming_training as ST
from s5.transport import line as TL
from s5.transport import model as TM
from s5.tss import model as TSSM

X64 = jax.config.read("jax_enable_x64")
DT = jnp.float64 if X64 else jnp.float32
TOL_EQ = 1e-10 if X64 else 3e-3
TOL_FD = 1e-6
TOL_F32 = 3e-3
LS = 0.1
LINES, BETA = 20, "1/200"
CELLS_RAW, CELLS_FE = 218, 170
PARAMS = {"tss/raw/218": 48922, "tss/fe/170": 48854, "transport/fe": 50974,
          "transport/fe/conventional": 50974, "transport/fe/conventional/U16": 44634,
          "transport/fe/conventional/U18": 47804}


class sequential:
    """The TSS memory's diagonal scan runs sequentially (s5.tss.model imports
    diagonal_scan_drive by name, so its own reference is patched)."""
    def __enter__(self):
        self.saved = TSSM.diagonal_scan_drive
        TSSM.diagonal_scan_drive = sequential_scan

    def __exit__(self, *a):
        TSSM.diagonal_scan_drive = self.saved


def tss_model(rule, obj, cells, fc=None):
    # behind the front end: the campaign's physical time scale (arms.RAW_TSS_TIME_SCALE)
    from experiments.transport.arms import RAW_TSS_TIME_SCALE
    return RB.build_model("tss", 64, 64, 1, True, learning=rule, objective=obj, norm="layer",
                          final_norm="layer", cells=cells, batched=False, n_in=1, frontend=fc,
                          tss_time_scale=float(RAW_TSS_TIME_SCALE) if fc is not None else 1.0)


def tr_model(rule, fc, scale, representation="polarized", lines=LINES):
    return RB.build_model("transport", 64, 64, 1, True, learning=rule, objective="pooled_features",
                          norm="layer", final_norm="layer", lines=lines, input_map="disc",
                          disc_scale=scale, batched=False, n_in=1,
                          clock_scale=BETA,
                          frontend=fc, representation=representation)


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


def init_params(m):
    return m.init({"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)},
                  jnp.zeros((16, 1), DT), None, None)["params"]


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


def section_params(fc):
    models = {"tss/raw/218": tss_model("rtrl", "pooled_features", CELLS_RAW),
              "tss/fe/170": tss_model("rtrl", "pooled_features", CELLS_FE, fc),
              "transport/fe": tr_model("online", fc, [1.0] * LINES),
              "transport/fe/conventional": tr_model("full", fc, [1.0] * LINES, "conventional"),
              "transport/fe/conventional/U16": tr_model("online", fc, [1.0] * 16, "conventional",
                                                        16),
              "transport/fe/conventional/U18": tr_model("online", fc, [1.0] * 18, "conventional",
                                                        18)}
    out = {k: sum(int(v.size) for v in jax.tree_util.tree_leaves(init_params(m)))
           for k, m in models.items()}
    return dict(counts=out, expected=PARAMS, ok=out == PARAMS)


class Ctx:
    """Shared state of the gradient section (float32 run saves, float64 compares)."""

    def __init__(self, state_path):
        self.path = state_path
        self.have = bool(state_path) and os.path.exists(state_path)
        self.st = onp.load(state_path) if self.have else None
        self.save, self.fails = {}, []

    def check(self, name, a, b, tol=TOL_EQ):
        r = rel(a, b)
        if not r <= tol:
            self.fails.append(f"{name} {r:.2e} > {tol}")
        return dict(rel=r, rel_global=rel_global(a, b))

    def params(self, tag, m):
        p0 = init_params(m)
        if self.have:
            return cast(jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(p0),
                                                     [self.st[f"p:{tag}:" + n] for n, _ in leaves(p0)]))
        self.save.update({f"p:{tag}:" + n: onp.asarray(v, onp.float32) for n, v in leaves(p0)})
        return cast(jax.tree_util.tree_map(lambda v: v.astype(jnp.float32), p0))

    def f32(self, tag, g):
        if self.have and X64:
            names = [n for n, _ in leaves(g)]
            g32 = jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(g),
                                               [self.st[f"g:{tag}:{n}"] for n in names])
            return self.check(f"float32 {tag} vs float64", g32, g, TOL_F32)
        self.save.update({f"g:{tag}:{n}": onp.asarray(v) for n, v in leaves(g)})
        return None

    def fd(self, name, lf, params, g, n_dirs, seed):
        out = fd_check(lf, params, g, n_dirs, seed)
        for e in out:
            if not e["rel"] <= TOL_FD:
                self.fails.append(f"{name} finite differences {e['rel']:.2e} > {TOL_FD}")
        return out


def tss_block(ctx, tag, cells, fc, configs, x, y, mk, fd_dirs):
    rec, G = {}, {}
    params = ctx.params(tag, tss_model("rtrl", "per_step", cells, fc))
    for rule, obj in configs:
        k = f"{tag}/{rule}/{obj}"
        m = tss_model(rule, obj, cells, fc)
        t0 = time.time()
        l, g = jax.jit(lambda p, m=m, o=obj: reverse(m, p, x, y, mk, o))(params)
        jax.block_until_ready(g)
        r = dict(loss=float(l), grad_norm=float(optax.global_norm(g)), reverse_s=time.time() - t0)
        with sequential():
            _, gs = jax.jit(lambda p, m=tss_model(rule, obj, cells, fc), o=obj:
                            reverse(m, p, x, y, mk, o))(params)
        r["parallel_vs_sequential"] = ctx.check(f"{k} parallel vs sequential", g, gs)
        inner, f = FE.unwrap(m)
        t0 = time.time()
        _, g_s, _ = jax.jit(lambda p: ST.grad_fn("tss", inner, frontend=f)(p, x, y, mk, LS))(params)
        jax.block_until_ready(g_s)
        r["stream_s"] = time.time() - t0
        r["stream_vs_reverse"] = ctx.check(f"{k} stream vs reverse", g_s, g)
        r["float32_vs_float64_reverse"] = ctx.f32(f"{k}/reverse", g)
        r["float32_vs_float64_stream"] = ctx.f32(f"{k}/stream", g_s)
        if X64 and rule == "rtrl":
            lf = jax.jit(lambda p, m=m, o=obj: reverse(m, p, x, y, mk, o)[0])
            r["finite_differences"] = ctx.fd(k, lf, params, g, fd_dirs, 200)
        G[k] = g
        rec[k] = r
    a, b = f"{tag}/spatial/pooled_features", f"{tag}/rtrl/pooled_features"
    d = rel_global(G[a]["tss"], G[b]["tss"])
    rec[a]["differs_from_rtrl_rel_global"] = d
    if not d > 1e-3:
        ctx.fails.append(f"{a} equals rtrl ({d:.1e})")
    return rec


def transport_block(ctx, fc, scale, x, y, mk, fd_dirs):
    rec, G = {}, {}
    params = ctx.params("tr", tr_model("online", fc, scale))
    for rule, rep in (("online", "polarized"), ("current", "polarized"), ("full", "polarized"),
                      ("full", "conventional"), ("online", "conventional")):
        k = f"transport/fe/{rule}" + ("/conventional" if rep == "conventional" else "")
        m = tr_model(rule, fc, scale, rep)
        t0 = time.time()
        l, g = jax.jit(lambda p, m=m: reverse(m, p, x, y, mk, "pooled_features"))(params)
        jax.block_until_ready(g)
        r = dict(loss=float(l), grad_norm=float(optax.global_norm(g)), reverse_s=time.time() - t0)
        if rule in ("online", "current"):
            inner, f = FE.unwrap(m)
            t0 = time.time()
            _, g_s, _ = jax.jit(lambda p: ST.grad_fn("transport", inner, frontend=f)(p, x, y, mk, LS))(params)
            jax.block_until_ready(g_s)
            r["stream_s"] = time.time() - t0
            r["stream_vs_reverse"] = ctx.check(f"{k} stream vs custom VJP", g_s, g)
            r["float32_vs_float64_stream"] = ctx.f32(f"{k}/stream", g_s)
            G[k + "/stream"] = g_s
        r["float32_vs_float64_reverse"] = ctx.f32(f"{k}/reverse", g)
        if X64 and rule == "full":
            lf = jax.jit(lambda p, m=m: reverse(m, p, x, y, mk, "pooled_features")[0])
            r["finite_differences"] = ctx.fd(k, lf, params, g, fd_dirs, 300)
        G[k] = g
        rec[k] = r
    rec["transport/fe/online"]["stream_vs_full_bptt"] = ctx.check(
        "transport online stream vs full BPTT", G["transport/fe/online/stream"], G["transport/fe/full"])
    rc = rec["transport/fe/online/conventional"]
    rc["custom_vjp_vs_full_bptt"] = ctx.check(
        "conventional online custom VJP vs full BPTT", G["transport/fe/online/conventional"],
        G["transport/fe/full/conventional"])
    rc["stream_vs_full_bptt"] = ctx.check(
        "conventional online stream vs full BPTT", G["transport/fe/online/conventional/stream"],
        G["transport/fe/full/conventional"])
    nrm = lambda a: float(jnp.linalg.norm(a))
    ex = G["transport/fe/full"]["steering"]
    rec["transport/fe/current"]["steering_differs_from_exact_rel"] = (
        nrm(G["transport/fe/current"]["steering"] - ex) / nrm(ex))
    rec["transport/fe/full/conventional"]["steering_rel_to_polarized_full"] = (
        nrm(G["transport/fe/full/conventional"]["steering"] - ex) / nrm(ex))
    rec["transport/fe/online"]["steering_grad_norm"] = nrm(ex)
    return rec


def section_gradients(Xtr, Ytr, state_path, B, fd_dirs, fe_rows):
    ctx = Ctx(state_path)
    rec = {}
    T = Xtr.shape[1]
    if ctx.have:
        idx, masks = ctx.st["idx"], ctx.st["masks"]
        mu, sd = ctx.st["fe_mean"], ctx.st["fe_std"]
        scale = [float(v) for v in ctx.st["disc_scale"]]
    else:
        idx = onp.sort(onp.random.RandomState(0).choice(Xtr.shape[0], B, replace=False))
        masks = onp.asarray(ST.dropout_masks(jax.random.PRNGKey(5), B, 256, 0.1, jnp.float32))
        mu, sd = FE.fit_stats(Xtr[:fe_rows])
        c32 = FE.constants(mu, sd)
        Pd = onp.asarray(TM.make_projection("disc", 0, LINES, FE.BANDS, jnp.float32))
        scale = [float(v) for v in onp.max(FE.map_batches(c32, Xtr[:fe_rows],
                                                          lambda V: TL.disc_scale(V, Pd)), axis=0)]
        ctx.save.update(fe_mean=mu, fe_std=sd, disc_scale=onp.asarray(scale))
    fc = FE.constants(mu, sd, DT)
    x = jnp.asarray(onp.asarray(Xtr[idx]), DT)
    y = jnp.asarray(onp.asarray(Ytr[idx]))
    mk = jnp.asarray(masks, DT)
    ctx.save.update(idx=idx, masks=masks)
    rec["batch"] = dict(B=int(len(idx)), T=int(T), train_indices=[int(i) for i in idx],
                        precision="float64" if X64 else "float32",
                        frontend_constants=f"statistics and disc scale from the first {fe_rows} "
                                           "training rows")
    pooled = [("rtrl", "pooled_features"), ("spatial", "pooled_features")]
    rec.update(tss_block(ctx, "tss/raw/218", CELLS_RAW, None, pooled + [("rtrl", "per_step")],
                         x, y, mk, fd_dirs))
    rec.update(tss_block(ctx, "tss/fe/170", CELLS_FE, fc, pooled, x, y, mk, fd_dirs))
    rec.update(transport_block(ctx, fc, scale, x, y, mk, fd_dirs))
    if not X64 and state_path:
        onp.savez(state_path, **ctx.save)
        rec["state_saved"] = os.path.basename(state_path)
    return rec, ctx.fails


# -- executed training steps: memory and runtime -------------------------------------

#: every implementation the campaign trains or profiles (arm specs, production sizes)
EXECUTED = [
    "raw:tss:rtrl:218:pooled", "raw:tss:spatial:218:pooled",
    "raw:tss:rtrl:218:pooled:streaming", "raw:tss:spatial:218:pooled:streaming",
    "raw:tss:rtrl:218:per_step:streaming",
    "raw:tss:rtrl:170:pooled:fe", "raw:tss:spatial:170:pooled:fe",
    "raw:tss:rtrl:170:pooled:fe:streaming", "raw:tss:spatial:170:pooled:fe:streaming",
    "raw:transport:online:20:pooled:fe", "raw:transport:current:20:pooled:fe",
    "raw:transport:online:20:pooled:fe:streaming", "raw:transport:current:20:pooled:fe:streaming",
    "raw:transport:full:20:pooled:fe", "raw:transport:conventional:20:pooled:fe",
    "raw:transport:conventional_online:20:pooled:fe",
    "raw:transport:conventional_online:20:pooled:fe:streaming",
    "raw:transport:conventional_online:16:pooled:fe:streaming",
    "raw:transport:conventional_online:18:pooled:fe:streaming",
    "raw:alpha_p_s5:full:pooled:fe", "raw:alpha_p_s5:spatial:pooled:fe",
]


def spec_args(spec, T, stats):
    """The runner's Namespace for an arm spec (flags as experiments.transport.arms)."""
    from experiments.transport import arms as AR
    flags = AR.parse(spec)["flags"]
    kv = dict(zip(flags[0::2], flags[1::2]))
    kv = {k.lstrip("-"): v for k, v in kv.items()}
    lines = int(kv["lines"]) if "lines" in kv else None
    return Namespace(arm=kv["arm"], d_model=int(kv.get("d_model", 64)),
                     ssm_size=int(kv.get("ssm_size", 64)), n_layers=int(kv.get("n_layers", 1)),
                     learning=kv["learning"], objective=kv["objective"], norm="layer",
                     final_norm="layer", grad_impl=kv.get("grad_impl", "reverse"), seed=0,
                     lr=1e-3, lr_final=1e-6, epochs=300, weight_decay=1e-4,
                     ssm_weight_decay=None, grad_clip=1.0, label_smoothing=LS,
                     exact_groups="none", seq_len=T, n_in=1, batch=32,
                     cells=int(kv["cells"]) if "cells" in kv else None, lines=lines,
                     projection_seed=0, input_map=kv.get("input_map", "disc"),
                     disc_scale=[1.0] * lines if lines else None,
                     clock_scale=kv.get("clock_scale"),
                     representation=kv.get("representation", "polarized"),
                     frontend=kv.get("frontend", "none"), frontend_stats=stats,
                     tss_time_scale=float(kv.get("tss_time_scale", 1.0)))


def executed_step(spec, T, stats, B=32):
    args = spec_args(spec, T, stats)
    model_, _, state, _ = RB.init_everything(args, 961)
    step = RB.make_step(args, model_)
    state = RB.canonical_state(state)
    x = jax.random.normal(jax.random.PRNGKey(3), (B, T, 1), jnp.float32)
    y = jnp.arange(B) % 10
    rng = jax.random.PRNGKey(4)
    compiled, info = RB.compile_step(step, state, x, y, rng)
    return compiled, info, (state, x, y, rng), RB.executed_storage(args)


def section_memory(Ts, stats, only=None):
    out = {}
    for spec in EXECUTED:
        if only and spec not in only:
            continue
        row = {}
        for T in Ts:
            _, info, _, storage = executed_step(spec, T, stats)
            row[str(T)] = dict(temp_bytes=info.get("temp_bytes"), compile_s=info["compile_s"])
            row["logical_storage_per_sequence"] = storage          # at the last (largest) T
        b0, b1 = row[str(Ts[-2])]["temp_bytes"], row[str(Ts[-1])]["temp_bytes"]
        if b0 is not None and b1 is not None:
            row["temp_bytes_per_step_per_sequence"] = (b1 - b0) / (Ts[-1] - Ts[-2]) / 32
        out[spec] = row
    return out


def section_runtime(T, steps, stats, only=None):
    out = {}
    for spec in EXECUTED:
        if only and spec not in only:
            continue
        compiled, info, (state, x, y, rng), _ = executed_step(spec, T, stats)
        s, loss, _, _ = compiled(state, x, y, rng)
        loss.block_until_ready()
        t0 = time.time()
        for _ in range(steps):
            s, loss, _, _ = compiled(s, x, y, rng)
        loss.block_until_ready()
        dt = (time.time() - t0) / steps
        out[spec] = dict(step_s=dt, projected_epoch_s=dt * 961, temp_bytes=info.get("temp_bytes"),
                         finite=bool(jnp.isfinite(loss)), peak_memory_bytes=RB.peak_memory_bytes())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--state", default=None)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--fd_dirs", type=int, default=2)
    ap.add_argument("--fe_rows", type=int, default=256)
    ap.add_argument("--memory_T", default="161,1600,16000")
    ap.add_argument("--runtime_steps", type=int, default=2)
    ap.add_argument("--only", default="", help="comma list of EXECUTED specs (memory, runtime)")
    ap.add_argument("--skip", default="")
    ap.add_argument("--require_gpu", action="store_true")
    a = ap.parse_args(argv)
    if a.require_gpu and jax.default_backend() != "gpu":
        raise SystemExit("FAIL: --require_gpu but the backend is " + jax.default_backend())
    jax.config.update("jax_default_matmul_precision", "highest")
    skip = set(filter(None, a.skip.split(",")))
    only = set(filter(None, a.only.split(",")))
    data, manifest = SC.load_splits(a.cache, ("train",))
    Xtr, Ytr = data["train"]
    if tuple(Xtr.shape[1:]) != (16000, 1):
        raise SystemExit(f"FAIL: expected the raw cache (16000, 1), got {Xtr.shape[1:]}")
    out = dict(backend=jax.default_backend(), x64=X64, tolerances=dict(
        equal=TOL_EQ, finite_differences=TOL_FD, float32_vs_float64=TOL_F32),
        frontend=FE.describe(), transport=dict(lines=LINES, beta=BETA, input_map="disc"),
        test_array_absent=not os.path.exists(os.path.join(a.cache, "test_x.npy")))
    fails = []
    mu, sd = FE.fit_stats(Xtr[:a.fe_rows])
    stats = dict(mean=[float(v) for v in mu], std=[float(v) for v in sd])
    out["params"] = section_params(FE.constants(mu, sd, DT))
    if not out["params"]["ok"]:
        fails.append(f"parameter counts {out['params']['counts']}")
    if "gradients" not in skip:
        out["gradients"], f = section_gradients(Xtr, Ytr, a.state, a.batch, a.fd_dirs, a.fe_rows)
        fails += f
    if "memory" not in skip:
        out["memory"] = section_memory([int(t) for t in a.memory_T.split(",")], stats, only)
    if "runtime" not in skip:
        out["runtime"] = section_runtime(16000, a.runtime_steps, stats, only)
    out["failures"] = fails
    out["passed"] = not fails
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(dict(passed=out["passed"], failures=fails), indent=2))
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

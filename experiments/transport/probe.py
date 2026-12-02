"""Numerical validation and resource probe for the transport arm (CPU or GPU).

    python -m experiments.transport.probe validate  --out OUT.json [--cache DIR] [--require_gpu]
    python -m experiments.transport.probe resources --out OUT.json [--require_gpu]
    python -m experiments.transport.probe inputs    --out OUT.json --cache DIR

validate   records the measured errors (not pass/fail only), in the precision of
           the process (JAX_ENABLE_X64): oracle parity with the original C++ when
           TRANSPORT_REFERENCE_ROOT is set; exact online vs BPTT in the classifier
           for every objective and several bank sizes at T = 161; the streaming
           implementation; and, with --cache, a real speaker-disjoint training
           batch (bounded registers, Courant range, online vs BPTT); and the
           TRAINING implementations of the priority arms at production size
           (streaming vs the existing reverse mode: gradients with per-sequence
           dropout masks, and one complete optimizer update through train_step).
           Exits non-zero if any exactness criterion fails.
resources  per training step (batch 32, T = 161 unless stated): compiled
           temporary memory from XLA's memory analysis, synchronised step time,
           and sequence-length scaling for the transport rules and the S5 arms.
Refuses to overwrite its output.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from experiments.gp import rawat_benchmark as RB
from s5.structured import rtrl as SR
from s5.transport import line as TL
from s5.transport import model as TM
from s5.tss import model as TSSM

X64 = jax.config.read("jax_enable_x64")
DT = jnp.float64 if X64 else jnp.float32
TOL = 1e-11 if X64 else 2e-4


def _rel(a, b):
    fa, fb = (jax.flatten_util.ravel_pytree(t)[0] for t in (a, b))
    return float(jnp.linalg.norm(fa - fb) / jnp.linalg.norm(fb))


def _model(U, rule, objective, dropout=0.1, training=True):
    readout = "pooled_features" if objective == "pooled_features" else "per_step"
    return TM.BatchTransportClassifier(lines=U, rule=rule, readout=readout, training=training,
                                       mlp_dropout=dropout, projection_seed=0)


def _params(U, x):
    v = _model(U, "full", "per_step").init(
        {"params": jax.random.PRNGKey(1), "dropout": jax.random.PRNGKey(2)},
        x, jnp.ones(x.shape[:2]), None)
    return jax.tree_util.tree_map(lambda a: a.astype(DT), v["params"])


def _loss(model, p, x, y, objective, rng=jax.random.PRNGKey(9)):
    logits = model.apply({"params": p}, x, jnp.ones(x.shape[:2]), None, rngs={"dropout": rng})
    return RB.objective_loss(logits, y, objective, 0.1)[0]


def oracle_section():
    root = os.environ.get("TRANSPORT_REFERENCE_ROOT")
    if not root or not X64:
        return dict(skipped="needs TRANSPORT_REFERENCE_ROOT and float64")
    import tempfile
    from tests import transport_reference as REF
    ref = REF.Reference(tempfile.mkdtemp(prefix="transport_ref_"), root)
    rng = np.random.default_rng(2026)
    feats = []
    for U, T, frozen in [(1, 45, False), (1, 45, True), (4, 161, False), (8, 161, False),
                         (16, 161, False), (8, 400, False)]:
        x = REF.zero_sum_frames(rng, 1, T)[0]
        th = rng.uniform(-np.pi, np.pi, U)
        out, der = ref.features(th, x, frozen)
        X, Y = TL.archived_coordinates(jnp.asarray(x))
        f, r = TL.run(jnp.asarray(th), jnp.repeat(X[:, None], U, 1), jnp.repeat(Y[:, None], U, 1),
                      3, frozen)
        feats.append(dict(lines=U, T=T, frozen=frozen,
                          feature_max_abs_err=float(np.abs(f - out).max()),
                          response_max_abs_err=float(np.abs(r - der).max()),
                          feature_max=float(np.abs(out).max()),
                          response_max=float(np.abs(der).max())))
    from tests.test_transport_reference import _archived_loss, _dataset
    grads = []
    for U, H, T, frozen in [(1, 6, 45, False), (2, 6, 45, True), (4, 6, 45, False),
                            (4, 8, 161, False)]:
        x, n, y, m = _dataset(rng, 4, T, reads=5)
        P = U + H * (24 * U + 2) + 1
        p = rng.normal(size=P) * .4
        p[:U] = rng.uniform(-np.pi, np.pi) + 2 * np.pi * np.arange(U) / U
        c = {k: ref.evaluate(p, x, n, y, m, U, H, k, frozen)[1] for k in (1, 2, 3)}
        c["ad"] = ref.ad(p, x, n, y, m, U, H, frozen)[1]
        j = {r: np.asarray(jax.grad(_archived_loss)(jnp.asarray(p), x, n, y, m, U, H, r, frozen))
             for r in TL.RULES}
        grads.append(dict(lines=U, hidden=H, T=T, frozen=frozen, params=P,
                          scored_reads=int((m > 0).sum()),
                          online_vs_rule1=float(np.abs(j["online"] - c[1]).max()),
                          full_vs_rule3_bptt=float(np.abs(j["full"] - c[3]).max()),
                          full_vs_scalar_ad=float(np.abs(j["full"] - c["ad"]).max()),
                          current_vs_rule2=float(np.abs(j["current"] - c[2]).max()),
                          online_vs_full=float(np.abs(j["online"] - j["full"]).max()),
                          grad_max=float(np.abs(c[3]).max()),
                          current_steering_rel_err=float(
                              np.linalg.norm(j["current"][:U] - j["full"][:U])
                              / np.linalg.norm(j["full"][:U]))))
    return dict(features=feats, gradients=grads)


def classifier_section():
    rows = []
    for U in (1, 4, 16, 32):
        x = jax.random.normal(jax.random.PRNGKey(U), (4, 161, 20), DT)
        y = jnp.arange(4) % 10
        p = _params(U, x)
        for obj in RB.OBJECTIVES:
            g = {r: jax.grad(lambda q: _loss(_model(U, r, obj), q, x, y, obj))(p) for r in TL.RULES}
            rows.append(dict(lines=U, objective=obj,
                             online_vs_full_all=_rel(g["online"], g["full"]),
                             online_vs_full_steering=_rel(g["online"]["steering"], g["full"]["steering"]),
                             current_vs_full_steering=_rel(g["current"]["steering"], g["full"]["steering"])))
    # streaming (no time-indexed storage) against the custom VJP, per_step, dropout off
    stream = []
    for U in (2, 16):
        x = jax.random.normal(jax.random.PRNGKey(40 + U), (3, 161, 20), DT)
        y = jnp.arange(3)
        p = _params(U, x)
        l_ref, g_ref = jax.value_and_grad(
            lambda q: _loss(_model(U, "online", "per_step", 0.0), q, x, y, "per_step"))(p)
        P = TL.init_projection(jax.random.PRNGKey(0), U, 20, DT)
        lg = [TM.streaming_grad(p, x[i], y[i], {}, P) for i in range(3)]
        g = jax.tree_util.tree_map(lambda *a: sum(a) / 3, *[b for _, b in lg])
        stream.append(dict(lines=U, loss_rel_err=float(abs(sum(a for a, _ in lg) / 3 - l_ref) / l_ref),
                           grad_rel_err=_rel(g, g_ref)))
    return rows, stream


def real_section(cache):
    X = np.load(os.path.join(cache, "train_x.npy"), mmap_mode="r")
    Yl = np.load(os.path.join(cache, "train_y.npy"), mmap_mode="r")
    x, y = jnp.asarray(np.asarray(X[:32]), DT), jnp.asarray(np.asarray(Yl[:32]))
    U = 20
    P = TL.init_projection(jax.random.PRNGKey(0), U, 20, DT)
    theta = TL.init_theta(jax.random.PRNGKey(1), U, DT)
    XY = jax.vmap(lambda s: TL.project(s, P))(x)
    c = TL.clock(theta[None, None, :], XY[0], XY[1])[0]
    f, r = jax.vmap(lambda a, b: TL.run(theta, a, b))(*XY)
    p = _params(U, x)
    g = {k: jax.grad(lambda q: _loss(_model(U, k, "per_step"), q, x, y, "per_step"))(p)
         for k in TL.RULES}
    return dict(cache=cache, batch=32, lines=U, T=int(x.shape[1]),
                courant_min=float(c.min()), courant_max=float(c.max()),
                feature_max_abs=float(jnp.abs(f).max()), response_max_abs=float(jnp.abs(r).max()),
                finite=bool(jnp.all(jnp.isfinite(f)) and jnp.all(jnp.isfinite(r))),
                online_vs_full_all=_rel(g["online"], g["full"]),
                online_vs_full_steering=_rel(g["online"]["steering"], g["full"]["steering"]),
                current_vs_full_steering=_rel(g["current"]["steering"], g["full"]["steering"]),
                steering_grad_norm=float(jnp.linalg.norm(g["full"]["steering"])))


def _real(cache, B):
    X = np.load(os.path.join(cache, "train_x.npy"), mmap_mode="r")
    Y = np.load(os.path.join(cache, "train_y.npy"), mmap_mode="r")
    return jnp.asarray(np.asarray(X[:B]), DT), jnp.asarray(np.asarray(Y[:B]))


def _ad(model, p, x, y):
    lg = model.apply({"params": p}, x, jnp.ones(x.shape[:2]), None)
    return RB.objective_loss(lg, y, "per_step", 0.1)[0]


def structured_section(cache):
    """Structured exact forward sensitivities (TSS, single-layer native S5) vs
    reverse mode of the same flax forward map; TSS spatial vs exact."""
    x, y = (_real(cache, 8) if cache else
            (jax.random.normal(jax.random.PRNGKey(0), (8, 161, 20), DT), jnp.arange(8) % 10))
    rows = []
    for cells in (10, 109):
        m = TSSM.BatchTSSClassifier(cells=cells, training=False)
        ms = TSSM.BatchTSSClassifier(cells=cells, training=False, rule="spatial")
        p = jax.tree_util.tree_map(lambda a: a.astype(DT), m.init(
            {"params": jax.random.PRNGKey(cells)}, x[:1], jnp.ones((1, 161)), None)["params"])
        g = jax.grad(lambda q: _ad(m, q, x, y))(p)
        gs = jax.grad(lambda q: _ad(ms, q, x, y))(p)
        _, gr, gp = SR.batch_grad(SR.tss_problem(), SR.tss_split, p, x, y)
        e = SR.tss_join(gr, gp)
        rows.append(dict(model=f"tss P{cells}", structured_vs_reverse_all=_rel(e, g),
                         **{f"structured_vs_reverse_{k}": _rel(e["tss"][k], g["tss"][k])
                            for k in ("log_tau", "omega", "W")},
                         spatial_vs_exact_memory=_rel(gs["tss"], g["tss"])))
    kw = dict(learning="full", objective="per_step", norm="layer", final_norm="layer")
    m = RB.build_model("native_s5", 64, 64, 1, False, **kw)
    p = jax.tree_util.tree_map(lambda a: a.astype(DT), m.init(
        {"params": jax.random.PRNGKey(1), "dropout": jax.random.PRNGKey(2)}, x[:1],
        jnp.ones((1, 161)), None)["params"])
    g = jax.grad(lambda q: _ad(m, q, x, y))(p)
    _, gr, gp = SR.batch_grad(SR.s5_native_problem(p), SR.s5_split, p, x, y)
    seq = g["encoder"]["layers_0"]["seq"]
    rows.append(dict(model="native_s5 64/64/1 fixed input",
                     **{f"structured_vs_reverse_{k}": _rel(gr[k], seq[k])
                        for k in ("Lambda_re", "Lambda_im", "log_step", "B")},
                     structured_vs_reverse_C=_rel(gp["C"], seq["C"]),
                     structured_vs_reverse_readout=_rel({k: gp[k] for k in SR.READOUT},
                                                        {k: g[k] for k in SR.READOUT})))
    return rows


def maps_section(cache):
    """Exact online vs BPTT for the transport bank under BOTH sensory maps."""
    if not cache:
        return dict(skipped="needs --cache")
    x, y = _real(cache, 16)
    out = {}
    for input_map in TL.INPUT_MAPS:
        U = 12
        P = np.asarray(TM.make_projection(input_map, 0, U, 20, jnp.float64))
        scale = None
        if input_map == "disc":
            Xtr = np.load(os.path.join(cache, "train_x.npy"), mmap_mode="r")
            scale = tuple(float(v) for v in TL.disc_scale(Xtr, P))
        mk = lambda r: TM.BatchTransportClassifier(lines=U, rule=r, training=False,
                                                   input_map=input_map, disc_scale=scale)
        p = jax.tree_util.tree_map(lambda a: a.astype(DT), mk("full").init(
            {"params": jax.random.PRNGKey(1)}, x[:1], jnp.ones((1, 161)), None)["params"])
        g = {r: jax.grad(lambda q: _ad(mk(r), q, x, y))(p) for r in TL.RULES}
        out[input_map] = dict(online_vs_full_all=_rel(g["online"], g["full"]),
                              online_vs_full_steering=_rel(g["online"]["steering"], g["full"]["steering"]),
                              current_vs_full_steering=_rel(g["current"]["steering"], g["full"]["steering"]))
    return out


#: the priority group at production size (runner flags -> model)
PRIORITY = {
    "transport-online-U20": ("transport", dict(learning="online", lines=20, input_map="disc"), (0, 0, 0)),
    "tss-rtrl-P177": ("tss", dict(learning="rtrl", cells=177), (0, 0, 0)),
    "alpha_p_s5-spatial-L2": ("alpha_p_s5", dict(learning="spatial"), (64, 64, 2)),
    # g5-clock: the same transport learner with fixed clock multipliers beta
    **{f"transport-online-U20-b{s.replace('/', '_').replace(',', '-')}":
       ("transport", dict(learning="online", lines=20, input_map="disc", clock_scale=s), (0, 0, 0))
       for s in ("1/2", "1/4", "1/8", "1,1/2,1/4,1/8")},
}


def priority_case(name, x, y):
    """One priority arm at production size, as `--grad_impl streaming` trains it:
    the models, initial parameters, per-sequence dropout masks and the
    first-step optimizer state (shared with gate_diagnostic.py)."""
    from argparse import Namespace

    from s5 import streaming_training as ST
    B = x.shape[0]
    arm, o, (d, P, L) = PRIORITY[name]
    o = dict(o)
    if arm == "transport":
        Pd = TM.make_projection("disc", 0, o["lines"], 20, jnp.float32)
        o["disc_scale"] = [float(v) for v in TL.disc_scale(np.asarray(x, np.float32),
                                                           np.asarray(Pd))]
    kw = dict(objective="per_step", norm="layer", final_norm="layer", **o)
    single = RB.build_model(arm, d, P, L, True, batched=False, **kw)
    batched = RB.build_model(arm, d, P, L, True, batched=True, **kw)
    p = single.init({"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)},
                    x[0], jnp.ones(x.shape[1]), None)["params"]
    p = jax.tree_util.tree_map(lambda v: v.astype(DT) if v.dtype == jnp.float32 else v, p)
    masks = ST.dropout_masks(jax.random.PRNGKey(5), B, 256, 0.1, DT)
    args = Namespace(arm=arm, learning=o["learning"], lr=1e-3, lr_final=1e-6, epochs=300,
                     weight_decay=1e-4, ssm_weight_decay=None, grad_clip=1.0)
    tx, sched, _ = RB.make_optimizer(args, 961)
    st = RB.canonical_state(RB.TrainState.create(apply_fn=batched.apply, params=p, tx=tx))
    return dict(arm=arm, single=single, batched=batched, params=p, masks=masks, state=st,
                lr0=float(sched(0)), clip=args.grad_clip)


def training_section(cache, B=8, T=161):
    """Streaming training gradients (what `--grad_impl streaming` executes) vs
    the existing reverse-mode implementations, production sizes, real batch."""
    from flax import linen as nn

    from s5 import streaming_training as ST
    if cache:
        x, y = _real(cache, B)
    else:
        x = jax.random.normal(jax.random.PRNGKey(3), (B, T, 20), DT)
        y = jnp.arange(B) % 10
    rows = []
    for name in PRIORITY:
        c = priority_case(name, x, y)
        arm, single, p, masks, st = c["arm"], c["single"], c["params"], c["masks"], c["state"]
        l1, g1, lg1 = jax.jit(lambda p_: ST.grad_fn(arm, single)(p_, x, y, masks, 0.1))(p)
        l2, g2, lg2 = jax.jit(lambda p_: ST.reference_grads(single, p_, x, y, masks, 0.1))(p)
        m = masks[0]
        with nn.intercept_methods(ST._mask_interceptor(m)):
            ref, l_ref, _, gn_ref = RB.train_step.__wrapped__(
                st, x, y, jax.random.PRNGKey(0), c["batched"], 0.1, "per_step")
        ls, gs, _ = ST.grad_fn(arm, single)(st.params, x, y, jnp.broadcast_to(m, (B, 256)), 0.1)
        new = RB.apply_update(st, gs)
        d_ref = jax.tree_util.tree_map(lambda a, b: a - b, ref.params, st.params)
        d_new = jax.tree_util.tree_map(lambda a, b: a - b, new.params, st.params)
        rows.append(dict(arm=name, B=B, T=int(x.shape[1]), real_data=bool(cache),
                         loss_rel=abs(float(l1 - l2)) / abs(float(l2)),
                         grad_rel=_rel(g1, g2), logits_rel=_rel(lg1, lg2),
                         update_loss_rel=abs(float(ls - l_ref)) / abs(float(l_ref)),
                         update_rel=_rel(d_new, d_ref), grad_norm=float(gn_ref)))
        print("training", json.dumps(rows[-1]), flush=True)
    return rows


def clock_scale_section(cache, B=8):
    """g5-clock: exact online and streaming against BPTT (two-register program),
    production size (U = 20) on a real batch, for every clock-multiplier spec."""
    if not cache:
        return dict(skipped="needs --cache")
    from experiments.transport import clock_scale_check as CS
    xv, yv, scale = CS._data(cache, B)
    rows = [CS.gradient_section(xv, yv, scale, s, B) for s in CS.SPECS]
    for r in rows:
        print("clock_scale", json.dumps(r), flush=True)
    return rows


def validate(args):
    out = dict(precision="float64" if X64 else "float32", backend=jax.default_backend(),
               jax=jax.__version__, tolerance=TOL,
               matmul_precision=jax.config.jax_default_matmul_precision,
               device=str(jax.devices()[0].device_kind))
    out["oracle"] = oracle_section()
    out["classifier"], out["streaming"] = classifier_section()
    out["structured"] = structured_section(args.cache)
    out["maps"] = maps_section(args.cache)
    if args.cache:
        out["real_batch"] = real_section(args.cache)
    out["training"] = training_section(args.cache)
    out["clock_scale"] = clock_scale_section(args.cache)
    fails = [r for r in out["classifier"] if r["online_vs_full_all"] > TOL]
    fails += [r for r in out["streaming"] if r["grad_rel_err"] > TOL]
    if "real_batch" in out and out["real_batch"]["online_vs_full_all"] > TOL:
        fails.append(out["real_batch"])
    stol = 1e-10 if X64 else 3e-3     # float32: stream vs parallel scan, see tests
    for r in out["structured"]:
        if max(v for k, v in r.items() if k.startswith("structured_vs")) > stol:
            fails.append(r)
    ttol, utol = (1e-10, 1e-7) if X64 else (3e-3, 2e-2)
    for r in out["training"]:
        if max(r["loss_rel"], r["grad_rel"], r["logits_rel"], r["update_loss_rel"]) > ttol \
                or r["update_rel"] > utol:
            fails.append(r)
    for r in out["clock_scale"] if isinstance(out["clock_scale"], list) else []:
        if max(r["online_vs_bptt_all"], r["online_vs_bptt_steering"]) > TOL \
                or max(r["streaming_vs_bptt_all"], r["streaming_vs_online_all"]) > ttol:
            fails.append(r)
    for k, r in (out["maps"] if isinstance(out["maps"], dict) else {}).items():
        if isinstance(r, dict) and r.get("online_vs_full_all", 0) > TOL:
            fails.append({k: r})
    for g in out["oracle"].get("gradients", []):
        if max(g["online_vs_rule1"], g["full_vs_rule3_bptt"], g["full_vs_scalar_ad"],
               g["current_vs_rule2"]) > 1e-12 * max(1., g["grad_max"]):
            fails.append(g)
    for f in out["oracle"].get("features", []):
        if max(f["feature_max_abs_err"], f["response_max_abs_err"]) > 1e-12:
            fails.append(f)
    out["passed"] = not fails
    out["failures"] = fails
    return out


# -- resources ----------------------------------------------------------------------

def _arm_step(arm, rule, U=None, d=64, P=64, L=2, B=32, T=161):
    import optax
    kw = dict(learning=rule, objective="per_step", norm="layer", final_norm="layer")
    if arm == "transport":
        kw.update(lines=U)
    m = RB.build_model(arm, d, P, L, True, **kw)
    x = jax.random.normal(jax.random.PRNGKey(0), (B, T, 20), jnp.float32)
    y = jnp.arange(B) % 10
    v = m.init({"params": jax.random.PRNGKey(1), "dropout": jax.random.PRNGKey(2)},
               x[:2], jnp.ones((2, T)), None)
    tx = optax.adamw(1e-3)
    st = RB.TrainState.create(apply_fn=m.apply, params=v["params"], tx=tx)

    def step(st, x, y, rng):
        g = jax.grad(lambda p: RB.loss_and_logits(p, None, m, x, y, rng, True, 0.1, "per_step")[0])(
            st.params)
        return st.apply_gradients(grads=g)
    return step, st, x, y, sum(int(a.size) for a in jax.tree_util.tree_leaves(v["params"]))


def _streaming_step(U, B=32, T=161):
    import optax
    x = jax.random.normal(jax.random.PRNGKey(0), (B, T, 20), jnp.float32)
    y = jnp.arange(B) % 10
    m = _model(U, "online", "per_step", 0.0)
    v = m.init({"params": jax.random.PRNGKey(1), "dropout": jax.random.PRNGKey(2)},
               x[:2], jnp.ones((2, T)), None)
    tx = optax.adamw(1e-3)
    st = RB.TrainState.create(apply_fn=m.apply, params=v["params"], tx=tx)
    Pm = TL.init_projection(jax.random.PRNGKey(0), U, 20, jnp.float32)

    def step(st, x, y, rng):
        _, g = jax.vmap(lambda a, b: TM.streaming_grad(st.params, a, b, {}, Pm))(x, y)
        g = jax.tree_util.tree_map(lambda a: a.mean(0), g)
        return st.apply_gradients(grads=g)
    return step, st, x, y, sum(int(a.size) for a in jax.tree_util.tree_leaves(v["params"]))


def _tss_step(P, rule, B=32, T=161):
    import optax
    m = TSSM.BatchTSSClassifier(cells=P, rule=rule)
    x = jax.random.normal(jax.random.PRNGKey(0), (B, T, 20), jnp.float32)
    y = jnp.arange(B) % 10
    v = m.init({"params": jax.random.PRNGKey(1), "dropout": jax.random.PRNGKey(2)},
               x[:2], jnp.ones((2, T)), None)
    st = RB.TrainState.create(apply_fn=m.apply, params=v["params"], tx=optax.adamw(1e-3))

    def step(st, x, y, rng):
        g = jax.grad(lambda p: RB.loss_and_logits(p, None, m, x, y, rng, True, 0.1, "per_step")[0])(
            st.params)
        return st.apply_gradients(grads=g)
    return step, st, x, y, sum(int(a.size) for a in jax.tree_util.tree_leaves(v["params"]))


def _engine_step(kind, size, B=32, T=161):
    """Training step whose gradient comes from the streaming structured engine
    (dropout off: the engine's readout is deterministic)."""
    import optax
    x = jax.random.normal(jax.random.PRNGKey(0), (B, T, 20), jnp.float32)
    y = jnp.arange(B) % 10
    if kind == "tss":
        m = TSSM.BatchTSSClassifier(cells=size, training=False)
    else:
        m = RB.build_model("native_s5", 64, size, 1, False, learning="full",
                           objective="per_step", norm="layer", final_norm="layer")
    v = m.init({"params": jax.random.PRNGKey(1), "dropout": jax.random.PRNGKey(2)},
               x[:2], jnp.ones((2, T)), None)
    st = RB.TrainState.create(apply_fn=m.apply, params=v["params"], tx=optax.adamw(1e-3))

    def step(st, x, y, rng):
        p = st.params
        if kind == "tss":
            _, gr, gp = SR.batch_grad(SR.tss_problem(), SR.tss_split, p, x, y)
            g = SR.tss_join(gr, gp)
        else:
            _, gr, gp = SR.batch_grad(SR.s5_native_problem(p), SR.s5_split, p, x, y)
            g = jax.tree_util.tree_map(jnp.zeros_like, p)
            g = {**g, **{k: gp[k] for k in SR.READOUT}}
            enc = dict(g["encoder"]); l0 = dict(enc["layers_0"]); seq = dict(l0["seq"])
            seq.update({k: gr[k] for k in ("Lambda_re", "Lambda_im", "log_step", "B")},
                       C=gp["C"], D=gp["D"])
            l0.update(seq=seq, out2=gp["out2"]); enc["layers_0"] = l0; g["encoder"] = enc
        return st.apply_gradients(grads=g)
    return step, st, x, y, sum(int(a.size) for a in jax.tree_util.tree_leaves(v["params"]))


def _measure(builder, reps=5):
    step, st, x, y, n = builder()
    rng = jax.random.PRNGKey(3)
    t0 = time.perf_counter()
    compiled = jax.jit(step).lower(st, x, y, rng).compile()
    compile_s = time.perf_counter() - t0
    ma = compiled.memory_analysis()
    mem = None if ma is None else dict(temp_bytes=int(ma.temp_size_in_bytes),
                                       argument_bytes=int(ma.argument_size_in_bytes),
                                       output_bytes=int(ma.output_size_in_bytes))
    s = compiled(st, x, y, rng)
    jax.block_until_ready(s)
    t0 = time.perf_counter()
    for _ in range(reps):
        s = compiled(s, x, y, rng)
    jax.block_until_ready(s)
    dt = (time.perf_counter() - t0) / reps
    return dict(params=n, compile_s=compile_s, step_s=dt, seq_per_s=x.shape[0] / dt, memory=mem)


def resources(args):
    arms = []
    for U in (12, 20):
        for rule in TL.RULES:
            arms.append((f"transport U{U} {rule}", lambda U=U, rule=rule: _arm_step("transport", rule, U)))
        arms.append((f"transport U{U} online-streaming", lambda U=U: _streaming_step(U)))
    for P in (10, 109):
        for rule in TSSM.RULES:
            arms.append((f"tss P{P} {rule} (reverse mode)", lambda P=P, rule=rule: _tss_step(P, rule)))
        arms.append((f"tss P{P} rtrl-streaming", lambda P=P: _engine_step("tss", P)))
    arms.append(("native_s5 64/64/1 structured-streaming", lambda: _engine_step("s5", 64)))
    for arm in ("native_s5", "alpha_p_s5"):
        for L in (1, 2):
            for rule in ("full", "spatial"):
                arms.append((f"{arm} 64/64/{L} {rule}",
                             lambda arm=arm, rule=rule, L=L: _arm_step(arm, rule, d=64, P=64, L=L)))
    out = dict(backend=jax.default_backend(), batch=32, T=161, objective="per_step",
               device=str(jax.devices()[0]), rows={})
    for name, b in arms:
        out["rows"][name] = _measure(b)
        print(name, json.dumps(out["rows"][name]), flush=True)
    scaling = {}
    for T in (161, 322, 644):
        for name, b in [("tss P109 rtrl (reverse mode)", lambda T=T: _tss_step(109, "rtrl", T=T)),
                        ("tss P109 rtrl-streaming", lambda T=T: _engine_step("tss", 109, T=T)),
                        ("native_s5 64/64/1 structured-streaming", lambda T=T: _engine_step("s5", 64, T=T)),("transport U20 full", lambda T=T: _arm_step("transport", "full", 20, T=T)),
                        ("transport U20 online", lambda T=T: _arm_step("transport", "online", 20, T=T)),
                        ("transport U20 online-streaming", lambda T=T: _streaming_step(20, T=T)),
                        ("native_s5 64/64/2 full", lambda T=T: _arm_step("native_s5", "full", T=T))]:
            scaling[f"{name} T{T}"] = _measure(b, reps=2)
            print(name, T, json.dumps(scaling[f"{name} T{T}"]), flush=True)
    out["sequence_length_scaling"] = scaling
    out["storage_scalars_per_sequence"] = storage_table()
    out["passed"] = True
    return out


def storage_table():
    """Logical persistent real scalars per sequence of each online learner, and the
    forward state of the BPTT/spatial arms (their tape is implementation memory)."""
    t = {}
    for U in (12, 20):
        for r in TL.RULES:
            t[f"transport U{U} {r}"] = TM.storage_scalars(U, r)
    for P in (10, 109, 177):
        t[f"tss P{P} rtrl"] = SR.persistent_scalars(P, 20, 2)
        t[f"tss P{P} spatial"] = dict(state=2 * P, total=2 * P)
    t["native_s5 64/64/1 structured"] = SR.persistent_scalars(32, 64, 3)
    for L in (1, 2):
        t[f"native_s5 64/64/{L} forward state"] = dict(state=64 * L, total=64 * L)
        t[f"alpha_p_s5 64/64/{L} forward state"] = dict(state=64 * L, delayed_input=64 * L,
                                                        total=128 * L)
    return t


def inputs(args):
    """MFCC projection statistics of both sensory maps, the launch angle under
    leading silence, and the effective memory span of a transport line."""
    Xtr = np.load(os.path.join(args.cache, "train_x.npy"), mmap_mode="r")
    Xva = np.load(os.path.join(args.cache, "val_x.npy"), mmap_mode="r")
    rng = np.random.default_rng(0)
    x = np.asarray(Xtr[np.sort(rng.choice(Xtr.shape[0], 2000, replace=False))], np.float64)
    U = 12
    out = dict(cache=args.cache, sample_sequences=2000, lines=U, frame_spacing_ms=10,
               frames=int(x.shape[1]))
    c0 = x[..., 0]
    Pd = np.asarray(TM.make_projection("disc", 0, U, 20, jnp.float64))
    scale = TL.disc_scale(Xtr, Pd)
    v = np.einsum("uan,btn->btua", Pd, x)
    rad = np.sqrt((v * v).sum(-1))
    srad = rad / scale
    q = [0, .001, .01, .1, .5, .9, .99, .999, 1]
    out["disc"] = dict(
        scale=scale.tolist(),
        raw_radius_quantiles=dict(zip(map(str, q), np.quantile(rad, q).tolist())),
        raw_fraction_outside_unit_disc=float((rad > 1).mean()),
        scaled_radius_quantiles=dict(zip(map(str, q), np.quantile(srad, q).tolist())),
        val_saturation_fraction=TL.saturation_fraction(Xva, Pd, scale),
        corr_radius_with_c0=float(np.corrcoef(srad.mean(-1).ravel(), c0.ravel())[0, 1]),
        courant_range_observed=[float((1 - .52 * srad.max()) / 1.52), float((1 + .52 * srad.max()) / 1.52)])
    same = np.abs(np.diff(x, axis=1)).max(-1) < 1e-6
    out["frames"] = dict(
        fraction_repeated_constant_frames=float(same.mean()),
        fraction_sequences_with_constant_padding=float(same.any(1).mean()),
        c0_quantiles_first_frame=np.quantile(c0[:, 0], [.1, .5, .9]).tolist(),
        c0_quantiles_all=np.quantile(c0, [.1, .5, .9]).tolist(),
        exact_zero_frames=int((np.abs(x).max(-1) == 0).sum()))
    first = rad[:, 0] / np.median(rad)
    out["launch_angle"] = dict(
        rule="chi = atan2(Y_0, X_0) of the line's first projected frame (scale invariant: "
             "identical under both maps)",
        first_frame_radius_over_median_quantiles=dict(zip(["0", ".001", ".01", ".5"],
                                                          np.quantile(first, [0, .001, .01, .5]).tolist())),
        min_first_frame_raw_radius=float(rad[:, 0].min()),
        exact_zero_first_frames=int((rad[:, 0] == 0).sum()))
    # memory span: |dR_t / d(X, Y)_t0| of each line on real disc-mapped sequences
    t0 = 40
    theta = TL.init_theta(jax.random.PRNGKey(1), U, jnp.float64)
    spans = []
    for seq in x[:16]:
        X, Y = TL.project(jnp.asarray(seq), jnp.asarray(Pd), "disc", scale)
        def feat_of(dx):
            Xp = X.at[t0].add(dx[0]); Yp = Y.at[t0].add(dx[1])
            return TL.run(theta, Xp, Yp, 2)[0]
        J = jax.jacfwd(feat_of)(jnp.zeros((2, U)))                 # (T, U, 24, 2, U)
        J = jnp.einsum("tujav,uv->tua", J, jnp.eye(U))
        n = jnp.sqrt((J ** 2).sum(-1))                             # (T, U)
        n = n / n.max(0)
        spans.append([int(jnp.max(jnp.where(n[:, u] > .01, jnp.arange(n.shape[0]), 0))) - t0
                      for u in range(U)])
    spans = np.asarray(spans)
    out["memory_span"] = dict(
        definition="frames after an input perturbation at t0=40 until the line's feature "
                   "sensitivity falls below 1% of its peak (real disc-mapped sequences, native clock)",
        frames_quantiles=dict(zip(["min", ".5", "max"], [int(spans.min()), float(np.median(spans)),
                                                          int(spans.max())])),
        ms_median=float(np.median(spans) * 10),
        nominal="12 cells / c with c in [0.316, 1]: 12-38 frames (120-380 ms); neutral 18.2 frames",
        sequence="161 frames = 1.0 s at a 10 ms hop")
    out["passed"] = True
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["validate", "resources", "inputs"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--require_gpu", action="store_true")
    ap.add_argument("--matmul_precision", default="highest",
                    help="the precision training uses (runner default); XLA's GPU "
                         "default 'default' allows TF32 for float32 matmuls")
    a = ap.parse_args(argv)
    jax.config.update("jax_default_matmul_precision", a.matmul_precision)
    if os.path.exists(a.out):
        raise SystemExit(f"REFUSING to overwrite {a.out}")
    if a.require_gpu and jax.default_backend() != "gpu":
        raise SystemExit("REFUSING: --require_gpu but backend is " + jax.default_backend())
    res = {"validate": validate, "resources": resources, "inputs": inputs}[a.mode](a)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(dict(mode=a.mode, passed=res["passed"], out=a.out)))
    if not res["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()

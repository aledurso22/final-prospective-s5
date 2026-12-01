"""Numerical validation and resource probe for the transport arm (CPU or GPU).

    python -m experiments.transport.probe validate  --out OUT.json [--cache DIR] [--require_gpu]
    python -m experiments.transport.probe resources --out OUT.json [--require_gpu]

validate   records the measured errors (not pass/fail only), in the precision of
           the process (JAX_ENABLE_X64): oracle parity with the original C++ when
           TRANSPORT_REFERENCE_ROOT is set; exact online vs BPTT in the classifier
           for every objective and several bank sizes at T = 161; the streaming
           implementation; and, with --cache, a real speaker-disjoint training
           batch (bounded registers, Courant range, online vs BPTT).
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
from s5.transport import line as TL
from s5.transport import model as TM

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


def validate(args):
    out = dict(precision="float64" if X64 else "float32", backend=jax.default_backend(),
               jax=jax.__version__, tolerance=TOL)
    out["oracle"] = oracle_section()
    out["classifier"], out["streaming"] = classifier_section()
    if args.cache:
        out["real_batch"] = real_section(args.cache)
    fails = [r for r in out["classifier"] if r["online_vs_full_all"] > TOL]
    fails += [r for r in out["streaming"] if r["grad_rel_err"] > TOL]
    if "real_batch" in out and out["real_batch"]["online_vs_full_all"] > TOL:
        fails.append(out["real_batch"])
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
        for name, b in [("transport U20 full", lambda T=T: _arm_step("transport", "full", 20, T=T)),
                        ("transport U20 online", lambda T=T: _arm_step("transport", "online", 20, T=T)),
                        ("transport U20 online-streaming", lambda T=T: _streaming_step(20, T=T)),
                        ("native_s5 64/64/2 full", lambda T=T: _arm_step("native_s5", "full", T=T))]:
            scaling[f"{name} T{T}"] = _measure(b, reps=2)
            print(name, T, json.dumps(scaling[f"{name} T{T}"]), flush=True)
    out["sequence_length_scaling"] = scaling
    out["storage_scalars_per_sequence"] = {f"U{U} {r}": TM.storage_scalars(U, r)
                                           for U in (12, 20) for r in TL.RULES}
    out["passed"] = True
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["validate", "resources"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--require_gpu", action="store_true")
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise SystemExit(f"REFUSING to overwrite {a.out}")
    if a.require_gpu and jax.default_backend() != "gpu":
        raise SystemExit("REFUSING: --require_gpu but backend is " + jax.default_backend())
    res = validate(a) if a.mode == "validate" else resources(a)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(dict(mode=a.mode, passed=res["passed"], out=a.out)))
    if not res["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()

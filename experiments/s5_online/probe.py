"""Measurements for the four-arm study that are not accuracy.

Modes (each writes one JSON file; nothing here trains or reads the test split):

``gradcheck``  small causal networks: exact forward sensitivities (RTRL),
               full-sequence forward mode and the online spatial-only rule
               against BPTT, under every objective, prospective law and causal
               norm. The numerical gate that must pass before any grid runs.
``gradients``  full-size Rawat models on real TRAIN batches: spatial-only
               gradient vs full-BPTT gradient (cosine, relative error, norm
               ratio) per parameter group, at identical parameters and objective.
``scaling``    full-size train step vs sequence length T: compile time,
               synchronized steady step time, throughput and allocator peak,
               for each arm x learning rule. Synthetic inputs of the real width.
``online_scaling``  small network: BPTT vs dense RTRL vs spatial-online cost vs T.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as onp

ARMS = ("native_s5", "alpha_p_s5")


def _meta():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = None
    dev = jax.devices()[0]
    return dict(commit=commit, jax=jax.__version__, backend=jax.default_backend(),
                device=str(getattr(dev, "device_kind", dev)), host=platform.node(),
                x64=bool(jax.config.read("jax_enable_x64")),
                slurm_job=os.environ.get("SLURM_JOB_ID"))


def _peak():
    try:
        st = jax.devices()[0].memory_stats()
        return None if not st else int(st.get("peak_bytes_in_use", 0)) or None
    except Exception:
        return None


# ------------------------------------------------------------------ gradcheck

def gradcheck(T=24, seeds=(0, 1, 2)):
    from s5.online import estimators as E, metrics as M, network as N, objectives as O
    dt = jnp.float64 if jax.config.read("jax_enable_x64") else jnp.float32
    rows, worst = [], {}
    for pros in ("none", "alpha", "direct"):
        for norm in ("layer", "frozen_batch"):
            for name in O.OBJECTIVES:
                for seed in seeds:
                    cfg = N.NetConfig(prospective=pros, norm=norm, n_layers=3)
                    th = N.init_params(jax.random.PRNGKey(seed), cfg, dt)
                    st = N.frozen_batch_stats(jax.random.PRNGKey(seed + 7), cfg, dt) \
                        if norm == "frozen_batch" else None
                    u = jax.random.normal(jax.random.PRNGKey(seed + 3), (T, cfg.n_in), dt)
                    obj = O.make(name, cfg.n_classes)
                    ref = E.bptt(th, u, seed % cfg.n_classes, cfg, obj, st)
                    rep = {k: M.compare(E.ESTIMATORS[k](th, u, seed % cfg.n_classes, cfg, obj, st), ref)
                           for k in ("forward_mode", "rtrl", "spatial_online")}
                    sp_ref = E.spatial_stopgrad(th, u, seed % cfg.n_classes, cfg, obj, st)
                    rep["spatial_online_vs_stopgrad"] = M.compare(
                        E.ESTIMATORS["spatial_online"](th, u, seed % cfg.n_classes, cfg, obj, st), sp_ref)
                    rows.append(dict(prospective=pros, norm=norm, objective=name, seed=seed, **rep))
                    for k in ("forward_mode", "rtrl", "spatial_online_vs_stopgrad"):
                        worst[k] = max(worst.get(k, 0.0), rep[k]["all"]["rel_err"])
    tol = 1e-10 if jax.config.read("jax_enable_x64") else 5e-4
    return dict(rows=rows, worst_rel_err=worst, tolerance=tol,
                passed=all(v < tol for v in worst.values()))


# ------------------------------------------------------------------ full-size helpers

def _model_and_state(arm, learning, objective, norm, final_norm, d_model, ssm_size,
                     n_layers, T, seed=0, batch=32):
    from experiments.gp import rawat_benchmark as RB
    from dataloaders import speech_commands10 as SC
    from flax.training import train_state  # noqa: F401
    model = RB.build_model(arm, d_model, ssm_size, n_layers, True, learning,
                           objective, norm, final_norm)
    v = model.init({"params": jax.random.PRNGKey(seed), "dropout": jax.random.PRNGKey(seed + 1)},
                   jnp.zeros((2, T, SC.N_MFCC)), jnp.ones((2, T)), None)
    args = argparse.Namespace(lr=1e-3, lr_final=1e-6, epochs=1, grad_clip=1.0,
                              weight_decay=1e-4, ssm_weight_decay=None)
    tx, _, _ = RB.make_optimizer(args, 1000)
    state = RB.TrainState.create(apply_fn=model.apply, params=v["params"], tx=tx,
                                 batch_stats=v.get("batch_stats"))
    return RB, model, state


def gradients(data_cache, arms, objective, norm, final_norm, d_model, ssm_size, n_layers,
              n_batches=4, batch=32, seed=0):
    from dataloaders import speech_commands10 as SC
    from s5.online.metrics import compare
    data, manifest = SC.load_splits(data_cache, ("train",))
    X, Y = data["train"]
    out = []
    for arm in arms:
        RB, m_full, state = _model_and_state(arm, "full", objective, norm, final_norm,
                                             d_model, ssm_size, n_layers, SC.N_FRAMES, seed)
        _, m_sp, _ = _model_and_state(arm, "spatial", objective, norm, final_norm,
                                      d_model, ssm_size, n_layers, SC.N_FRAMES, seed)

        def grad(model, x, y):
            fn = lambda p: RB.loss_and_logits(p, state.batch_stats, model, x, y,
                                              jax.random.PRNGKey(0), True, 0.1, objective)[0]
            return jax.jit(jax.grad(fn))(state.params)
        for b, idx in enumerate(SC.epoch_batches(X.shape[0], batch, seed, 0)):
            if b >= n_batches:
                break
            sel = onp.sort(idx)
            x, y = jnp.asarray(onp.asarray(X[sel])), jnp.asarray(Y[sel])
            out.append(dict(arm=arm, batch=b, spatial_vs_full=_group_rawat(
                compare, grad(m_sp, x, y), grad(m_full, x, y))))
    return dict(rows=out, objective=objective, norm=norm, final_norm=final_norm,
                split_scheme=manifest.get("split_scheme", "legacy"),
                note="dropout rng fixed and shared; parameters at initialization")


def _group_rawat(compare, est, ref):
    """Regroup the Flax tree into poles / B / C,D / rest, then compare."""
    def regroup(tree):
        flat = {jax.tree_util.keystr(k): v for k, v in jax.tree_util.tree_flatten_with_path(tree)[0]}
        g = {}
        for k, v in flat.items():
            name = ("poles" if any(s in k for s in ("Lambda_re", "Lambda_im", "log_step")) else
                    "input_B" if "['B']" in k else
                    "output_CD" if ("['C']" in k or "['D']" in k) and "seq" in k else
                    "encoder_rest" if "encoder" in k else "readout_head")
            g.setdefault(name, []).append(jnp.ravel(v))
        return {k: {"v": jnp.concatenate(v)} for k, v in g.items()}
    a, b = regroup(est), regroup(ref)
    return {k: compare(a[k], b[k])["all"] for k in b} | {"all": compare(est, ref)["all"]}


def scaling(lengths, arms, learnings, objective_for, norm, final_norm, d_model, ssm_size,
            n_layers, batch, repeats=5):
    from dataloaders import speech_commands10 as SC
    rows = []
    for T in lengths:
        for arm in arms:
            for learning in learnings:
                objective = objective_for(learning)
                RB, model, state = _model_and_state(arm, learning, objective, norm, final_norm,
                                                    d_model, ssm_size, n_layers, T)
                x = jax.random.normal(jax.random.PRNGKey(0), (batch, T, SC.N_MFCC))
                y = jnp.arange(batch) % RB.D_OUTPUT
                rng = jax.random.PRNGKey(1)
                try:
                    t0 = time.perf_counter()
                    state, loss, *_ = RB.train_step(state, x, y, rng, model, 0.1, objective)
                    jax.block_until_ready((state, loss))
                    compile_s = time.perf_counter() - t0
                    times = []
                    for _ in range(repeats):
                        t0 = time.perf_counter()
                        state, loss, *_ = RB.train_step(state, x, y, rng, model, 0.1, objective)
                        jax.block_until_ready((state, loss))
                        times.append(time.perf_counter() - t0)
                    rows.append(dict(T=T, arm=arm, learning=learning, objective=objective,
                                     compile_plus_first_s=compile_s,
                                     step_s_median=float(onp.median(times)),
                                     seq_per_s=batch / float(onp.median(times)),
                                     peak_bytes=_peak(), finite=bool(jnp.isfinite(loss))))
                except Exception as e:  # out of memory is a measurement, not a crash
                    rows.append(dict(T=T, arm=arm, learning=learning, error=repr(e)[:300]))
                print(json.dumps(rows[-1]), flush=True)
    return dict(rows=rows, batch=batch, d_model=d_model, ssm_size=ssm_size, n_layers=n_layers,
                norm=norm, final_norm=final_norm,
                note="peak_bytes is the process-wide allocator peak so far (monotone)")


def online_scaling(lengths, repeats=3):
    from s5.online import estimators as E, network as N, objectives as O
    dt = jnp.float64 if jax.config.read("jax_enable_x64") else jnp.float32
    cfg = N.NetConfig(prospective="alpha", norm="layer", n_layers=2)
    th = N.init_params(jax.random.PRNGKey(0), cfg, dt)
    obj = O.make("per_step", cfg.n_classes)
    rows = []
    for T in lengths:
        u = jax.random.normal(jax.random.PRNGKey(1), (T, cfg.n_in), dt)
        for name in ("bptt", "rtrl", "spatial_online"):
            f = jax.jit(lambda th, u, name=name: E.ESTIMATORS[name](th, u, 1, cfg, obj))
            t0 = time.perf_counter(); jax.block_until_ready(f(th, u)); c = time.perf_counter() - t0
            ts = []
            for _ in range(repeats):
                t0 = time.perf_counter(); jax.block_until_ready(f(th, u)); ts.append(time.perf_counter() - t0)
            rows.append(dict(T=T, estimator=name, compile_s=c, run_s=float(onp.median(ts))))
    n_theta = sum(x.size for x in jax.tree_util.tree_leaves(th))
    n_carry = sum(x.size for x in jax.tree_util.tree_leaves(N.init_carry(cfg)))
    return dict(rows=rows, n_theta=n_theta, n_carry=n_carry,
                memory_model={"bptt": "O(T * carry)", "rtrl": f"O(carry * theta) = {n_carry}x{n_theta}",
                              "spatial_online": "O(theta)"})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gradcheck", "gradients", "scaling", "online_scaling"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--data_cache")
    ap.add_argument("--objective", default="per_step")
    ap.add_argument("--matched", action="store_true",
                    help="scaling: use --objective for both rules (default: published pairing)")
    ap.add_argument("--norm", default="layer", choices=["batch", "layer"])
    ap.add_argument("--final_norm", default="layer", choices=["default", "layer"])
    ap.add_argument("--d_model", type=int, default=32)
    ap.add_argument("--ssm_size", type=int, default=32)
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lengths", default="161,322,644,1288,2576")
    ap.add_argument("--n_batches", type=int, default=4)
    ap.add_argument("--require_gpu", action="store_true")
    a = ap.parse_args(argv)
    if a.require_gpu and jax.default_backend() != "gpu":
        raise SystemExit(f"REFUSING: backend is {jax.default_backend()!r}")
    if os.path.exists(a.out):
        raise SystemExit(f"REFUSING to overwrite {a.out}")
    jax.config.update("jax_default_matmul_precision", "highest")
    lengths = [int(t) for t in a.lengths.split(",")]
    if a.mode == "gradcheck":
        res = gradcheck()
    elif a.mode == "gradients":
        res = gradients(a.data_cache, ARMS, a.objective, a.norm, a.final_norm, a.d_model,
                        a.ssm_size, a.n_layers, a.n_batches, a.batch)
    elif a.mode == "scaling":
        from experiments.gp.rawat_benchmark import PUBLISHED_OBJECTIVE
        pick = (lambda l: a.objective) if a.matched else (lambda l: PUBLISHED_OBJECTIVE[l])
        res = scaling(lengths, ARMS, ("full", "spatial"), pick, a.norm, a.final_norm,
                      a.d_model, a.ssm_size, a.n_layers, a.batch)
    else:
        res = online_scaling(lengths)
    res["meta"] = _meta() | {"mode": a.mode, "argv": vars(a)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=2, default=float)
    if a.mode == "gradcheck":
        print(json.dumps({"passed": res["passed"], "worst_rel_err": res["worst_rel_err"]}))
        if not res["passed"]:
            raise SystemExit(1)
    return res


if __name__ == "__main__":
    main()

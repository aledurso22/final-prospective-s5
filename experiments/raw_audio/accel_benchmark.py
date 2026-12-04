"""Original vs accelerated EXECUTION of the transport arms on raw audio (GPU).

Trains nothing. For each transport rule and each execution variant it builds
the runner's own batched model (experiments.gp.rawat_benchmark.build_model,
the raw-campaign flags: 20 lines, disc map, beta = 1/200, envelope20 front end,
pooled objective, LayerNorm readout) and measures, at T = 16000 and batch 32:

  compile_s        lower + compile of the loss-and-gradient step (and of the
                   evaluation forward)
  step_s           steady-state execution time of value_and_grad of the
                   runner's training loss (`loss_and_logits`, dropout on, the
                   same rng), median over --repeats synchronised calls
  eval_s           the same for the evaluation forward (training=False)
  temp_bytes       XLA's compiled temporary memory of the step
  init             the initial parameters of the variant equal the original's
                   bit for bit (same parameter tree and values)
  forward parity   training loss and logits, evaluation logits vs the original
  gradient parity  every gradient leaf vs the original: rel = max over leaves
                   of max|a - b| / max|b| (the campaign checks' metric), the
                   global relative norm, and whether it is bitwise identical

Parity passes at the campaign checks' float32 tolerance (--tol 3e-3); bitwise
identity is reported separately. Fusion alone keeps the per-tick program and
is expected to be bitwise; unrolling lets XLA fuse consecutive front-end
samples, which changes float32 rounding of the IIR filters (~1e-6).

Variants (`--variants`): u<k> = the original program with lax.scan unroll k
(u1 IS the original program: two scans, front end then lines); f<k> = front
end fused into the line scan (s5/transport/fused.py) with unroll k.

Reads the first `--fe_rows` TRAINING sequences only (front-end statistics and
disc scale, as campaign_check) and the first --batch of them as the batch; the
validation and test arrays are never opened. `--synthetic` (no cache) is for a
structural CPU run only and is not evidence.

  python -m experiments.raw_audio.accel_benchmark --data_cache <raw cache> \
      --out accel.json
"""
from __future__ import annotations

import os

os.environ.setdefault("XLA_FLAGS", "--xla_gpu_deterministic_ops=true")   # as study_common.sh

import argparse
import json
import statistics
import time

import jax
import jax.numpy as jnp
import numpy as onp

from dataloaders import speech_commands10 as SC
from experiments.gp import rawat_benchmark as RB
from s5 import acoustic_frontend as FE
from s5.transport import line as TL
from s5.transport import model as TM

LINES = 20
BETA = "1/200"
#: (name, learning, representation): raw-c1 (online, current) and raw-c2
#: (full, conventional_online) transport arms
RULES = {"online": ("online", "polarized"), "current": ("current", "polarized"),
         "full": ("full", "polarized"), "conventional_online": ("online", "conventional")}


def rel(a, b):
    """max over leaves of max|a-b| / max|b| (the existing suites' metric)."""
    out = 0.0
    for u, v in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        out = max(out, float(jnp.max(jnp.abs(u - v)) / (jnp.max(jnp.abs(v)) + 1e-30)))
    return out


def rel_global(a, b):
    fa = jnp.concatenate([v.ravel() for v in jax.tree_util.tree_leaves(a)])
    fb = jnp.concatenate([v.ravel() for v in jax.tree_util.tree_leaves(b)])
    return float(jnp.linalg.norm(fa - fb) / jnp.linalg.norm(fb))


def bitwise(a, b):
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return (jax.tree_util.tree_structure(a) == jax.tree_util.tree_structure(b)
            and all(bool(jnp.array_equal(u, v)) for u, v in zip(la, lb)))


def parse_variant(v):
    if len(v) < 2 or v[0] not in "uf" or not v[1:].isdigit() or int(v[1:]) < 1:
        raise ValueError(f"variant {v!r}: u<k> (original program, unroll k) or f<k> (fused)")
    return dict(name=v, fused=v[0] == "f", unroll=int(v[1:]))


def build(rule, variant, fc, scale, training):
    learning, rep = RULES[rule]
    if not training:                      # the runner's evaluation model: rule full
        learning = "full"
    return RB.build_model("transport", 64, 64, 1, training, learning=learning,
                          objective="pooled_features", norm="layer", final_norm="layer",
                          lines=LINES, input_map="disc", disc_scale=scale, clock_scale=BETA,
                          n_in=1, frontend=fc, representation=rep,
                          scan_unroll=variant["unroll"], fused_frontend=variant["fused"])


def timed(f, args, repeats):
    out = f(*args)
    jax.block_until_ready(out)                                    # warm-up
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        jax.block_until_ready(f(*args))
        ts.append(time.perf_counter() - t0)
    return out, dict(median_s=statistics.median(ts), min_s=min(ts), max_s=max(ts),
                     repeats=repeats)


def compile_(fn, *args):
    t0 = time.perf_counter()
    c = jax.jit(fn).lower(*args).compile()
    info = dict(compile_s=time.perf_counter() - t0)
    try:
        ma = c.memory_analysis()
        info.update(temp_bytes=int(ma.temp_size_in_bytes),
                    argument_bytes=int(ma.argument_size_in_bytes),
                    output_bytes=int(ma.output_size_in_bytes))
    except Exception as e:                                         # backend without it
        info["memory_analysis_error"] = repr(e)
    return c, info


def measure(rule, variant, fc, scale, x, y, repeats, seed):
    model = build(rule, variant, fc, scale, True)
    eval_model = build(rule, variant, fc, scale, False)
    T = x.shape[1]
    params = model.init({"params": jax.random.PRNGKey(seed),
                         "dropout": jax.random.PRNGKey(seed + 1)},
                        jnp.zeros((2, T, 1), x.dtype), jnp.ones((2, T)), None)["params"]
    rng = jax.random.PRNGKey(seed + 2)

    def step(p, x, y, rng):
        f = lambda q: RB.loss_and_logits(q, None, model, x, y, rng, True, 0.1,
                                         "pooled_features")
        (loss, (logits, _)), g = jax.value_and_grad(f, has_aux=True)(p)
        return loss, logits, g

    def forward(p, x, y):
        return RB.loss_and_logits(p, None, eval_model, x, y, None, False, 0.0,
                                  "pooled_features")[1][0]

    cs, info_s = compile_(step, params, x, y, rng)
    ce, info_e = compile_(forward, params, x, y)
    (loss, logits, g), t_step = timed(cs, (params, x, y, rng), repeats)
    ev, t_eval = timed(ce, (params, x, y), max(2, repeats // 2))
    out = dict(rule=rule, variant=variant["name"], fused=variant["fused"],
               unroll=variant["unroll"], step=dict(info_s, **t_step),
               eval=dict(info_e, **t_eval), peak_bytes_in_use_cumulative=RB.peak_memory_bytes())
    return out, dict(params=params, loss=loss, logits=logits, grads=g, eval_logits=ev)


def parity(new, ref):
    return dict(init_bitwise=bitwise(new["params"], ref["params"]),
                loss_abs=float(jnp.abs(new["loss"] - ref["loss"])),
                logits_rel=rel(new["logits"], ref["logits"]),
                eval_logits_rel=rel(new["eval_logits"], ref["eval_logits"]),
                forward_bitwise=bitwise((new["loss"], new["logits"], new["eval_logits"]),
                                        (ref["loss"], ref["logits"], ref["eval_logits"])),
                grad_rel=rel(new["grads"], ref["grads"]),
                grad_rel_global=rel_global(new["grads"], ref["grads"]),
                steering_grad_rel=rel(new["grads"]["steering"], ref["grads"]["steering"]),
                grad_bitwise=bitwise(new["grads"], ref["grads"]))


def data(a):
    if a.synthetic:
        r = onp.random.default_rng(0)
        X = (0.1 * r.standard_normal((max(a.fe_rows, a.batch), a.T, 1))).astype(onp.float32)
        Y = r.integers(0, 10, X.shape[0]).astype(onp.int32)
        return X, Y, dict(source="synthetic (structural run, not evidence)")
    d, manifest = SC.load_splits(a.data_cache, ("train",))         # never val / test
    X, Y = d["train"]
    if tuple(X.shape[1:]) != (16000, 1):
        raise SystemExit(f"REFUSING: expected the raw cache (16000, 1), got {X.shape[1:]}")
    return X, Y, dict(source=a.data_cache, split="train",
                      file_list_sha256=manifest.get("file_list_sha256"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data_cache", default=None, help="the raw cache (train split only)")
    ap.add_argument("--synthetic", action="store_true", help="structural CPU run, no cache")
    ap.add_argument("--T", type=int, default=16000, help="synthetic only")
    ap.add_argument("--rules", default="online current full conventional_online")
    ap.add_argument("--variants", default="u1 u8 u32 f1 f8 f32",
                    help="u1 = the original program and the parity reference")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--fe_rows", type=int, default=512)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tol", type=float, default=3e-3,
                    help="forward and gradient parity (rel): the campaign checks' float32 "
                         "tolerance for equal implementations (campaign_check TOL_EQ); "
                         "bitwise identity is reported separately")
    ap.add_argument("--allow_cpu", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if bool(a.synthetic) == bool(a.data_cache):
        ap.error("give exactly one of --data_cache and --synthetic")
    RB.require_gpu(a.allow_cpu)
    jax.config.update("jax_default_matmul_precision", "highest")   # as the runner
    variants = [parse_variant(v) for v in a.variants.split()]
    if variants[0]["name"] != "u1":
        variants.insert(0, parse_variant("u1"))
    rules = a.rules.split()
    for r in rules:
        if r not in RULES:
            ap.error(f"rule {r!r} not in {list(RULES)}")

    X, Y, src = data(a)
    # front-end statistics and disc scale from TRAINING rows (as campaign_check)
    mu, sd = FE.fit_stats(X[:a.fe_rows])
    fc = FE.constants(mu, sd)
    Pd = onp.asarray(TM.make_projection("disc", 0, LINES, FE.BANDS, jnp.float32))
    scale = [float(v) for v in onp.max(FE.map_batches(
        fc, X[:a.fe_rows], lambda V: TL.disc_scale(V, Pd)), axis=0)]
    x = jnp.asarray(onp.asarray(X[:a.batch], onp.float32))
    y = jnp.asarray(onp.asarray(Y[:a.batch]))

    dev = jax.devices()[0]
    report = dict(device=dict(kind=dev.device_kind, platform=dev.platform,
                              jax=jax.__version__, xla_flags=os.environ.get("XLA_FLAGS")),
                  data=src, T=int(x.shape[1]), batch=int(x.shape[0]), lines=LINES,
                  beta=BETA, tol=a.tol, results=[], failures=[])
    print(f"device {dev.device_kind}  T={x.shape[1]} batch={x.shape[0]}")
    hdr = (f"{'rule':20s} {'var':4s} {'compile':>8s} {'step_s':>8s} {'speedup':>7s} "
           f"{'eval_s':>8s} {'temp_GB':>8s} {'fwd_rel':>9s} {'grad_rel':>9s} bitwise")
    print(hdr)
    for rule in rules:
        ref, base_t = None, None
        for v in variants:
            res, vals = measure(rule, v, fc, scale, x, y, a.repeats, a.seed)
            if ref is None:
                ref, base_t = vals, res["step"]["median_s"]
            p = parity(vals, ref)
            res.update(parity=p, speedup=base_t / res["step"]["median_s"])
            ok = (p["init_bitwise"] and p["logits_rel"] <= a.tol
                  and p["eval_logits_rel"] <= a.tol and p["grad_rel"] <= a.tol)
            res["parity_ok"] = bool(ok)
            if not ok:
                report["failures"].append(f"{rule}/{v['name']}: {p}")
            report["results"].append(res)
            print(f"{rule:20s} {v['name']:4s} {res['step']['compile_s']:8.1f} "
                  f"{res['step']['median_s']:8.4f} {res['speedup']:7.2f} "
                  f"{res['eval']['median_s']:8.4f} {res['step'].get('temp_bytes', 0) / 1e9:8.2f} "
                  f"{max(p['logits_rel'], p['eval_logits_rel']):9.2e} {p['grad_rel']:9.2e} "
                  f"{'yes' if p['grad_bitwise'] and p['forward_bitwise'] else 'no'}"
                  f"{'' if ok else '  PARITY FAIL'}", flush=True)
    report["passed"] = not report["failures"]
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(report, fh, indent=1)
    print("ACCEL_BENCHMARK=" + ("PASS" if report["passed"] else "FAIL"))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

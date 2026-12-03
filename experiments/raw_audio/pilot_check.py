"""Pre-training validation of the raw-waveform alpha-P-S5 pilot at T = 16000.

    # 1. float32 (training precision): saves the shared state for step 2
    JAX_ENABLE_X64=0 python -m experiments.raw_audio.pilot_check --cache C \
        --state S.npz --out check_x32.json
    # 2. float64: exactness, and the float32 gradients of step 1 against float64
    JAX_ENABLE_X64=1 python -m experiments.raw_audio.pilot_check --cache C \
        --state S.npz --out check_x64.json

Reads TRAINING sequences only (`load_splits(cache, ("train",))`); never the test
split. Configurations (all alpha-P-S5, width/state 64, two layers, causal
LayerNorm, the runner's own modules):

    full/per_step  full/pooled  spatial/per_step  spatial/pooled
    (+ spatial/per_step through the streaming engine)

Sections
  data       manifest input (16000 x 1), no test array, training statistics of
             the cached rows, sequence-length-dependent INPUT buffers of every
             implementation (what the code materialises per sequence)
  params     identical parameter trees and counts for every configuration
  gradients  on B real training sequences at T = 16000, the EXECUTED gradient
             (parallel associative scan) against
               - the same network with a SEQUENTIAL scan (every configuration)
               - the streaming engine (spatial/per_step)
               - central finite differences along random directions (full
                 BPTT, float64 only; the spatial rule is a surrogate with no
                 loss of which it is the gradient)
               - one layer at production size against the sequential
                 reference recurrence of tests/test_online_training.py
                 (full and spatial: forward values and every parameter)
               - float32 against float64 (step 2, the same params and data)
             plus a check that spatial differs from full (a genuine truncation)
  memory     XLA plan of the runner's compiled training step (batch 32) at
             T = 161, 1600, 16000 per configuration: temp bytes and their slope
  runtime    steady-state time of that step at T = 16000 on this backend

Tolerances are the existing suites' (tests/test_streaming_training.py,
tests/test_online_gradients.py): equal implementations agree to 1e-10 in
float64 and 3e-3 in float32 (max-abs per leaf relative to the leaf); finite
differences to 1e-6. They are not adjusted for the longer sequence: a failure
is reported as a failure.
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
from dataloaders import speech_commands_raw as RAW
from experiments.gp import rawat_benchmark as RB
from s5 import rawat_s5 as RS
from s5 import streaming_training as ST
from s5.online import network as N

X64 = jax.config.read("jax_enable_x64")
DT = jnp.float64 if X64 else jnp.float32
TOL_EQ = 1e-10 if X64 else 3e-3
TOL_FD = 1e-6
TOL_F32 = 3e-3
LS = 0.1
D, L = 64, 2
CONFIGS = [("full", "per_step"), ("full", "pooled_features"),
           ("spatial", "per_step"), ("spatial", "pooled_features")]


def key(c):
    return f"{c[0]}/{c[1]}"


def model(rule, obj, batched=False):
    return RB.build_model("alpha_p_s5", D, D, L, True, learning=rule, objective=obj,
                          norm="layer", final_norm="layer", batched=batched)


def leaves(t):
    return [(jax.tree_util.keystr(p), v) for p, v in jax.tree_util.tree_leaves_with_path(t)]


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


# -- the executed gradient, any objective, explicit per-sequence dropout masks ----

def grads(m, params, x, y, masks, obj):
    """Mean loss and mean gradient of the single-sequence module (reverse mode,
    its own scan_grad_mode), the readout dropout fixed to `masks`."""
    def one(xs, ys, mk):
        def loss(p):
            with nn.intercept_methods(ST._mask_interceptor(mk)):
                lg = m.apply({"params": p}, xs, jnp.ones(xs.shape[:1]), None,
                             rngs={"dropout": jax.random.PRNGKey(0)})
            tgt = optax.smooth_labels(jax.nn.one_hot(ys, 10), LS)
            if obj == "per_step":
                return optax.softmax_cross_entropy(lg, jnp.broadcast_to(tgt, lg.shape)).mean()
            return optax.softmax_cross_entropy(lg, tgt)
        return jax.value_and_grad(loss)(params)
    l, g = jax.vmap(one)(x, y, masks)
    return l.mean(), jax.tree_util.tree_map(lambda v: v.mean(0), g)


def sequential_scan(a_bar, drive, reset_mask=None):
    """h_k = a_bar h_{k-1} + drive_k by lax.scan (replaces the associative scan)."""
    assert reset_mask is None

    def body(h, d):
        h = a_bar * h + d
        return h, h
    _, hs = jax.lax.scan(body, jnp.zeros_like(drive[0]), drive)
    return hs


class sequential:
    """Context manager: the substrate's diagonal scan runs sequentially."""
    def __enter__(self):
        self.saved = RS.diagonal_scan_drive
        RS.diagonal_scan_drive = sequential_scan

    def __exit__(self, *a):
        RS.diagonal_scan_drive = self.saved


def layer_reference(params, x, w, spatial):
    """Sequential recurrence from the validated reference coefficients
    (tests/test_online_training.py::_reference, alpha-P-S5)."""
    layer = {"Lambda_re": params["Lambda_re"], "Lambda_im": params["Lambda_im"],
             "B_re": params["B"][..., 0], "B_im": params["B"][..., 1],
             "log_step": params["log_step"][:, 0]}
    cfg = N.NetConfig(prospective="alpha", clip_eigs=RS.ARMS["alpha_p_s5"]["clip_eigs"], norm="none")
    A, Bp, Bm = N.coefficients(layer, cfg)
    C = params["C"][..., 0] + 1j * params["C"][..., 1]
    sg = jax.lax.stop_gradient if spatial else (lambda v: v)

    def body(carry, xt):
        s, xp = carry
        s2 = A * sg(s) + Bp @ xt + Bm @ sg(xp)
        return (s2, xt), 2 * jnp.real(C @ s2) + params["D"] * xt
    _, ys = jax.lax.scan(body, (jnp.zeros(A.shape, A.dtype), jnp.zeros_like(x[0])), x)
    return (ys * w).sum(), ys


# -- sections -----------------------------------------------------------------------

def section_data(cache, manifest, Xtr):
    T, n_in, kind = RAW.input_spec(manifest)
    rows = onp.asarray(Xtr[:256], onp.float64)
    P = D // 2
    per_layer_rev = {"layernorm_out": T * D, "delayed_input_copy (two-tap x_{k-1})": T * D,
                     "drive (complex)": 2 * T * P, "A_bar broadcast for the associative scan (complex)": 2 * T * P,
                     "states (complex)": 2 * T * P, "C h + D u": T * D, "half_glu1": 2 * T * D}
    return dict(
        input=manifest.get("input"), seq_len=T, n_in=n_in, kind=kind,
        ok_shape=(T, n_in, kind) == (16000, 1, "raw") and tuple(Xtr.shape[1:]) == (16000, 1),
        test_array_absent=not os.path.exists(os.path.join(cache, "test_x.npy")),
        counts=manifest["counts"], standardization=manifest["standardization"],
        first_256_train_rows=dict(mean=float(rows.mean()), std=float(rows.std()),
                                  max_abs=float(onp.abs(rows).max())),
        input_buffers=dict(
            note="reals per sequence that depend on T (batch 32 multiplies them); the "
                 "compiled plan in section memory is the measured figure",
            argument_x=T * n_in,
            reverse_mode_per_layer=per_layer_rev,
            reverse_mode_per_layer_total=sum(per_layer_rev.values()),
            spatial_extra_per_layer={"rebuild (complex)": 2 * T * P, "delayed_input_stopgrad": T * D},
            readout_per_step={"layernorm": T * D, "proj 64": T * 64, "mlp_in 256": T * 256,
                              "gelu 256": T * 256, "logits": T * 10},
            readout_pooled={"layernorm": T * D, "proj 64": T * 64, "then mean": 64},
            streaming=dict(delayed_input_buffer_per_layer=D, state_per_layer=2 * P,
                           time_indexed=0,
                           note="the streaming engine keeps x_{k-1} (H reals per layer) "
                                "as its only input buffer")))


def section_params():
    x = jnp.zeros((16, 1))
    out, trees = {}, {}
    for c in CONFIGS:
        p = model(*c).init({"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)},
                           x, jnp.ones(16), None)["params"]
        out[key(c)] = sum(int(v.size) for v in jax.tree_util.tree_leaves(p))
        trees[key(c)] = jax.tree_util.tree_structure(p)
    same = len({str(t) for t in trees.values()}) == 1
    return dict(counts=out, identical_trees=same,
                ok=same and len(set(out.values())) == 1 and set(out.values()) == {48906})


def section_gradients(Xtr, Ytr, state_path, B, fd_dirs):
    rec, fails = {}, []
    T = Xtr.shape[1]
    template = model("full", "per_step").init(
        {"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)},
        jnp.zeros((T, 1), jnp.float32), jnp.ones(T), None)["params"]
    names = [n for n, _ in leaves(template)]
    have = state_path and os.path.exists(state_path)
    if have:
        st = onp.load(state_path)
        p32 = jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(template),
                                           [st["p:" + n] for n in names])
        idx, masks = st["idx"], st["masks"]
    else:
        p32 = template
        idx = onp.sort(onp.random.RandomState(0).choice(Xtr.shape[0], B, replace=False))
        masks = onp.asarray(ST.dropout_masks(jax.random.PRNGKey(5), B, 256, 0.1, jnp.float32))
    params = jax.tree_util.tree_map(lambda v: jnp.asarray(v, DT) if jnp.issubdtype(v.dtype, jnp.floating) else v, p32)
    x = jnp.asarray(onp.asarray(Xtr[idx]), DT)
    y = jnp.asarray(onp.asarray(Ytr[idx]))
    mk = jnp.asarray(masks, DT)
    rec["batch"] = dict(B=int(len(idx)), T=int(T), train_indices=[int(i) for i in idx],
                        precision="float64" if X64 else "float32")
    G = {}
    for c in CONFIGS:
        m = model(*c)
        f = jax.jit(lambda p, m=m, o=c[1]: grads(m, p, x, y, mk, o))
        t0 = time.time(); l, g = f(params); jax.block_until_ready(g); t = time.time() - t0
        with sequential():
            fs = jax.jit(lambda p, m=model(*c), o=c[1]: grads(m, p, x, y, mk, o))
            ls, gs = fs(params)
        G[key(c)] = g
        r = rel(g, gs)
        rec[key(c)] = dict(loss=float(l), grad_norm=float(optax.global_norm(g)),
                           parallel_vs_sequential=dict(rel=r, rel_global=rel_global(g, gs),
                                                       loss_rel=abs(float(l - ls)) / abs(float(ls))),
                           seconds=t)
        if not r <= TOL_EQ:
            fails.append(f"{key(c)} parallel vs sequential {r:.2e} > {TOL_EQ}")
    # streaming engine (spatial per_step)
    single = model("spatial", "per_step")
    _, g_stream, _ = jax.jit(lambda p: ST.grad_fn("alpha_p_s5", single)(p, x, y, mk, LS))(params)
    r = rel(g_stream, G["spatial/per_step"])
    rec["spatial/per_step"]["streaming_vs_reverse"] = dict(rel=r, rel_global=rel_global(g_stream, G["spatial/per_step"]))
    if not r <= TOL_EQ:
        fails.append(f"streaming vs reverse {r:.2e} > {TOL_EQ}")
    # genuine truncation: spatial differs from full, under both objectives
    for o in ("per_step", "pooled_features"):
        d = rel_global(G[f"spatial/{o}"], G[f"full/{o}"])
        rec[f"spatial/{o}"]["differs_from_full_rel_global"] = d
        if not d > 1e-3:
            fails.append(f"spatial/{o} equals full ({d:.1e})")
    # finite differences along random directions (full BPTT, float64)
    if X64:
        for c in [cc for cc in CONFIGS if cc[0] == "full"]:
            m = model(*c)
            lf = jax.jit(lambda p, m=m, o=c[1]: grads(m, p, x, y, mk, o)[0])
            out = []
            for k in range(fd_dirs):
                ks = jax.random.split(jax.random.PRNGKey(100 + k), len(names))
                v = jax.tree_util.tree_unflatten(
                    jax.tree_util.tree_structure(params),
                    [jax.random.normal(kk, a.shape, DT) * (jnp.std(a) + 1e-3)
                     for kk, a in zip(ks, jax.tree_util.tree_leaves(params))])
                eps = 1e-6
                lp = lf(jax.tree_util.tree_map(lambda a, b: a + eps * b, params, v))
                lm = lf(jax.tree_util.tree_map(lambda a, b: a - eps * b, params, v))
                fd = float((lp - lm) / (2 * eps))
                an = float(sum(jnp.vdot(a, b) for a, b in zip(jax.tree_util.tree_leaves(G[key(c)]),
                                                              jax.tree_util.tree_leaves(v))))
                out.append(dict(fd=fd, analytic=an, rel=abs(fd - an) / max(abs(an), 1e-30)))
                if not out[-1]["rel"] <= TOL_FD:
                    fails.append(f"{key(c)} finite differences {out[-1]['rel']:.2e} > {TOL_FD}")
            rec[key(c)]["finite_differences"] = out
    # one production-size layer against the sequential reference recurrence
    lay = {}
    xs = jax.random.normal(jax.random.PRNGKey(11), (T, D), DT)
    w = jax.random.normal(jax.random.PRNGKey(12), (T, D), DT) / T
    for mode in ("full", "spatial"):
        ssm = RS.init_substrate_ssm("alpha_p_s5", **RB.ssm_kwargs(D, D), scan_grad_mode=mode)(step_rescale=1.0)
        lp = jax.tree_util.tree_map(lambda v: jnp.asarray(v, DT) if jnp.issubdtype(v.dtype, jnp.floating) else v,
                                    ssm.init(jax.random.PRNGKey(0), xs)["params"])

        def flax_loss(p, ssm=ssm):
            yv = ssm.apply({"params": p}, xs)
            return (yv * w).sum(), yv
        (_, ya), ga = jax.jit(jax.value_and_grad(flax_loss, has_aux=True))(lp)
        (_, yb), gb = jax.jit(jax.value_and_grad(layer_reference, has_aux=True),
                              static_argnums=3)(lp, xs, w, mode == "spatial")
        rf = float(jnp.max(jnp.abs(ya - yb)) / jnp.max(jnp.abs(yb)))
        rg = rel(ga, gb)
        lay[mode] = dict(forward_rel=rf, grad_rel=rg)
        if not (rf <= TOL_EQ and rg <= TOL_EQ):
            fails.append(f"layer {mode} vs reference: forward {rf:.2e}, grads {rg:.2e}")
    rec["layer_vs_reference"] = lay
    # float32 against float64 (same params, data, masks)
    if X64 and have:
        acc = {}
        for c in CONFIGS:
            g32 = jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(params),
                                               [st[f"g:{key(c)}:{n}"] for n in names])
            r = rel(g32, G[key(c)])
            acc[key(c)] = dict(rel=r, rel_global=rel_global(g32, G[key(c)]))
            if not r <= TOL_F32:
                fails.append(f"float32 {key(c)} vs float64 {r:.2e} > {TOL_F32}")
        g32 = jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(params),
                                           [st[f"g:streaming:{n}"] for n in names])
        r = rel(g32, G["spatial/per_step"])
        acc["spatial/per_step streaming"] = dict(rel=r, rel_global=rel_global(g32, G["spatial/per_step"]))
        if not r <= TOL_F32:
            fails.append(f"float32 streaming vs float64 {r:.2e} > {TOL_F32}")
        rec["float32_vs_float64"] = acc
    if not X64 and state_path:
        save = {"idx": idx, "masks": masks}
        save.update({"p:" + n: onp.asarray(v) for n, v in leaves(p32)})
        for c in CONFIGS:
            save.update({f"g:{key(c)}:{n}": onp.asarray(v) for n, v in leaves(G[key(c)])})
        save.update({f"g:streaming:{n}": onp.asarray(v) for n, v in leaves(g_stream)})
        onp.savez(state_path, **save)
        rec["state_saved"] = state_path
    return rec, fails


def _args(rule, obj, impl, T):
    return Namespace(arm="alpha_p_s5", d_model=D, ssm_size=D, n_layers=L, learning=rule,
                     objective=obj, norm="layer", final_norm="layer", grad_impl=impl,
                     seed=0, lr=1e-3, lr_final=1e-6, epochs=300, weight_decay=1e-4,
                     ssm_weight_decay=None, grad_clip=1.0, label_smoothing=LS,
                     exact_groups="none", seq_len=T, n_in=1, batch=32)


def executed_step(rule, obj, impl, T, B=32):
    args = _args(rule, obj, impl, T)
    model_, _, state, _ = RB.init_everything(args, 961)
    step = RB.make_step(args, model_)
    state = RB.canonical_state(state)
    x = jax.random.normal(jax.random.PRNGKey(3), (B, T, 1), jnp.float32)
    y = jnp.arange(B) % 10
    rng = jax.random.PRNGKey(4)
    compiled, info = RB.compile_step(step, state, x, y, rng)
    return compiled, info, (state, x, y, rng)


EXECUTED = [("full", "per_step", "reverse"), ("full", "pooled_features", "reverse"),
            ("spatial", "per_step", "reverse"), ("spatial", "pooled_features", "reverse"),
            ("spatial", "per_step", "streaming")]


def section_memory(Ts):
    out = {}
    for rule, obj, impl in EXECUTED:
        k = f"{rule}/{obj}/{impl}"
        row = {}
        for T in Ts:
            _, info, _ = executed_step(rule, obj, impl, T)
            row[str(T)] = dict(temp_bytes=info.get("temp_bytes"), argument_bytes=info.get("argument_bytes"),
                               compile_s=info["compile_s"])
        t0, t1 = Ts[-2], Ts[-1]
        b0, b1 = row[str(t0)]["temp_bytes"], row[str(t1)]["temp_bytes"]
        if b0 is not None and b1 is not None:
            row["temp_bytes_per_step_per_sequence"] = (b1 - b0) / (t1 - t0) / 32
        out[k] = row
    return out


def section_runtime(T, steps):
    out = {}
    for rule, obj, impl in EXECUTED:
        compiled, info, (state, x, y, rng) = executed_step(rule, obj, impl, T)
        s, loss, _, _ = compiled(state, x, y, rng); loss.block_until_ready()
        t0 = time.time()
        for _ in range(steps):
            s, loss, _, _ = compiled(s, x, y, rng)
        loss.block_until_ready()
        dt = (time.time() - t0) / steps
        out[f"{rule}/{obj}/{impl}"] = dict(
            step_s=dt, temp_bytes=info.get("temp_bytes"), finite=bool(jnp.isfinite(loss)),
            projected_epoch_s=dt * 961, peak_memory_bytes=RB.peak_memory_bytes())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--state", default=None, help="npz shared by the float32 and float64 runs")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--fd_dirs", type=int, default=2)
    ap.add_argument("--memory_T", default="161,1600,16000")
    ap.add_argument("--runtime_steps", type=int, default=3)
    ap.add_argument("--skip", default="", help="comma list of sections to skip")
    ap.add_argument("--require_gpu", action="store_true")
    a = ap.parse_args(argv)
    if a.require_gpu and jax.default_backend() != "gpu":
        raise SystemExit("REFUSING: --require_gpu but backend is " + jax.default_backend())
    jax.config.update("jax_default_matmul_precision", "highest")
    data, manifest = SC.load_splits(a.cache, ("train",))       # training split only
    Xtr, Ytr = data["train"]
    skip = set(filter(None, a.skip.split(",")))
    out = dict(backend=jax.default_backend(), devices=[str(d) for d in jax.devices()],
               precision="float64" if X64 else "float32",
               tolerances=dict(equal=TOL_EQ, finite_differences=TOL_FD, float32_vs_float64=TOL_F32))
    fails = []
    out["data"] = section_data(a.cache, manifest, Xtr)
    if not (out["data"]["ok_shape"] and out["data"]["test_array_absent"]):
        fails.append("data: wrong input shape or a test array present")
    out["params"] = section_params()
    if not out["params"]["ok"]:
        fails.append(f"params: {out['params']['counts']}")
    if "gradients" not in skip:
        out["gradients"], f = section_gradients(Xtr, Ytr, a.state, a.batch, a.fd_dirs)
        fails += f
    if "memory" not in skip and not X64:
        out["memory"] = section_memory([int(t) for t in a.memory_T.split(",")])
    if "runtime" not in skip and not X64:
        out["runtime"] = section_runtime(16000, a.runtime_steps)
    out["failures"] = fails
    out["pass"] = not fails
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    print(json.dumps({k: out[k] for k in ("backend", "precision", "failures", "pass")}, indent=2))
    print("PILOT_CHECK", "PASS" if not fails else "FAIL")
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())

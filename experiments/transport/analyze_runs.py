"""Post-training analysis of completed Speech Commands runs (read-only; trains nothing).

    JAX_PLATFORMS=cpu python -m experiments.transport.analyze_runs \
        --cache <speaker-disjoint MFCC cache> --out analysis.json RUN_DIR [RUN_DIR ...]

RUN_DIR is one arm's run directory (config.json, metrics.jsonl, best/last
checkpoints) or a group directory holding several. Opens the TRAINING and
VALIDATION splits only (`SC.load_splits(..., ("train", "val"))`); the test
split is never opened.

Every arm:
  curves       epochs, best epoch, learning rate at the stop, validation accuracy
               at matched updates (epochs 10/20/30/48/69, best so far), training
               seconds per epoch, compiled step temp bytes, peak device memory
  evaluation   local re-evaluation of the best checkpoint (validation accuracy
               and cross entropy, against the recorded values), eval-mode
               accuracy on 4096 training sequences (under/overfitting)
  per_frame    validation accuracy of every frame's own prediction, of the
               running mean of the logits, final-frame accuracy (retention at
               the end of the utterance) and the peak frame
Transport arms, additionally (actual model equations, s5/transport/line.py):
  steering     beta, initial / best / last angle per line; |d theta| per beta group
  clock        Courant number per line (validation frames, learned angles), the
               advection time 12 / c, impulse-response horizons (energy mean lag,
               90 %, 99 %) with the learned angles
  ablations    validation accuracy with the trained readout when (a) the
               steering angles return to their initial values, (b) the features
               of one beta group are replaced by zeros (mixed arms only)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.gp import rawat_benchmark as RB
from s5.checkpointing import restore_checkpoint
from s5.transport import line as TL
from s5.transport import model as TM

MATCHED_EPOCHS = (10, 20, 30, 48, 69)


def _arm_dirs(paths):
    out = []
    for p in paths:
        p = os.path.expanduser(p)
        if os.path.exists(os.path.join(p, "config.json")):
            out.append(p)
        else:
            out += sorted(os.path.join(p, d) for d in os.listdir(p)
                          if os.path.exists(os.path.join(p, d, "config.json")))
    return out


def _records(d):
    with open(os.path.join(d, "metrics.jsonl")) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def curves(d, args):
    recs = _records(d)
    ep = [r for r in recs if r.get("mode") == "train"]
    starts = [r for r in recs if r.get("mode") == "startup"]
    va = np.array([r["val_accuracy"] for r in ep])
    total = 961 * args.epochs
    lr = lambda s: args.lr_final + 0.5 * (args.lr - args.lr_final) * (1 + np.cos(np.pi * min(s, total) / total))
    b = int(va.argmax())
    return dict(
        epochs=len(ep), best_epoch=int(ep[b]["epoch"]), best_val_accuracy=float(va[b]),
        lr_at_stop_over_peak=float(lr(ep[-1]["updates"]) / args.lr),
        best_val_by_epoch={e: float(va[:e].max()) for e in MATCHED_EPOCHS if e <= len(va)},
        train_s_per_epoch=float(np.median([r["train_s"] for r in ep])),
        train_s_total=float(sum(r["train_s"] for r in ep)),
        compiled_step_temp_bytes=(starts[0].get("compiled_step") or {}).get("temp_bytes") if starts else None,
        peak_memory_bytes=max((r.get("peak_memory_bytes") or 0) for r in ep),
        final_train_loss=float(np.mean([r["train_loss"] for r in ep[-5:]])),
        val_accuracy=va.tolist(), train_loss=[r["train_loss"] for r in ep],
        cum_train_s=np.cumsum([r["train_s"] for r in ep]).tolist())


# -- transport forward with explicit steering, readout and feature masks ----------------

def _transport(args):
    beta = TL.parse_clock_scale(getattr(args, "clock_scale", None), args.lines)
    P = TM.make_projection(args.input_map, args.projection_seed, args.lines, 20, jnp.float32)
    U = args.lines

    def features(theta, x):
        X, Y = TL.project(x, P, args.input_map, args.disc_scale)
        b = None if beta is None else jnp.asarray(beta, x.dtype)
        return TL.run(theta, X, Y, 2, beta=b)[0]                    # (T, U, 24)

    def frame_logits(hp, theta, x, keep):
        R = (features(theta, x) * keep[None, :, None]).reshape(x.shape[0], -1)
        z = jax.vmap(lambda r: TM._head(hp, r))(R)
        return jax.vmap(lambda z_: TM._mlp(hp, z_))(z)               # (T, C)

    def impulse(theta, x, s):
        X, Y = TL.project(x, P, args.input_map, args.disc_scale)
        chi = jnp.arctan2(Y[0], X[0])
        phi = TL.WIND * theta + chi
        ac, as_ = jnp.cos(phi), jnp.sin(phi)
        b = None if beta is None else jnp.asarray(beta, x.dtype)
        T = X.shape[0]
        e = (jnp.arange(T) == s).astype(x.dtype)[:, None] * jnp.ones((1, U), x.dtype)

        def energy(PX, PY):
            def body(carry, inp):
                f, lx, ly = carry
                xx, yy, px, py = inp
                f, R, _ = TL.step(f, TL.clock(theta, xx, yy, beta=b), ac, as_, px, py, lx, ly, 2)
                return (f, px, py), (R ** 2).sum(-1)
            _, E = jax.lax.scan(body, (jnp.zeros((U, 12, 2), x.dtype), PX[0], PY[0]), (X, Y, PX, PY))
            return E
        return energy(e, 0 * e) + energy(0 * e, e)                    # (T, U)
    return beta, P, frame_logits, impulse


def _batched(fn, xs, n=256):
    return np.concatenate([np.asarray(fn(jnp.asarray(np.asarray(xs[i:i + n])))) for i in range(0, len(xs), n)])


def per_frame_stats(lg, y):
    pf = (lg.argmax(-1) == y[:, None]).mean(0)
    run = (np.cumsum(lg, 1).argmax(-1) == y[:, None]).mean(0)
    return dict(per_frame=pf.tolist(), running_mean=run.tolist(), final_frame=float(pf[-1]),
                last20_mean=float(pf[-20:].mean()), peak=float(pf.max()), peak_frame=int(pf.argmax()),
                pooled=float(run[-1]))


def analyse(d, data):
    with open(os.path.join(d, "config.json")) as fh:
        cfg = json.load(fh)
    args = argparse.Namespace(**cfg["config"])
    out = dict(run_dir=d, arm=args.arm, name=os.path.basename(d.rstrip("/")),
               clock_scale=getattr(args, "clock_scale", None), curves=curves(d, args))
    model, em, s0, _ = RB.init_everything(args, 961)
    best, _, mb = restore_checkpoint(d, "best", s0, s0.batch_stats)
    last, _, ml = restore_checkpoint(d, "last", s0, s0.batch_stats)
    (Xtr, Ytr), (Xva, Yva) = data["train"], data["val"]
    r = RB.evaluate_split(best.params, best.batch_stats, em, Xva, Yva, 256, args.objective)
    idx = np.sort(np.random.RandomState(123).choice(Xtr.shape[0], 4096, replace=False))
    rt = RB.evaluate_split(best.params, best.batch_stats, em, np.asarray(Xtr[idx]), Ytr[idx], 256,
                           args.objective)
    out["evaluation"] = dict(best_epoch=mb["epoch"], recorded=mb["loop_state"]["best"],
                             local_val=r, train4096_eval=rt)
    var = {"params": best.params}
    if best.batch_stats:
        var["batch_stats"] = best.batch_stats
    f = jax.jit(lambda x: em.apply(var, x, jnp.ones(x.shape[:2]), None))
    out["per_frame"] = per_frame_stats(_batched(f, Xva), Yva)
    print(out["name"], "val", r["accuracy"], "recorded", mb["loop_state"]["best"]["accuracy"],
          "train4096", rt["accuracy"], "final-frame", out["per_frame"]["final_frame"],
          "peak", out["per_frame"]["peak"], "@", out["per_frame"]["peak_frame"], flush=True)
    if args.arm in RB.TRANSPORT_ARMS:
        out["transport"] = transport_extras(args, s0, best, last, Xva, Yva)
    return out


def transport_extras(args, s0, best, last, Xva, Yva):
    beta, P, frame_logits, impulse = _transport(args)
    U = args.lines
    bvec = np.ones(U) if beta is None else np.asarray(beta)
    th0, thb, thl = (np.asarray(s.params["steering"], np.float64) for s in (s0, best, last))
    hp = {k: v for k, v in best.params.items() if k != "steering"}
    groups = {}
    for b in sorted(set(bvec.tolist()), reverse=True):
        m = bvec == b
        dth = thb[m] - th0[m]
        groups[str(b)] = dict(lines=np.flatnonzero(m).tolist(), mean_abs_dtheta=float(np.abs(dth).mean()),
                              max_abs_dtheta=float(np.abs(dth).max()))
    # Courant numbers with the learned angles on validation frames
    X, Y = jax.vmap(lambda x: TL.project(x, P, args.input_map, args.disc_scale))(jnp.asarray(Xva))
    X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
    ax = np.cos(thb) * X + np.sin(thb) * Y
    c = bvec * (1 + TL.STRENGTH * ax) / TL.WIDTH
    trav = 12 / c.mean(1)
    # impulse-response horizons with the learned angles (512 validation sequences, impulse at frame 40)
    s = 40
    E = 0
    fimp = jax.jit(jax.vmap(lambda x: impulse(jnp.asarray(thb, jnp.float32), x, s)))
    for i in range(0, 512, 128):
        E = E + np.asarray(fimp(jnp.asarray(np.asarray(Xva[i:i + 128])))).sum(0)
    E = E[s:]
    w = E / E.sum(0, keepdims=True)
    cum = np.cumsum(w, 0)
    lag = np.arange(E.shape[0])[:, None]
    ones = jnp.ones(U)

    def acc(theta, keep):
        fl = jax.jit(jax.vmap(lambda x: frame_logits(hp, theta, x, keep).mean(0)))
        lg = _batched(fl, Xva)
        return dict(accuracy=float((lg.argmax(-1) == Yva).mean()),
                    cross_entropy=float(optax.softmax_cross_entropy(lg, jax.nn.one_hot(Yva, 10)).mean()))
    thb_j, th0_j = jnp.asarray(thb, jnp.float32), jnp.asarray(th0, jnp.float32)
    abl = dict(learned=acc(thb_j, ones), steering_at_init=acc(th0_j, ones))
    if len(groups) > 1:
        for b, g in groups.items():
            keep = jnp.asarray(np.where(np.isin(np.arange(U), g["lines"]), 0., 1.), jnp.float32)
            abl[f"zero_beta_{b}"] = acc(thb_j, keep)
    out = dict(beta=bvec.tolist(), theta_init=th0.tolist(), theta_best=thb.tolist(), theta_last=thl.tolist(),
               dtheta=(thb - th0).tolist(), best_to_last_max_abs=float(np.abs(thl - thb).max()),
               groups=groups, courant_mean=c.mean((0, 1)).tolist(), courant_std=c.std((0, 1)).tolist(),
               advection_frames_median=np.median(trav, 0).tolist(),
               impulse_mean_lag=(w * lag).sum(0).tolist(), impulse_lag90=(cum < .9).sum(0).tolist(),
               impulse_lag99=(cum < .99).sum(0).tolist(),
               impulse_truncated=(cum[-1] < .99).tolist(), ablations=abl)
    for b, g in groups.items():
        m = np.asarray(g["lines"])
        g.update(advection_frames=float(np.median(np.asarray(out["advection_frames_median"])[m])),
                 lag90_median=float(np.median(np.asarray(out["impulse_lag90"])[m])),
                 lag99_median=float(np.median(np.asarray(out["impulse_lag99"])[m])))
    print("  groups", json.dumps(groups), flush=True)
    print("  ablations", json.dumps(abl), flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="arm or group run directories")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    jax.config.update("jax_default_matmul_precision", "highest")
    from dataloaders import speech_commands10 as SC
    data, _ = SC.load_splits(os.path.expanduser(a.cache), ("train", "val"))
    rows = [analyse(d, data) for d in _arm_dirs(a.runs)]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(rows, fh, indent=1)
    print(f"{'arm':44s} {'best val':>8s} {'epoch':>5s} {'final-frame':>11s} {'peak frame':>10s} "
          f"{'s/epoch':>7s} {'temp MiB':>8s}")
    for r in rows:
        c, pf = r["curves"], r["per_frame"]
        tb = c["compiled_step_temp_bytes"]
        print(f"{r['name']:44s} {c['best_val_accuracy']:8.4f} {c['best_epoch']:5d} {pf['final_frame']:11.3f} "
              f"{pf['peak']:6.3f}@{pf['peak_frame']:3d} {c['train_s_per_epoch']:7.1f} "
              f"{(tb or 0) / 2**20:8.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

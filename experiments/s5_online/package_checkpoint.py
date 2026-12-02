"""Package one trained S5 checkpoint for transfer or for an on-cluster diagnostic.

    python -m experiments.s5_online.package_checkpoint --run_dir RUN --out PKG \
        [--checkpoint best] [--n_val 128] [--data_root SPEECH_COMMANDS_DIR]

Contents (a few MB for the paper's shapes; nothing from the test split):

  weights.msgpack       params, optimizer state, batch statistics, step, rng (flax msgpack)
  checkpoint_meta.json  epoch, step, selection note, loop state
  run_config.json       the run's full config.json (arguments, arm, data manifest)
  architecture.json     everything needed to rebuild the model with rawat_benchmark.build_model
  preprocessing.json    split scheme and seed, MFCC settings, standardisation, digests
  val_batch.npz         a fixed validation batch: x (standardised MFCC), y, cache indices,
                        and the reference evaluation logits
  reference_grads.msgpack  training-mode gradients on that batch, full BPTT and spatial-only,
                        with a fixed dropout key: a recipient can verify an exact reload
  reference.json        loss/accuracy, per-group gradient norms and spatial-vs-full cosines
  val_files.txt         (with --data_root) the source wav of every packaged example,
                        checked against the cache manifest's split digest
  README.md, SHA256SUMS
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess

import jax
import jax.numpy as jnp
import numpy as onp
from flax import serialization

from dataloaders import speech_commands10 as SC
from experiments.gp import rawat_benchmark as RB
from s5.checkpointing import restore_checkpoint
from s5.rawat_s5 import ARMS


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _group_norms(grads):
    out = {}
    for path, g in jax.tree_util.tree_flatten_with_path(grads)[0]:
        layer, group = RB._group_of(tuple(p.key for p in path))
        key = group if layer is None else f"L{layer}.{group}"
        out[key] = out.get(key, 0.0) + float(jnp.sum(g.astype(jnp.float64) ** 2))
    return {k: v ** 0.5 for k, v in sorted(out.items())}


def _group_cosines(a, b):
    num, na, nb = {}, {}, {}
    for (path, x), (_, y) in zip(jax.tree_util.tree_flatten_with_path(a)[0],
                                 jax.tree_util.tree_flatten_with_path(b)[0]):
        layer, group = RB._group_of(tuple(p.key for p in path))
        k = group if layer is None else f"L{layer}.{group}"
        x, y = x.astype(jnp.float64).ravel(), y.astype(jnp.float64).ravel()
        num[k] = num.get(k, 0.0) + float(x @ y)
        na[k] = na.get(k, 0.0) + float(x @ x)
        nb[k] = nb.get(k, 0.0) + float(y @ y)
    return {k: (num[k] / (na[k] * nb[k]) ** 0.5 if na[k] > 0 and nb[k] > 0 else None)
            for k in sorted(num)}


def package(run_dir, out, checkpoint="best", n_val=128, data_root=None, seed=0):
    if os.path.exists(out):
        raise SystemExit(f"REFUSING to overwrite {out}")
    with open(os.path.join(run_dir, "config.json")) as fh:
        run_cfg = json.load(fh)
    c, extra = run_cfg["config"], run_cfg.get("extra", {})
    args = argparse.Namespace(**c)
    learning = c.get("learning", "full")
    objective = c.get("objective") or RB.PUBLISHED_OBJECTIVE.get(learning, "pooled_features")
    opts = dict(objective=objective, norm=c.get("norm", "batch"),
                final_norm=c.get("final_norm", "default"))
    transport = c["arm"] in RB.TRANSPORT_ARMS
    tss = c["arm"] in RB.TSS_ARMS
    if transport:
        opts.update(lines=c["lines"], projection_seed=c.get("projection_seed", 0),
                    input_map=c.get("input_map", "unit_circle"),
                    disc_scale=c.get("disc_scale"), clock_scale=c.get("clock_scale"))
    if tss:
        opts.update(cells=c["cells"])
    data, manifest = SC.load_splits(c["data_cache"], ("train", "val"))
    steps = data["train"][0].shape[0] // c["batch"]
    args.learning, args.objective = learning, objective
    args.norm, args.final_norm = opts["norm"], opts["final_norm"]
    model, eval_model, state, _ = RB.init_everything(args, steps)
    state, bs, meta = restore_checkpoint(run_dir, checkpoint, state, state.batch_stats)
    state = state.replace(batch_stats=bs)

    Xv, Yv = data["val"]
    idx = onp.arange(min(n_val, Xv.shape[0]))
    x, y = jnp.asarray(onp.asarray(Xv[idx])), jnp.asarray(Yv[idx])
    loss, (logits, _) = RB.loss_and_logits(state.params, bs, eval_model, x, y, None,
                                           False, 0.0, objective)
    rng = jax.random.PRNGKey(seed)
    local = "current" if transport else "spatial"     # the layer-local / truncated rule
    m_full = RB.build_model(c["arm"], c["d_model"], c["ssm_size"], c["n_layers"], True,
                            learning="rtrl" if tss else "full", **opts)
    m_sp = RB.build_model(c["arm"], c["d_model"], c["ssm_size"], c["n_layers"], True,
                          learning=local, **opts)
    grad = lambda m: jax.grad(lambda p: RB.loss_and_logits(
        p, bs, m, x, y, rng, True, c.get("label_smoothing", 0.1), objective)[0])(state.params)
    g_full, g_sp = grad(m_full), grad(m_sp)
    extra_grads = {}
    if transport:
        extra_grads["online"] = grad(RB.build_model(c["arm"], c["d_model"], c["ssm_size"],
                                                    c["n_layers"], True, learning="online",
                                                    **opts))

    os.makedirs(out)
    shutil.copy2(os.path.join(run_dir, f"{checkpoint}.msgpack"), os.path.join(out, "weights.msgpack"))
    meta_src = os.path.join(run_dir, f"{checkpoint}.meta.json")
    if os.path.exists(meta_src):
        shutil.copy2(meta_src, os.path.join(out, "checkpoint_meta.json"))
    else:
        json.dump(meta, open(os.path.join(out, "checkpoint_meta.json"), "w"), indent=2, default=str)
    shutil.copy2(os.path.join(run_dir, "config.json"), os.path.join(out, "run_config.json"))
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = None
    shapes = {jax.tree_util.keystr(k): list(v.shape)
              for k, v in jax.tree_util.tree_flatten_with_path(state.params)[0]}
    arch = dict(builder="experiments.gp.rawat_benchmark.build_model", arm=c["arm"],
                arm_definition=(RB.TRANSPORT_ARMS.get(c["arm"]) or RB.TSS_ARMS.get(c["arm"])
                                or ARMS[c["arm"]]), d_model=c["d_model"], ssm_size=c["ssm_size"],
                n_layers=c["n_layers"], hippo_blocks=RB.HIPPO_BLOCKS, conj_sym=True,
                discretization="zoh", dt_range=[0.001, 0.1], prospective_horizon=5.0,
                activation="half_glu1 (flax tanh-approximate GELU)", prenorm=True,
                readout="norm -> Dense(64) -> [mean over time] -> Dense(256) -> GELU -> "
                        "dropout 0.1 -> Dense(10)",
                learning=learning, exact_groups=c.get("exact_groups", "none"), **opts,
                note=("transport arm: d_model/ssm_size/n_layers/hippo fields are unused; "
                      "the block is `lines` transport lines (s5/transport)") if transport else None,
                n_params=int(sum(v.size for v in jax.tree_util.tree_leaves(state.params))),
                param_shapes=shapes, batch_stats_present=bs is not None,
                optimizer=dict(type="clip_by_global_norm -> adamw", lr=c["lr"],
                               lr_final=c["lr_final"], weight_decay=c["weight_decay"],
                               grad_clip=c["grad_clip"], schedule="per-step cosine",
                               epochs=c["epochs"], steps_per_epoch=steps),
                code_commit_at_packaging=commit,
                code_commit_of_run=run_cfg.get("provenance", {}).get("commit"),
                rebuild="state = rawat_benchmark.init_everything(args, steps)[2]; "
                        "restore with flax.serialization.from_bytes on "
                        "{params, opt_state, step, batch_stats, rng}")
    json.dump(arch, open(os.path.join(out, "architecture.json"), "w"), indent=2)
    pre = {k: manifest.get(k) for k in ("split_scheme", "split_seed", "fractions", "words", "mfcc",
                                        "torchaudio_version", "standardization", "counts",
                                        "speaker_overlap", "file_list_sha256", "feature_sha256")}
    pre["decode"] = "16-bit PCM / 32768, mono, zero-pad or truncate to 16000 samples"
    pre["features"] = "x = (MFCC - mean) / std with training-split statistics; shape (161, 20)"
    json.dump(pre, open(os.path.join(out, "preprocessing.json"), "w"), indent=2)
    onp.savez_compressed(os.path.join(out, "val_batch.npz"), x=onp.asarray(x), y=onp.asarray(y),
                         cache_indices=idx, reference_eval_logits=onp.asarray(logits))
    with open(os.path.join(out, "reference_grads.msgpack"), "wb") as fh:
        fh.write(serialization.to_bytes({"full": g_full, local: g_sp, **extra_grads}))
    pred = onp.asarray(jnp.argmax(logits, -1))
    ref = dict(n=int(idx.size), split="val", eval_loss=float(loss),
               eval_accuracy=float((pred == onp.asarray(y)).mean()),
               dropout_key_seed=seed, training_mode_objective=objective,
               grad_norm_full=_group_norms(g_full), grad_norm_spatial=_group_norms(g_sp),
               cosine_spatial_vs_full=_group_cosines(g_sp, g_full),
               local_rule=local,
               **{f"cosine_{k}_vs_full": _group_cosines(v, g_full)
                  for k, v in extra_grads.items()},
               checkpoint=checkpoint, checkpoint_epoch=meta.get("epoch"))
    json.dump(ref, open(os.path.join(out, "reference.json"), "w"), indent=2)

    if data_root:
        splits = SC.build_splits(data_root, manifest["split_seed"],
                                 scheme=manifest.get("split_scheme", "legacy"))
        digest = hashlib.sha256("\n".join(f"{p}\t{l}" for p, l in splits["val"]).encode()).hexdigest()
        if digest != manifest["file_list_sha256"]["val"]:
            raise SystemExit("REFUSING: rebuilt validation file list does not match the cache")
        with open(os.path.join(out, "val_files.txt"), "w") as fh:
            fh.write("".join(f"{i}\t{splits['val'][i][0]}\t{splits['val'][i][1]}\n" for i in idx))

    with open(os.path.join(out, "README.md"), "w") as fh:
        fh.write(f"""# S5 checkpoint package: {c['arm']}, learning={learning}, objective={objective}

Checkpoint `{checkpoint}` from `{run_dir}` (epoch {meta.get('epoch')}), split
`{pre['split_scheme']}`. Validation accuracy of this packaged batch: {ref['eval_accuracy']:.4f}
on {ref['n']} examples. No test-split data is included.

To restore: check out the code commit in `architecture.json`, build the state with
`rawat_benchmark.init_everything`, then load `weights.msgpack` with
`flax.serialization.from_bytes`. Verify it by reproducing `reference_eval_logits` in
`val_batch.npz`, and the gradients in `reference_grads.msgpack`, using the stated
dropout key and objective.
""")
    sums = {f: _sha(os.path.join(out, f)) for f in sorted(os.listdir(out))}
    with open(os.path.join(out, "SHA256SUMS"), "w") as fh:
        fh.write("".join(f"{v}  {k}\n" for k, v in sums.items()))
    return ref


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", default="best")
    ap.add_argument("--n_val", type=int, default=128)
    ap.add_argument("--data_root", default=None)
    a = ap.parse_args(argv)
    ref = package(a.run_dir, a.out, a.checkpoint, a.n_val, a.data_root)
    print(json.dumps({k: ref[k] for k in ("n", "eval_accuracy", "checkpoint_epoch")}))
    return ref


if __name__ == "__main__":
    main()

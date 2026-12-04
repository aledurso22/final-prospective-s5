"""Speech Commands 10 benchmark runner: five arms, one substrate, GPU only.

Modes
-----
``integration``  one initialization plus two updates, then a throughput and
                 memory measurement. Establishes EXECUTION, not accuracy.
``train``        train with the published recipe; write an atomic best
                 checkpoint (highest validation accuracy) and a resumable last
                 checkpoint every epoch. Never touches the test split.
``evaluate``     load a selected checkpoint and score ONE split. Test scoring
                 is refused unless `--confirm_test` is passed, so a test number
                 cannot be produced as a side effect of a training job.

The published recipe (Rawat et al. Appendix E.4) is implemented as stated:
AdamW, batch 32, learning rate 1e-3 and weight decay 1e-4 on ALL S5 parameters
including Lambda, B_tilde, C_tilde and the log steps, global gradient norm
clipped at 1.0, cross entropy with label smoothing 0.1 on mean-pooled logits,
cosine annealing to 1e-6 over at most 300 epochs, early stopping after 20
epochs without improved validation accuracy, a checkpoint each epoch, and test
accuracy read from the highest-validation-accuracy checkpoint.

NOTE, recorded rather than silently reconciled: applying weight decay to the
SSM parameters differs from the upstream S5 convention, which excludes them.
We follow the PAPER because this is a reproduction. `--ssm_weight_decay` can
restore the upstream convention for a separately labelled run; it is not used
by the predeclared protocol.

The added physical coefficients are NOT parameters here. They live in frozen
configuration (`s5.physical_coefficients`), so no gradient, optimizer slot or
weight-decay term can reach them; `--assert_fixed` verifies this at startup and
aborts rather than warning.
"""

import argparse
import json
import os
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as onp
import optax
from flax.training import train_state
from jax.scipy.linalg import block_diag

from dataloaders import speech_commands10 as SC
from dataloaders import speech_commands_raw as RAW
from s5.checkpointing import (append_metrics, checkpoint_exists, make_run_dir,
                              provenance, restore_checkpoint, save_checkpoint,
                              write_config)
from s5.physical_coefficients import SYMMETRIC_REFERENCE, coefficient_table
from s5.rawat_model import BatchRawatClassifier, parameter_report
from s5.rawat_s5 import (ARMS, RESPONSE_PARAM_NAMES, RHO_ONLY_PARAM_NAME,
                         T_ONLY_PARAM_NAME, init_substrate_ssm)
from s5 import streaming_training as ST
from s5.rawat_model import RawatClassifier
from s5.response_projection import ALL_RESPONSE_LEAF_NAMES
from s5.response_projection import \
    project_response_leaves as shared_project_response_leaves
from s5.ssm_init import make_DPLR_HiPPO
from s5.structured import rtrl as SR
from s5.transport import line as TL
from s5.transport import model as TM
from s5.tss import model as TSSM
from s5 import acoustic_frontend as FE

#: Appendix E.3 defaults for the depth-4 width-32 MFCC row of Table 6
HIPPO_BLOCKS = 8
D_OUTPUT = 10


class TrainState(train_state.TrainState):
    batch_stats: dict = None


def require_gpu(allow_cpu=False):
    """Explicit backend guard. Training on CPU is refused, not warned about."""
    backend = jax.default_backend()
    if backend != "gpu" and not allow_cpu:
        raise SystemExit(
            f"REFUSING TO RUN: backend is {backend!r}, not 'gpu'.\n"
            f"All training and numerical validation for this study belong on "
            f"the cluster GPU. Pass --allow_cpu ONLY for a structural smoke "
            f"test whose output must never be reported as evidence.")
    return backend


def ssm_kwargs(d_model, ssm_size, blocks=HIPPO_BLOCKS, conj_sym=True):
    blk = ssm_size // blocks
    Lam, _, _, V, _ = make_DPLR_HiPPO(blk)
    if conj_sym:
        blk //= 2
        P = ssm_size // 2
    else:
        P = ssm_size
    Lam, V = Lam[:blk], V[:, :blk]
    Vc = V.conj().T
    Lam = (Lam * jnp.ones((blocks, blk))).ravel()
    return dict(H=d_model, P=P, Lambda_re_init=Lam.real,
                Lambda_im_init=Lam.imag, V=block_diag(*([V] * blocks)),
                Vinv=block_diag(*([Vc] * blocks)),
                C_init="trunc_standard_normal", discretization="zoh",
                dt_min=0.001, dt_max=0.1, conj_sym=conj_sym,
                bidirectional=False)


#: Learning rules and objectives (four-arm online-learning study). The
#: defaults reproduce every earlier run of this runner exactly.
LEARNING_RULES = ("full", "spatial", "hybrid", "online", "current", "rtrl", "structured")
#: one recurrent layer of independent prospective transport lines (s5/transport).
#: Its rules: full = BPTT through the two-register program, online = exact
#: historical steering credit (w register), current = the archive's
#: approximate current-write-only control. spatial/hybrid are S5-only.
TRANSPORT_ARMS = {"transport": "U independent 12-cell prospective transport lines "
                               "(transport_full.cpp mode 1), fixed per-line "
                               "projections to the unit circle, trainable steering "
                               "angles, shared S5-study readout"}
TRANSPORT_RULES = ("full", "online", "current")
#: TSS memory layer (Zucchet et al. Eq. 19, archive general-input form), ideal
#: synchronized teaching. rtrl = exact gradient (equal to structured RTRL,
#: s5/structured); spatial = TSS prospective spatial-only learning.
TSS_ARMS = {"tss": "one layer of independent complex leaky cells (TSS Eq. 19, ZOH), "
                   "learned log tau, omega and complex input weights on the MFCC "
                   "frame; shared S5-study readout; ideal synchronized teaching"}
TSS_RULES = ("rtrl", "spatial")
#: native S5, ONE layer, encoder and pre-norm frozen (the fixed input projection):
#: its exact gradient equals structured forward differentiation (s5/structured).
STRUCTURED_ARMS = ("native_s5",)
OBJECTIVES = ("pooled_features", "per_step", "pooled_logits")
#: the published pairing (official prospective-rqf d4bc09a, train.py)
PUBLISHED_OBJECTIVE = {"full": "pooled_features", "spatial": "per_step"}


def build_model(arm, d_model, ssm_size, n_layers, training, learning="full",
                objective="pooled_features", norm="batch", final_norm="default",
                lines=None, projection_seed=0, cells=None, input_map="unit_circle",
                disc_scale=None, batched=True, clock_scale=None, n_in=None, frontend=None,
                representation="polarized", scan_unroll=1, fused_frontend=False,
                tss_time_scale=1.0, formation="steering", formation_alpha=None, seq_len=None):
    """batched=False returns the single-sequence module with the SAME parameter
    tree (the streaming gradients differentiate one sequence at a time).
    frontend: the fixed acoustic front end's constants (s5.acoustic_frontend),
    applied to the raw waveform before the learner (whose n_in is then 20).
    EXECUTION options (same model, parameters and gradients; defaults = the
    original program): scan_unroll unrolls the front-end and transport scans;
    fused_frontend (transport only) runs the front end inside the line scan
    (s5/transport/fused.py) instead of as a separate scan.
    formation (transport): "steering" (original) or "log_clock_gain" with
    formation_alpha the frozen angles (`original_steering`) and seq_len the
    ticks per sequence (sets the stable delta bounds, line.log_gain_bounds)."""
    if formation != "steering" and arm not in TRANSPORT_ARMS:
        raise ValueError("formation is defined for the transport arm only")
    if tss_time_scale != 1.0 and arm not in TSS_ARMS:
        raise ValueError("tss_time_scale is defined for the tss arm only")
    fused = None
    if fused_frontend:
        if arm not in TRANSPORT_ARMS or frontend is None:
            raise ValueError("fused_frontend = the transport arm with the acoustic front end")
        # the same constants, hashable (float32 / float64 values round-trip exactly)
        fused = (tuple(float(v) for v in frontend["mean"]),
                 tuple(float(v) for v in frontend["std"]), str(frontend["mean"].dtype))
    m = _build_model(arm, d_model, ssm_size, n_layers, training, learning, objective, norm,
                     final_norm, lines, projection_seed, cells, input_map, disc_scale,
                     batched, clock_scale, FE.BANDS if frontend is not None else n_in,
                     representation, scan_unroll, fused, tss_time_scale,
                     _formation_fields(formation, formation_alpha, seq_len, lines, clock_scale))
    if frontend is None or fused is not None:
        return m
    return FE.WithFrontend(m, frontend, batched, scan_unroll)


def _formation_fields(formation, alpha, seq_len, lines, clock_scale):
    if formation == "steering":
        if alpha is not None:
            raise ValueError("formation_alpha belongs to formation log_clock_gain")
        return {}
    if formation not in TL.FORMATIONS:
        raise ValueError(f"formation must be one of {TL.FORMATIONS}")
    if alpha is None or not seq_len:
        raise ValueError("log_clock_gain needs formation_alpha and seq_len")
    beta = TL.parse_clock_scale(clock_scale, lines) or (1.0,) * lines
    return dict(formation=formation, formation_alpha=tuple(float(a) for a in alpha),
                formation_bounds=TL.log_gain_bounds(beta, int(seq_len)))


def _build_model(arm, d_model, ssm_size, n_layers, training, learning, objective, norm,
                 final_norm, lines, projection_seed, cells, input_map, disc_scale,
                 batched, clock_scale, n_in, representation="polarized", scan_unroll=1,
                 frontend_stats=None, tss_time_scale=1.0, formation_fields=None):
    if arm in TSS_ARMS:
        if learning not in TSS_RULES:
            raise ValueError(f"tss learning must be one of {TSS_RULES}")
        if norm != "layer" or final_norm != "layer" or not cells:
            raise ValueError("tss uses the LayerNorm readout and needs --cells")
        readout = "pooled_features" if objective == "pooled_features" else "per_step"
        cls = TSSM.BatchTSSClassifier if batched else TSSM.TSSClassifier
        return cls(cells=cells, rule=learning, readout=readout,
                   training=training, d_output=D_OUTPUT, n_in=n_in or SC.N_MFCC,
                   time_scale=float(tss_time_scale))
    if learning == "structured":
        if arm not in STRUCTURED_ARMS or n_layers != 1:
            raise ValueError("structured = native_s5 with n_layers 1 (fixed input projection)")
        learning = "full"         # same exact gradient; the optimizer freezes the input map
    if learning == "rtrl":
        raise ValueError("learning 'rtrl' is defined for the tss arm only")
    if arm in TRANSPORT_ARMS:
        if learning not in TRANSPORT_RULES:
            raise ValueError(f"transport learning must be one of {TRANSPORT_RULES}")
        if objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}")
        if norm != "layer" or final_norm != "layer":
            raise ValueError("transport uses the LayerNorm readout: norm=layer, final_norm=layer")
        if not lines:
            raise ValueError("transport needs --lines")
        readout = "pooled_features" if objective == "pooled_features" else "per_step"
        cls = TM.BatchTransportClassifier if batched else TM.TransportClassifier
        return cls(lines=lines, rule=learning, readout=readout,
                   training=training, d_output=D_OUTPUT, n_in=n_in or SC.N_MFCC,
                   projection_seed=projection_seed,
                   input_map=input_map,
                   disc_scale=None if disc_scale is None
                   else tuple(float(v) for v in disc_scale),
                   clock_scale=TL.parse_clock_scale(clock_scale, lines),
                   representation=representation, scan_unroll=scan_unroll,
                   frontend_stats=frontend_stats, **(formation_fields or {}))
    if learning in ("online", "current"):
        raise ValueError(f"learning {learning!r} is defined for the transport arm only")
    if learning not in LEARNING_RULES:
        raise ValueError(f"learning must be one of {LEARNING_RULES}")
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    if norm not in ("batch", "layer"):
        raise ValueError("norm must be 'batch' or 'layer'")
    if learning == "hybrid":
        raise ValueError("hybrid is two models (full + spatial); use build_model "
                         "with learning='full' and learning='spatial'")
    extra = {} if learning == "full" else {"scan_grad_mode": learning}
    ssm = init_substrate_ssm(arm, physical=SYMMETRIC_REFERENCE,
                             **ssm_kwargs(d_model, ssm_size), **extra)
    readout = "pooled_features" if objective == "pooled_features" else "per_step"
    cls = BatchRawatClassifier if batched else RawatClassifier
    return cls(ssm=ssm, d_model=d_model, n_layers=n_layers,
               d_output=D_OUTPUT, training=training,
               batchnorm=(norm == "batch"), readout=readout,
               final_norm=final_norm)


def objective_loss(logits, y, objective, label_smoothing):
    """Mean training loss and the evaluation logits for one objective.

    pooled_features: logits (B, C) = head(mean_t f_t)        [published full BPTT]
    per_step:        logits (B, L, C); mean_t CE(head(f_t))   [published spatial-only]
    pooled_logits:   logits (B, L, C); CE(mean_t head(f_t))
    Evaluation for the per-step readouts averages logits over time.
    """
    target = optax.smooth_labels(jax.nn.one_hot(y, D_OUTPUT), label_smoothing)
    if objective == "pooled_features":
        return optax.softmax_cross_entropy(logits, target).mean(), logits
    pooled = logits.mean(axis=1)
    if objective == "per_step":
        per = optax.softmax_cross_entropy(
            logits, jnp.broadcast_to(target[:, None, :], logits.shape))
        return per.mean(), pooled
    return optax.softmax_cross_entropy(pooled, target).mean(), pooled


def make_optimizer(args, steps_per_epoch):
    total = max(1, steps_per_epoch * args.epochs)
    sched = optax.cosine_decay_schedule(
        init_value=args.lr, decay_steps=total, alpha=args.lr_final / args.lr)
    if getattr(args, "arm", None) in TSS_ARMS:
        # pole coordinates (log tau, omega) without weight decay, as in the
        # archive's Adam; complex input weights and readout with the protocol's wd
        def label(path, _):
            keys = [q.key for q in path]
            return "pole" if keys[0] == "tss" and keys[1] in ("log_tau", "omega") else "reg"
        tx = optax.chain(
            optax.clip_by_global_norm(args.grad_clip),
            optax.multi_transform(
                {"pole": optax.adamw(sched, weight_decay=0.0),
                 "reg": optax.adamw(sched, weight_decay=args.weight_decay)},
                lambda params: jax.tree_util.tree_map_with_path(label, params)))
        return tx, sched, ("two groups: log_tau/omega wd=0 (clipped log_tau in "
                           "[-2, 6] after each step), W and readout wd=%g"
                           % args.weight_decay)
    if getattr(args, "learning", None) == "structured":
        # the fixed input projection: encoder and the layer's pre-norm never move
        def label(path, _):
            keys = [q.key for q in path]
            frozen = keys[:2] == ["encoder", "encoder"] or keys[:3] == ["encoder", "layers_0", "norm"]
            return "frozen" if frozen else "train"
        tx = optax.chain(
            optax.clip_by_global_norm(args.grad_clip),
            optax.multi_transform(
                {"frozen": optax.set_to_zero(),
                 "train": optax.adamw(sched, weight_decay=args.weight_decay)},
                lambda params: jax.tree_util.tree_map_with_path(label, params)))
        return tx, sched, ("fixed input projection: encoder + layers_0/norm frozen "
                           "(set_to_zero); every other parameter AdamW wd=%g" % args.weight_decay)
    if getattr(args, "arm", None) in TRANSPORT_ARMS:
        # Steering angles are periodic with no natural origin: weight decay
        # would pull every line toward theta = 0. Declared, not hidden.
        def label(path, _):
            return "steering" if path[0].key == "steering" else "reg"
        tx = optax.chain(
            optax.clip_by_global_norm(args.grad_clip),
            optax.multi_transform(
                {"steering": optax.adamw(sched, weight_decay=0.0),
                 "reg": optax.adamw(sched, weight_decay=args.weight_decay)},
                lambda params: jax.tree_util.tree_map_with_path(label, params)))
        return tx, sched, ("two groups: steering angles wd=0, readout wd=%g"
                           % args.weight_decay)
    if args.ssm_weight_decay is None:
        tx = optax.chain(optax.clip_by_global_norm(args.grad_clip),
                         optax.adamw(sched, weight_decay=args.weight_decay))
        groups = "single group: AdamW(wd=%g) on ALL parameters (paper)" \
            % args.weight_decay
    else:
        def label(path, _):
            return "ssm" if any(p.key == "seq" for p in path
                                if hasattr(p, "key")) else "reg"
        tx = optax.chain(
            optax.clip_by_global_norm(args.grad_clip),
            optax.multi_transform(
                {"ssm": optax.adamw(sched, weight_decay=args.ssm_weight_decay),
                 "reg": optax.adamw(sched, weight_decay=args.weight_decay)},
                lambda params: jax.tree_util.tree_map_with_path(label, params)))
        groups = ("two groups: SSM wd=%g, other wd=%g (UPSTREAM convention, "
                  "NOT the paper)" % (args.ssm_weight_decay, args.weight_decay))
    return tx, sched, groups


#: which response leaves each arm is allowed to carry, per layer. Every arm
#: absent from this table keeps the blanket prohibition: the historical
#: fixed-coefficient arms must stay fixed, and the prohibition is NOT relaxed
#: globally just because a newer arm learns a response.
ARM_RESPONSE_LEAVES = {
    "gp_learned_response": RESPONSE_PARAM_NAMES,
    "gp_rho": (RHO_ONLY_PARAM_NAME,),
    "gp_rho_frozen": (RHO_ONLY_PARAM_NAME,),
    "gp_rho_prospin": (RHO_ONLY_PARAM_NAME,),
    # both learned-timescale arms STORE both leaves so their trees are
    # identical; the fixed arm simply never updates eta. Stored is not
    # trainable, and the runner reports the two counts separately.
    "gp_rho_T": (RHO_ONLY_PARAM_NAME, T_ONLY_PARAM_NAME),
    "gp_rho_T_fixed": (RHO_ONLY_PARAM_NAME, T_ONLY_PARAM_NAME),
}


def assert_response_policy(params, arm, n_layers, P):
    """Enforce the coefficient policy EXACTLY, per arm.

    The allowed leaves come from `ARM_RESPONSE_LEAVES`, which is keyed by arm.
    The earlier version hard-coded the two superseded leaf names, so the
    rho-only arms would have tripped the blanket prohibition while a stray
    `log_response_rho_only` on a FIXED arm would have gone unnoticed - it was
    not in the set being searched for. Both directions are now covered.
    """
    from flax.traverse_util import flatten_dict
    flat = {"/".join(k): v for k, v in flatten_dict(params).items()}
    banned = ("gp_response", "response_raw", "mu_ratio", "rho_raw", "horizon",
              "so_")
    allowed = ARM_RESPONSE_LEAVES.get(arm, ())
    found = {n: v for n, v in flat.items()
             if n.rsplit("/", 1)[-1] in ALL_RESPONSE_LEAF_NAMES}
    other = [n for n in flat if any(tok in n.lower() for tok in banned)]
    if other:
        raise SystemExit(
            f"REFUSING TO RUN arm {arm!r}: unexpected response-like "
            f"parameters {other}.")
    stray = sorted(n for n in found if n.rsplit("/", 1)[-1] not in allowed)
    if stray:
        raise SystemExit(
            f"REFUSING TO RUN arm {arm!r}: response leaves {stray} are not "
            f"declared for this arm (allowed: {list(allowed)}). The added "
            f"physical response must stay frozen configuration wherever it is "
            f"not explicitly declared learnable.")
    if allowed:
        want = n_layers * len(allowed)
        if len(found) != want:
            raise SystemExit(
                f"REFUSING: arm {arm!r} must carry exactly {want} response "
                f"leaves ({list(allowed)} per layer), found {sorted(found)}.")
        for n, v in found.items():
            if v.shape != (P,):
                raise SystemExit(
                    f"REFUSING: response leaf {n} has shape {v.shape}, "
                    f"expected {(P,)} (one scalar per STORED complex mode, "
                    f"shared with its conjugate partner).")
        added = sum(int(v.size) for v in found.values())
        print(f"[*] response policy: learned {list(allowed)}, {len(found)} "
              f"leaves, {added} added real parameters")
    return len(flat)


#: Imported, NOT redefined. The local copy here recognized only the two
#: superseded leaf names and would have left `log_response_rho_only` stranded
#: outside its interval with zero task gradient - the exact lockout that
#: reversed the recall study's one positive finding. One whitelist, one module.
project_response_leaves = shared_project_response_leaves


def loss_and_logits(params, batch_stats, model, x, y, rng, training,
                    label_smoothing, objective="pooled_features"):
    variables = {"params": params}
    if batch_stats is not None:
        variables["batch_stats"] = batch_stats
    ts = jnp.ones(x.shape[:2])
    if training:
        logits, updates = model.apply(variables, x, ts, None,
                                      rngs={"dropout": rng},
                                      mutable=["batch_stats"])
        new_bs = updates.get("batch_stats")
    else:
        logits = model.apply(variables, x, ts, None)
        new_bs = None
    loss, logits = objective_loss(logits, y, objective, label_smoothing)
    return loss, (logits, new_bs)


@partial(jax.jit, static_argnums=(4, 6))
def train_step(state, x, y, rng, model, label_smoothing,
               objective="pooled_features"):
    def fn(p):
        return loss_and_logits(p, state.batch_stats, model, x, y, rng, True,
                               label_smoothing, objective)
    (loss, (logits, new_bs)), grads = jax.value_and_grad(fn, has_aux=True)(
        state.params)
    state = state.apply_gradients(grads=grads)
    # declared projection policy; a no-op for every arm without response leaves
    state = state.replace(params=TSSM.clip_log_tau(project_response_leaves(state.params)))
    # the log clock gain's stable bounds; the identity for every other model
    state = state.replace(params=TM.project_formation(state.params, model))
    if new_bs is not None:
        state = state.replace(batch_stats=new_bs)
    acc = jnp.mean(jnp.argmax(logits, -1) == y)
    return state, loss, acc, optax.global_norm(grads)


#: parameter groups for the selective-temporal-credit diagnostic
PARAM_GROUPS = {
    "poles": ("Lambda_re", "Lambda_im", "log_step"),
    "B": ("B",), "C": ("C",), "D": ("D",),
    "glu": ("out2",), "norm": ("norm",),
}
GLOBAL_GROUPS = ("input", "readout", "steering", "memory")


def _group_of(keys):
    """(layer index or None, group name) of a parameter path."""
    if keys[0] == "steering":
        return None, "steering"
    if keys[0] == "tss":
        return None, "memory"
    if keys[0] == "encoder" and keys[1] == "encoder":
        return None, "input"
    if keys[0] != "encoder":
        return None, "readout"
    layer = int(keys[1].split("_")[1])
    for g, names in PARAM_GROUPS.items():
        if any(n in keys[2:] for n in names):
            return layer, g
    raise ValueError(f"unclassified parameter {'/'.join(keys)}")


def exact_group_mask(params, spec):
    """Pytree of bools: True where the EXACT (BPTT) gradient is used.

    spec: "none", "all", or '+'-joined terms ``group`` (every layer) or
    ``L<i>.group`` (one layer), groups in PARAM_GROUPS or GLOBAL_GROUPS.
    """
    terms = [] if spec in ("", "none") else spec.split("+")
    valid = set(PARAM_GROUPS) | set(GLOBAL_GROUPS)
    wanted = []
    for t in terms:
        layer, _, g = t.rpartition(".")
        if g not in valid and t != "all":
            raise ValueError(f"unknown group {t!r}; groups: {sorted(valid)}")
        if layer and not (layer[0] == "L" and layer[1:].isdigit()):
            raise ValueError(f"bad layer qualifier in {t!r}; use L<index>.<group>")
        wanted.append((int(layer[1:]) if layer else None, g))
    used = set()

    def pick(path, _):
        keys = tuple(p.key for p in path)
        layer, g = _group_of(keys)
        for i, (wl, wg) in enumerate(wanted):
            if wg == "all" or (wg == g and (wl is None or wl == layer)):
                used.add(i)
                return True
        return False
    mask = jax.tree_util.tree_map_with_path(pick, params)
    unused = [terms[i] for i in range(len(terms)) if i not in used]
    if unused:
        raise ValueError(f"group terms matched no parameter: {unused}")
    return mask


@partial(jax.jit, static_argnums=(4, 5, 6, 7, 8))
def hybrid_train_step(state, x, y, rng, model_full, model_spatial,
                      label_smoothing, objective, exact_groups):
    """Exact temporal credit for the selected groups, spatial-only elsewhere.

    Both gradients are taken at the same parameters, batch, dropout rng and
    batch statistics, so the forward values are identical; only the backward
    paths differ.
    """
    def fn(model):
        return lambda p: loss_and_logits(p, state.batch_stats, model, x, y, rng,
                                         True, label_smoothing, objective)
    (loss, (logits, new_bs)), g_full = jax.value_and_grad(
        fn(model_full), has_aux=True)(state.params)
    g_sp = jax.grad(lambda p: fn(model_spatial)(p)[0])(state.params)
    mask = exact_group_mask(state.params, exact_groups)
    grads = jax.tree_util.tree_map(lambda m, a, b: a if m else b, mask, g_full, g_sp)
    state = state.apply_gradients(grads=grads)
    state = state.replace(params=TSSM.clip_log_tau(project_response_leaves(state.params)))
    if new_bs is not None:
        state = state.replace(batch_stats=new_bs)
    acc = jnp.mean(jnp.argmax(logits, -1) == y)
    return state, loss, acc, optax.global_norm(grads)


@partial(jax.jit, static_argnums=(3, 4))
def eval_step(params, batch_stats, batch, model, objective="pooled_features"):
    x, y = batch
    loss, (logits, _) = loss_and_logits(params, batch_stats, model, x, y, None,
                                        False, 0.0, objective)
    correct = jnp.sum(jnp.argmax(logits, -1) == y)
    # unsmoothed cross entropy, for the declared selection tie-break
    ce = optax.softmax_cross_entropy(
        logits, jax.nn.one_hot(y, D_OUTPUT)).sum()
    return correct, ce, y.shape[0]


def evaluate_split(params, batch_stats, model, X, Y, batch_size,
                   objective="pooled_features"):
    n = X.shape[0]
    correct = ce = seen = 0
    for i in range(0, n, batch_size):
        xb = jnp.asarray(onp.asarray(X[i:i + batch_size]))
        yb = jnp.asarray(Y[i:i + batch_size])
        c, l, m = eval_step(params, batch_stats, (xb, yb), model, objective)
        correct += int(c); ce += float(l); seen += int(m)
    return dict(accuracy=correct / seen, cross_entropy=ce / seen, n=seen)


def peak_memory_bytes():
    try:
        st = jax.devices()[0].memory_stats()
        return None if st is None else int(st.get("peak_bytes_in_use", 0)) or None
    except Exception:
        return None


def model_options(args):
    learning = "full" if args.learning == "hybrid" else args.learning
    opts = dict(learning=learning, objective=args.objective,
                norm=args.norm, final_norm=args.final_norm)
    if args.arm in TRANSPORT_ARMS:
        opts.update(lines=args.lines, projection_seed=args.projection_seed,
                    input_map=getattr(args, "input_map", "unit_circle"),
                    disc_scale=getattr(args, "disc_scale", None),
                    clock_scale=getattr(args, "clock_scale", None),
                    representation=getattr(args, "representation", "polarized"))
        if getattr(args, "formation", "steering") != "steering":
            opts.update(formation=args.formation, formation_alpha=original_steering(args),
                        seq_len=input_shape(args)[0])
    if args.arm in TSS_ARMS:
        opts.update(cells=args.cells, tss_time_scale=getattr(args, "tss_time_scale", 1.0))
    if args.arm in TSS_ARMS or args.arm in TRANSPORT_ARMS:
        opts.update(n_in=input_shape(args)[1])        # 20 MFCC; 1 raw sample
    fc = frontend_constants(args)
    if fc is not None:
        opts.update(frontend=fc)                      # the learner then sees 20 bands
    opts.update(scan_unroll=getattr(args, "scan_unroll", 1),
                fused_frontend=getattr(args, "fused_frontend", False))
    return opts


def tick_hz(args):
    """Learner ticks per second: 16 kHz on the raw waveform (with or without the
    front end, which emits one frame per sample), 100 Hz on MFCC frames."""
    return 16000.0 if getattr(args, "input_kind", "mfcc") == "raw" else 100.0


def formation_definition(args, params, model):
    return dict(name=args.formation,
                parameter="delta, log clock gain (init 0); trained in the steering group",
                clock="c = beta e^delta (1 + .52 (X cos alpha + Y sin alpha)) / 1.52; "
                      "c' = c'' = c",
                orientation="phi = K (alpha + delta) + chi",
                alpha=list(model.formation_alpha),
                alpha_source="the steering formation's initial theta (same flags and seed)",
                bounds=[list(b) for b in model.formation_bounds],
                bounds_rule="beta e^delta in [12 x 1.52 / T, 1]: c <= 1 on |(X, Y)| <= 1, "
                            "nominal memory <= T; projected after every update",
                tick_hz=tick_hz(args), initial=TM.formation_record(params, model, tick_hz(args)))


def original_steering(args):
    """The ORIGINAL learner's initial steering angles for this run (same flags,
    formation steering, the runner's init key PRNGKey(seed)): the frozen alpha of
    formation log_clock_gain. The steering initialiser draws from its own key,
    independent of the input length, so a 2-tick dummy suffices."""
    import argparse
    a = argparse.Namespace(**dict(vars(args), formation="steering"))
    m = build_model(a.arm, a.d_model, a.ssm_size, a.n_layers, training=True,
                    **model_options(a))
    n_in = input_shape(a)[1]
    p = m.init({"params": jax.random.PRNGKey(a.seed), "dropout": jax.random.PRNGKey(a.seed + 1)},
               jnp.zeros((2, 2, n_in)), jnp.ones((2, 2)), None)["params"]
    return tuple(float(v) for v in onp.asarray(p["steering"]))


def frontend_constants(args):
    """The run's fixed front-end constants, or None (no front end)."""
    if getattr(args, "frontend", "none") in (None, "none"):
        return None
    st = args.frontend_stats
    return FE.constants(st["mean"], st["std"])


def apply_update(state, grads):
    """The optimizer update shared by EVERY gradient implementation: optax chain
    (global-norm clipping, AdamW groups), then the declared projections."""
    state = state.apply_gradients(grads=grads)
    return state.replace(params=TSSM.clip_log_tau(project_response_leaves(state.params)))


def streaming_train_step(state, x, y, rng, grads_of, hidden, rate, label_smoothing):
    """One batch: fixed parameters, per-sequence streaming gradients (no
    time-indexed tape), batch mean, then the shared optimizer update."""
    masks = ST.dropout_masks(rng, x.shape[0], hidden, rate, x.dtype)
    loss, grads, pooled = grads_of(state.params, x, y, masks, label_smoothing)
    state = apply_update(state, grads)
    acc = jnp.mean(jnp.argmax(pooled, -1) == y)
    return state, loss, acc, optax.global_norm(grads)


def streaming_supported(args):
    """None if `--grad_impl streaming` is available for these flags, else why not."""
    if args.objective not in ("per_step", "pooled_features"):
        return "streaming implements the per_step and pooled_features objectives"
    rules = ST.streaming_rules(args.objective)
    family = args.arm if args.arm in rules else None
    if family is None or args.learning not in rules[family]:
        return (f"no streaming implementation for arm {args.arm!r} with rule "
                f"{args.learning!r} and objective {args.objective!r} (available: {rules})")
    if args.norm != "layer" or args.final_norm != "layer":
        return "streaming needs the causal LayerNorm blocks and readout"
    if getattr(args, "frontend", "none") not in (None, "none") and args.objective != "pooled_features":
        return "streaming with the acoustic front end implements the pooled objective"
    return None


def make_step(args, model):
    """The one update used everywhere, as a jitted f(state, x, y, rng):
    reverse mode (full, spatial surrogate, custom VJP), hybrid, or streaming."""
    if getattr(args, "grad_impl", "reverse") == "streaming":
        single = build_model(args.arm, args.d_model, args.ssm_size, args.n_layers,
                             training=True, batched=False, **model_options(args))
        inner, fc = FE.unwrap(single)
        if getattr(inner, "frontend_stats", None) is not None:
            raise ValueError("the streaming engine computes the front end per tick itself; "
                             "--fused_frontend is a reverse-mode execution option")
        grads_of = ST.grad_fn(args.arm, inner, frontend=fc)
        return jax.jit(partial(streaming_train_step, grads_of=grads_of,
                               hidden=single.mlp_hidden, rate=single.mlp_dropout,
                               label_smoothing=args.label_smoothing))
    if args.learning != "hybrid":
        return jax.jit(lambda state, x, y, rng: train_step(
            state, x, y, rng, model, args.label_smoothing, args.objective))
    spatial = build_model(args.arm, args.d_model, args.ssm_size, args.n_layers,
                          training=True, **dict(model_options(args), learning="spatial"))
    return jax.jit(lambda state, x, y, rng: hybrid_train_step(
        state, x, y, rng, model, spatial, args.label_smoothing, args.objective,
        args.exact_groups))


def canonical_state(state):
    """A non-weak int32 step counter, so the ahead-of-time compiled step accepts
    fresh, updated and restored states alike."""
    return state.replace(step=jnp.asarray(int(state.step), jnp.int32))


def compile_step(step, state, x, y, rng):
    """Compile the EXECUTED training step ahead of time and record its XLA
    memory plan; the returned executable is the one training runs."""
    t0 = time.time()
    compiled = step.lower(state, x, y, rng).compile()
    info = dict(compile_s=time.time() - t0)
    try:
        ma = compiled.memory_analysis()
        info.update(temp_bytes=int(ma.temp_size_in_bytes),
                    argument_bytes=int(ma.argument_size_in_bytes),
                    output_bytes=int(ma.output_size_in_bytes),
                    alias_bytes=int(ma.alias_size_in_bytes),
                    generated_code_bytes=int(ma.generated_code_size_in_bytes))
    except Exception as e:                       # backend without the analysis
        info["memory_analysis_error"] = repr(e)
    return compiled, info


def input_shape(args):
    """(T, n_in) of the cache this run reads: set by `main` from the cache
    manifest; configs written before the raw-audio pilot are MFCC (161, 20)."""
    return (getattr(args, "seq_len", None) or SC.N_FRAMES,
            getattr(args, "n_in", None) or SC.N_MFCC)


def init_everything(args, steps_per_epoch):
    model = build_model(args.arm, args.d_model, args.ssm_size, args.n_layers,
                        training=True, **model_options(args))
    # evaluation never differentiates, so its scan mode is irrelevant; it uses
    # the same objective (pooling rule) and normalisation as training
    eval_model = build_model(args.arm, args.d_model, args.ssm_size,
                             args.n_layers, training=False,
                             **dict(model_options(args),
                                    learning="rtrl" if args.arm in TSS_ARMS else "full"))
    T, n_in = input_shape(args)
    dummy = jnp.zeros((2, T, n_in))
    variables = model.init({"params": jax.random.PRNGKey(args.seed),
                            "dropout": jax.random.PRNGKey(args.seed + 1)},
                           dummy, jnp.ones((2, T)), None)
    params = variables["params"]
    if args.arm not in TRANSPORT_ARMS and args.arm not in TSS_ARMS:
        assert_response_policy(params, args.arm, args.n_layers, args.ssm_size // 2)
    tx, sched, groups = make_optimizer(args, steps_per_epoch)
    state = TrainState.create(apply_fn=model.apply, params=params, tx=tx,
                              batch_stats=variables.get("batch_stats"))
    return model, eval_model, state, groups


GRAD_IMPL_NOTE = {
    "streaming": "streaming: one forward sweep per sequence, per-frame loss "
                 "differentiated and accumulated at once; no time-indexed gradient "
                 "or activation tape (s5/streaming_training.py)",
    "reverse": "reverse mode over the whole sequence (BPTT, the spatial "
               "stop-gradient surrogate, or the custom VJP of the rule)",
}


def streaming_buffers(args):
    """Input-side storage per sequence (real scalars), for both implementations.

    input_held: the raw clip (or MFCC frames) the executed step receives as its
      batch argument, T x n_in; an online deployment holding one sample at a
      time would need n_in (input_required_online).
    frontend_state: the front end's filter/envelope state (60), streaming only.
    frontend_output_buffer: the accelerated path computes the front end for the
      whole sequence before the learner, T x 20; the streams compute it per tick (0).
    """
    T, n_in = input_shape(args)
    fe = getattr(args, "frontend", "none") not in (None, "none")
    streaming = getattr(args, "grad_impl", "reverse") == "streaming"
    out = dict(input_held=T * n_in, input_required_online=n_in,
               frontend_state=FE.BANDS * FE.STATE if (fe and streaming) else 0,
               frontend_output_buffer=FE.BANDS * T if (fe and not streaming and not
                                                       getattr(args, "fused_frontend", False))
               else 0)
    if fe:
        out["frontend"] = FE.NAME
    return out


def executed_storage(args):
    """Persistent per-sequence storage of the algorithm the training loop runs
    (real scalars), with the input-side buffers (`streaming_buffers`)."""
    if args.grad_impl == "streaming":
        single = build_model(args.arm, args.d_model, args.ssm_size, args.n_layers,
                             training=True, batched=False, **model_options(args))
        inner, fc = FE.unwrap(single)
        return dict(ST.persistent_scalars(args.arm, inner, FE.BANDS if fc is not None
                                          else input_shape(args)[1]),
                    implementation="streaming", **streaming_buffers(args))
    T = input_shape(args)[0]
    if args.arm in TRANSPORT_ARMS:
        c = TM.storage_scalars(args.lines, args.learning, T, input_shape(args)[1],
                               getattr(args, "representation", "polarized"))
        tape = (c["reverse_tape"] if args.learning == "full"
                else 24 * args.lines * T)       # custom VJP keeps the response of every frame
        return dict(recurrent=c["forward_registers"] + c["payload_and_orientation"],
                    credit=0, time_indexed=tape, implementation="reverse",
                    note="custom VJP / BPTT: a per-frame buffer is kept for the "
                         "backward contraction", **streaming_buffers(args))
    if args.arm in TSS_ARMS:
        return dict(recurrent=2 * args.cells, credit=0, time_indexed=2 * args.cells * T,
                    implementation="reverse",
                    note="reverse mode keeps the state of every frame (lower bound)",
                    **streaming_buffers(args))
    per_layer = (args.ssm_size + (args.d_model if args.arm == "alpha_p_s5" else 0))
    return dict(recurrent=per_layer * args.n_layers, credit=0,
                time_indexed=per_layer * args.n_layers * T, implementation="reverse",
                note="reverse mode keeps at least the state (and delayed input) of "
                     "every frame and layer; the compiled step's temp memory is the "
                     "measured figure", **streaming_buffers(args))


def arm_state_counts(args):
    """Executed carry sizes, read from the bound module, not assumed."""
    if args.arm in TRANSPORT_ARMS:
        T, n_in = input_shape(args)
        return TM.storage_scalars(args.lines, args.learning, T,
                                  FE.BANDS if frontend_constants(args) is not None else n_in,
                                  getattr(args, "representation", "polarized"))
    if args.arm in TSS_ARMS:
        if args.learning == "rtrl":
            return dict(SR.persistent_scalars(args.cells, input_shape(args)[1], 2),
                        note="logical online storage of the exact rule (state, "
                             "input traces, pole traces); training differentiates "
                             "the same forward map in reverse mode")
        return dict(state=2 * args.cells, total=2 * args.cells,
                    note="spatial: no temporal eligibility")
    if args.learning == "structured":
        P = args.ssm_size // 2
        return dict(SR.persistent_scalars(P, args.d_model, 3),
                    note="logical online storage of structured exact forward "
                         "differentiation, one native layer, fixed input map")
    m = build_model(args.arm, args.d_model, args.ssm_size, args.n_layers, True)
    T, n_in = input_shape(args)
    v = m.init({"params": jax.random.PRNGKey(0), "dropout":
                jax.random.PRNGKey(1)},
               jnp.zeros((2, T, n_in)), jnp.ones((2, T)), None)

    def read(mm):
        return mm.encoder.layers[0].seq.state_counts()
    per_layer = m.apply(v, method=read)
    # Only NUMERIC entries scale with depth. A layer's state_counts may also
    # carry descriptive entries - the prospective-recurrence arm reports why it
    # is memoryless - and int()-ing those crashed the preflight on the second
    # arm. Non-numeric entries are passed through unscaled.
    scaled = {}
    for k, x in per_layer.items():
        if isinstance(x, (bool, str)) or x is None:
            scaled[k] = x
        else:
            scaled[k] = int(x) * args.n_layers
    return scaled | {"per_layer": per_layer, "n_layers": args.n_layers}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="train",
                    choices=["integration", "train", "evaluate"])
    ap.add_argument("--arm", default="alpha_p_s5",
                    choices=sorted(ARMS) + sorted(TRANSPORT_ARMS) + sorted(TSS_ARMS))
    ap.add_argument("--lines", type=int, default=None,
                    help="transport only: number of independent transport lines")
    ap.add_argument("--projection_seed", type=int, default=0,
                    help="transport only: seed of the FIXED per-line input projections")
    ap.add_argument("--input_map", default="disc", choices=list(TL.INPUT_MAPS),
                    help="transport only: disc (reaching-study map, fixed training-split "
                         "scale; primary) or unit_circle (reference)")
    ap.add_argument("--clock_scale", default=None,
                    help="transport only: FIXED per-line clock multipliers beta in (0, 1], "
                         "c = beta c_original. One value for every line ('1/4') or a "
                         "comma list cycled over the lines ('1,1/2,1/4,1/8': line u gets "
                         "entry u mod 4). Default: the original clock")
    ap.add_argument("--cells", type=int, default=None,
                    help="tss only: number of complex memory cells")
    ap.add_argument("--data_cache", required=True)
    ap.add_argument("--outdir", default="results/gp/rawat_sc10")
    ap.add_argument("--run_dir", default=None,
                    help="existing run directory to resume or evaluate")
    ap.add_argument("--d_model", type=int, default=32)
    ap.add_argument("--ssm_size", type=int, default=32)
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--max_epochs_this_job", type=int, default=None,
                    help="stop after this many epochs and stay resumable")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr_final", type=float, default=1e-6)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--ssm_weight_decay", type=float, default=None)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--checkpoint", default="best")
    ap.add_argument("--confirm_test", action="store_true",
                    help="required to score the test split; a test number is "
                         "never produced as a side effect")
    ap.add_argument("--matmul_precision", default="highest")
    ap.add_argument("--allow_cpu", action="store_true")
    # four-arm online-learning study; defaults reproduce the earlier runs
    ap.add_argument("--learning", default="full", choices=LEARNING_RULES,
                    help="full = BPTT; spatial = official TBPTT(1) surrogate; "
                         "hybrid = exact gradient for --exact_groups, spatial elsewhere")
    ap.add_argument("--exact_groups", default="none",
                    help="hybrid only: '+'-joined groups (poles,B,C,D,glu,norm,"
                         "input,readout), optionally L<i>.-qualified, or all/none")
    ap.add_argument("--init_from", default=None,
                    help="start from this checkpoint's params, batch stats and "
                         "optimizer state (e.g. continue a spatial-only run "
                         "under a hybrid rule); recorded in the config")
    ap.add_argument("--objective", default=None, choices=OBJECTIVES,
                    help="default: the published pairing for --learning "
                         "(full -> pooled_features, spatial -> per_step)")
    ap.add_argument("--norm", default="batch", choices=["batch", "layer"],
                    help="block normalisation; 'batch' (published) is not "
                         "causal over time, 'layer' is")
    ap.add_argument("--final_norm", default="default", choices=["default", "layer"],
                    help="'layer' = the official code's final LayerNorm")
    ap.add_argument("--grad_impl", default="reverse", choices=["reverse", "streaming"],
                    help="reverse (default; every earlier run): the gradient by reverse "
                         "mode over the sequence. streaming: the validated per-frame "
                         "streaming engine (transport online, tss rtrl, native/alpha-P "
                         "S5 spatial; per_step, LayerNorm)")
    ap.add_argument("--timing_steps", type=int, default=2,
                    help="integration mode: timed steady-state steps")
    ap.add_argument("--smoke_batches", type=int, default=None,
                    help="SMOKE TEST ONLY (not a result): each epoch trains on its first "
                         "N batches and validates on the first N*batch validation "
                         "sequences; the optimizer schedule, model and step are the real ones")
    ap.add_argument("--expect_split_scheme", default=None,
                    choices=list(SC.SPLIT_SCHEMES),
                    help="refuse a cache whose manifest records another split")
    ap.add_argument("--representation", default="polarized", choices=["polarized", "conventional"],
                    help="transport only: polarized (the learner) or the conventional "
                         "two-payload comparator (s5.transport.line.conventional_run; "
                         "--learning full)")
    ap.add_argument("--frontend", default="none", choices=["none", FE.NAME],
                    help="fixed causal acoustic front end on the raw waveform "
                         "(s5/acoustic_frontend.py): 20 log band envelopes per sample")
    ap.add_argument("--tss_time_scale", type=float, default=1.0,
                    help="tss only: ticks per reference (MFCC) frame; the poles keep their "
                         "MFCC-frame meaning in physical time (s5/tss/model.py). 1 = every "
                         "earlier run; raw behind the front end: 100 (16000 / 160)")
    ap.add_argument("--scan_unroll", type=int, default=1,
                    help="EXECUTION option: lax.scan unrolling of the transport and "
                         "front-end scans (same model and gradients; 1 = the original "
                         "program)")
    ap.add_argument("--fused_frontend", action="store_true",
                    help="EXECUTION option, transport with --frontend, reverse mode: run "
                         "the front end inside the line scan (s5/transport/fused.py), one "
                         "scan instead of two (same model and gradients)")
    ap.add_argument("--formation", default="steering", choices=list(TL.FORMATIONS),
                    help="transport only: the per-line trainable parameter. steering = "
                         "the original angle; log_clock_gain = a log clock gain delta "
                         "(init 0) on the frozen initial angle, phi = K (alpha + delta) + "
                         "chi (s5/transport/line.py). A new initial representation: "
                         "never resumed from a steering checkpoint")
    ap.add_argument("--expect_input", default=None, choices=["mfcc", "raw"],
                    help="refuse a cache whose manifest records another input "
                         "(mfcc: 161 x 20 MFCC frames; raw: 16000 x 1 waveform samples)")
    args = ap.parse_args(argv)
    if args.clock_scale is not None and args.arm not in TRANSPORT_ARMS:
        ap.error("--clock_scale is defined for the transport arm only")
    if args.arm in TRANSPORT_ARMS:
        if args.learning not in TRANSPORT_RULES:
            ap.error(f"transport learning must be one of {TRANSPORT_RULES}")
        if args.objective is None or not args.lines:
            ap.error("transport needs explicit --objective and --lines")
        if args.norm != "layer" or args.final_norm != "layer":
            ap.error("transport uses the LayerNorm readout: --norm layer --final_norm layer")
        try:
            TL.parse_clock_scale(args.clock_scale, args.lines)
        except ValueError as e:
            ap.error(str(e))
    elif args.arm in TSS_ARMS:
        if args.learning not in TSS_RULES:
            ap.error(f"tss learning must be one of {TSS_RULES}")
        if args.objective is None or not args.cells:
            ap.error("tss needs explicit --objective and --cells")
        if args.norm != "layer" or args.final_norm != "layer":
            ap.error("tss uses the LayerNorm readout: --norm layer --final_norm layer")
    elif args.learning in ("online", "current", "rtrl"):
        ap.error(f"--learning {args.learning} is defined for the transport/tss arms only")
    elif args.learning == "structured":
        if args.arm not in STRUCTURED_ARMS or args.n_layers != 1 or args.objective != "per_step":
            ap.error("structured = native_s5, --n_layers 1, --objective per_step")
        if args.norm != "layer":
            ap.error("structured needs the causal LayerNorm (--norm layer)")
    if args.objective is None:
        if args.learning == "hybrid":
            ap.error("--learning hybrid needs an explicit --objective")
        args.objective = PUBLISHED_OBJECTIVE[args.learning]
    if args.learning != "hybrid" and args.exact_groups != "none":
        ap.error("--exact_groups is only meaningful with --learning hybrid")
    if args.smoke_batches is not None and (args.smoke_batches < 1 or args.mode != "train"):
        ap.error("--smoke_batches needs a positive N and --mode train")
    if args.grad_impl == "streaming" and streaming_supported(args):
        ap.error(streaming_supported(args))
    if args.tss_time_scale != 1.0 and args.arm not in TSS_ARMS:
        ap.error("--tss_time_scale is defined for the tss arm only")
    if not args.tss_time_scale > 0:
        ap.error("--tss_time_scale must be positive")
    if args.scan_unroll < 1:
        ap.error("--scan_unroll must be >= 1")
    if args.fused_frontend and (args.arm not in TRANSPORT_ARMS or args.frontend == "none"
                                or args.grad_impl != "reverse"):
        ap.error("--fused_frontend = transport arm, --frontend, --grad_impl reverse")
    if args.formation != "steering":
        if args.arm not in TRANSPORT_ARMS or args.representation != "polarized":
            ap.error("--formation log_clock_gain = the polarized transport arm")
        if args.grad_impl != "reverse" or args.fused_frontend or args.learning == "hybrid":
            ap.error("--formation log_clock_gain: --grad_impl reverse, unfused, no hybrid")
        if args.init_from:
            ap.error("--formation log_clock_gain changes the initial representation: "
                     "no --init_from")
    process_start = time.time()

    backend = require_gpu(args.allow_cpu)
    jax.config.update("jax_default_matmul_precision", args.matmul_precision)

    if args.mode == "evaluate" and args.split == "test":
        data, manifest = SC.load(args.data_cache)
    else:
        # training, integration and validation never open the test arrays
        data, manifest = SC.load_splits(args.data_cache, ("train", "val"))
    scheme = manifest.get("split_scheme", "legacy")
    if args.expect_split_scheme and scheme != args.expect_split_scheme:
        raise SystemExit(f"REFUSING: cache split scheme is {scheme!r}, "
                         f"expected {args.expect_split_scheme!r}")
    Xtr, Ytr = data["train"]
    args.seq_len, args.n_in, args.input_kind = RAW.input_spec(manifest)
    if tuple(Xtr.shape[1:]) != (args.seq_len, args.n_in):
        raise SystemExit(f"REFUSING: cache arrays {Xtr.shape[1:]} disagree with the "
                         f"manifest input ({args.seq_len}, {args.n_in})")
    if args.expect_input and args.input_kind != args.expect_input:
        raise SystemExit(f"REFUSING: cache input is {args.input_kind!r}, "
                         f"expected {args.expect_input!r}")
    fe_on = args.frontend != "none"
    if fe_on and (args.input_kind != "raw" or args.n_in != 1):
        raise SystemExit("REFUSING: the acoustic front end takes the raw waveform (16000 x 1)")
    if args.input_kind != "mfcc" and args.arm in TRANSPORT_ARMS and not fe_on:
        # the transport line on raw samples: 1 ms horizon, inert steering
        # (docs/RAW_AUDIO_CAMPAIGN.md section 3); its adaptation is the front end
        raise SystemExit(f"REFUSING: arm {args.arm!r} is not enabled for "
                         f"{args.input_kind!r} input without --frontend")
    if fe_on:
        # fixed constants from the TRAINING split only (every sample; no labels)
        mu, sd = FE.fit_stats(Xtr)
        args.frontend_stats = dict(mean=[float(v) for v in mu], std=[float(v) for v in sd])
    steps_per_epoch = Xtr.shape[0] // args.batch
    disc_info = None
    if args.arm in TRANSPORT_ARMS and args.input_map == "disc":
        # fixed per-line scale from the TRAINING split only (no labels): every
        # training frame lies in the unit disc; recorded with the run
        fc = frontend_constants(args)
        Pd = onp.asarray(TM.make_projection("disc", args.projection_seed, args.lines,
                                            FE.BANDS if fc is not None else args.n_in,
                                            jnp.float32))
        if fc is None:
            args.disc_scale = [float(v) for v in TL.disc_scale(Xtr, Pd)]
            sat = (TL.saturation_fraction(data["val"][0], Pd, args.disc_scale)
                   if "val" in data else None)
        else:          # the projection reads the front-end output: its training max
            args.disc_scale = [float(v) for v in onp.max(
                FE.map_batches(fc, Xtr, lambda V: TL.disc_scale(V, Pd)), axis=0)]
            sat = None
            if "val" in data:
                Xv = data["val"][0]
                fr = FE.map_batches(fc, Xv, lambda V: (TL.saturation_fraction(
                    V, Pd, args.disc_scale), V.shape[0]))
                sat = sum(f * n for f, n in fr) / max(sum(n for _, n in fr), 1)
        disc_info = dict(scale=args.disc_scale, source="max projected radius over "
                         "the training split" + (" (front-end output)" if fc is not None else ""),
                         val_saturation_fraction=sat)
    model, eval_model, state, groups = init_everything(args, steps_per_epoch)
    if args.learning == "hybrid":
        exact_group_mask(state.params, args.exact_groups)     # validate the spec now
    step = make_step(args, model)
    if args.init_from and not checkpoint_exists(args.run_dir or "", "last"):
        src_dir, _, name = args.init_from.rpartition(":")
        state, bs, src_meta = restore_checkpoint(src_dir, name or "best", state,
                                                 state.batch_stats)
        state = state.replace(batch_stats=bs)
        print(f"[*] initialised from {args.init_from} (epoch {src_meta.get('epoch')})")
    if args.arm in TRANSPORT_ARMS:
        n_params = TM.count_params(state.params)
    else:
        n_params = dict(total=sum(int(v.size) for v in jax.tree_util.tree_leaves(state.params)))
        if args.arm not in TSS_ARMS:
            n_params = parameter_report(state.params)
        if args.learning == "structured":
            fixed = (sum(int(v.size) for v in jax.tree_util.tree_leaves(state.params["encoder"]["encoder"]))
                     + sum(int(v.size) for v in jax.tree_util.tree_leaves(
                         state.params["encoder"]["layers_0"]["norm"])))
            n_params = dict(n_params, fixed_input_projection=fixed,
                            trainable=n_params["total"] - fixed)
    counts = arm_state_counts(args)
    storage = executed_storage(args)

    run_dir = args.run_dir or make_run_dir(args.outdir, tag=args.arm)
    os.makedirs(run_dir, exist_ok=True)
    arm_definition = (TRANSPORT_ARMS.get(args.arm) or TSS_ARMS.get(args.arm)
                      or ARMS[args.arm])
    if args.arm in TSS_ARMS:
        arm_definition = dict(definition=arm_definition, cells=args.cells,
                              init="log tau ~ U(0, log 100) frames; rate ~ U(-.8, .8) "
                                   "rad/frame; W ~ N(0, tau/n_in)",
                              teaching="ideal synchronized (instantaneous readout cotangent)",
                              reference="consolidate/tss/deferred.cpp (general input)")
    if args.arm in TRANSPORT_ARMS:
        arm_definition = dict(definition=arm_definition, lines=args.lines,
                              projection_seed=args.projection_seed,
                              cells=TL.NC, wind=TL.WIND,
                              strength=TL.STRENGTH, width=TL.WIDTH,
                              input_map=args.input_map, disc=disc_info,
                              clock_scale=dict(
                                  spec=args.clock_scale,
                                  beta=TL.parse_clock_scale(args.clock_scale, args.lines),
                                  definition="fixed per-line multiplier of the writing "
                                             "clock, c = beta c_original (None = 1)"),
                              reference="transport_tss_cpu/transport_step.hpp; "
                                        "transport_full.cpp sha256 e376a932")
        if args.formation != "steering":
            arm_definition["formation"] = formation_definition(args, state.params, model)
    frontend_info = (FE.describe(args.frontend_stats["mean"], args.frontend_stats["std"])
                     if args.frontend != "none" else None)
    meta_extra = dict(arm=args.arm, arm_definition=arm_definition, frontend=frontend_info,
                      backend=backend, params=n_params, state_counts=counts,
                      grad_impl=args.grad_impl,
                      gradient_implementation=GRAD_IMPL_NOTE[args.grad_impl],
                      executed_storage=storage,
                      optimizer_groups=groups,
                      steps_per_epoch=steps_per_epoch,
                      learning=args.learning, objective=args.objective,
                      exact_groups=args.exact_groups, init_from=args.init_from,
                      norm=args.norm, final_norm=args.final_norm,
                      split_scheme=scheme,
                      physical_coefficients=coefficient_table(),
                      data_manifest=dict(
                          counts=manifest["counts"],
                          file_list_sha256=manifest["file_list_sha256"],
                          feature_sha256=manifest["feature_sha256"],
                          mfcc=manifest.get("mfcc"), input=manifest.get("input"),
                          standardization=manifest.get("standardization"),
                          split_seed=manifest["split_seed"]))
    write_config(run_dir, args, extra=meta_extra)
    print(f"[*] arm={args.arm} backend={backend} run_dir={run_dir}")
    print(f"[*] params={n_params} state={counts}")

    if args.mode == "evaluate":
        if args.split == "test" and not args.confirm_test:
            raise SystemExit(
                "REFUSING: scoring the test split requires --confirm_test, and "
                "may be done ONCE after every training and configuration "
                "choice is fixed.")
        state, bs, meta = restore_checkpoint(run_dir, args.checkpoint, state,
                                             state.batch_stats)
        X, Y = data[args.split]
        res = evaluate_split(state.params, bs, eval_model, X, Y, args.batch,
                             args.objective)
        rec = dict(mode="evaluate", split=args.split,
                   checkpoint=args.checkpoint, arm=args.arm,
                   checkpoint_epoch=meta.get("epoch"), **res)
        append_metrics(run_dir, rec)
        print(f"[RESULT] {json.dumps(rec)}")
        return rec

    rng = jax.random.PRNGKey(args.seed + 2)
    start_epoch, best = 0, dict(accuracy=-1.0, cross_entropy=float("inf"),
                                epoch=-1)
    since_improved = 0
    if checkpoint_exists(run_dir, "last"):
        state, bs, meta = restore_checkpoint(run_dir, "last", state,
                                             state.batch_stats, rng)
        state = state.replace(batch_stats=bs)
        ls = meta.get("loop_state") or {}
        start_epoch = int(ls.get("next_epoch", 0))
        best = ls.get("best", best)
        since_improved = int(ls.get("since_improved", 0))
        if "rng" in meta:
            rng = meta["rng"]
        print(f"[*] resumed from epoch {start_epoch} (best acc "
              f"{best['accuracy']:.4f} at epoch {best['epoch']})")

    # the executed step, compiled ahead of time on the real batch shape; its XLA
    # memory plan is recorded and the SAME executable is what trains
    state = canonical_state(state)
    idx0 = onp.sort(next(iter(SC.epoch_batches(Xtr.shape[0], args.batch, args.seed, 0))))
    xb0 = jnp.asarray(onp.asarray(Xtr[idx0]))
    yb0 = jnp.asarray(Ytr[idx0])
    step, compiled_info = compile_step(step, state, xb0, yb0, rng)
    print(f"[*] grad_impl={args.grad_impl} compiled step: {compiled_info}")
    if args.mode == "train":
        append_metrics(run_dir, dict(mode="startup", arm=args.arm, grad_impl=args.grad_impl,
                                     compiled_step=compiled_info,
                                     executed_storage=storage,
                                     setup_s=time.time() - process_start,
                                     process_start_unix=process_start,
                                     start_epoch=start_epoch))

    if args.mode == "integration":
        t0 = time.time()
        state, loss, acc, gn = step(state, xb0, yb0, rng)
        loss.block_until_ready()
        first_s = time.time() - t0
        t1 = time.time()
        n_timed = max(1, args.timing_steps)
        for _ in range(n_timed):
            state, loss, acc, gn = step(state, xb0, yb0, rng)
        loss.block_until_ready()
        steady = (time.time() - t1) / n_timed
        rec = dict(mode="integration", arm=args.arm, loss=float(loss),
                   acc=float(acc), grad_norm=float(gn),
                   grad_impl=args.grad_impl, compiled_step=compiled_info,
                   compile_s=compiled_info["compile_s"], first_step_s=first_s,
                   compile_plus_first_step_s=compiled_info["compile_s"] + first_s,
                   steady_state_step_s=steady, timed_steps=n_timed,
                   throughput_seq_per_s=args.batch / steady,
                   peak_memory_bytes=peak_memory_bytes(),
                   params=n_params, state_counts=counts,
                   executed_storage=storage, backend=backend)
        fr = TM.formation_record(state.params, model, tick_hz(args))
        if fr is not None:
            rec["formation"] = fr
        append_metrics(run_dir, rec)
        print(f"[RESULT] {json.dumps(rec)}")
        return rec

    Xva, Yva = data["val"]
    if args.smoke_batches:
        Xva, Yva = Xva[:args.smoke_batches * args.batch], Yva[:args.smoke_batches * args.batch]
    stop_after = (args.epochs if args.max_epochs_this_job is None
                  else min(args.epochs, start_epoch + args.max_epochs_this_job))
    for epoch in range(start_epoch, stop_after):
        t0 = time.time()
        tot_loss = tot_acc = nb = 0.0
        for b, idx in enumerate(SC.epoch_batches(Xtr.shape[0], args.batch, args.seed, epoch)):
            if args.smoke_batches and b >= args.smoke_batches:
                break
            sel = onp.sort(idx)
            xb = jnp.asarray(onp.asarray(Xtr[sel]))
            yb = jnp.asarray(Ytr[sel])
            rng, sub = jax.random.split(rng)
            state, loss, acc, gn = step(state, xb, yb, sub)
            tot_loss += float(loss); tot_acc += float(acc); nb += 1
        train_s = time.time() - t0          # synchronised by float(loss) above
        peak_train = peak_memory_bytes()    # process peak before this validation
        val = evaluate_split(state.params, state.batch_stats, eval_model,
                             Xva, Yva, args.batch, args.objective)
        improved = val["accuracy"] > best["accuracy"]
        if improved:
            best = dict(accuracy=val["accuracy"],
                        cross_entropy=val["cross_entropy"], epoch=epoch)
            fr = TM.formation_record(state.params, model, tick_hz(args))
            if fr is not None:          # the learned memory durations of the best epoch
                best["memory_ms"] = fr["memory_ms"]
                best["memory_ms_median"] = fr["memory_ms_median"]
            since_improved = 0
        else:
            since_improved += 1
        rec = dict(mode="train", arm=args.arm, epoch=epoch,
                   train_loss=tot_loss / nb, train_acc=tot_acc / nb,
                   val_accuracy=val["accuracy"],
                   val_cross_entropy=val["cross_entropy"],
                   grad_norm=float(gn), param_norm=float(optax.global_norm(state.params)),
                   epoch_s=time.time() - t0, train_s=train_s,
                   updates=int(state.step),
                   peak_memory_before_val_bytes=peak_train,
                   peak_memory_bytes=peak_memory_bytes(),
                   grad_impl=args.grad_impl,
                   process_start_unix=process_start,
                   wall_since_start_s=time.time() - process_start,
                   best_val_accuracy=best["accuracy"],
                   since_improved=since_improved)
        fr = TM.formation_record(state.params, model, tick_hz(args))
        if fr is not None:              # learned memory durations alongside accuracy
            rec["formation"] = fr
        append_metrics(run_dir, rec)
        print(f"  epoch {epoch:>3}  train {rec['train_loss']:.4f}/"
              f"{rec['train_acc']:.4f}  val {val['accuracy']:.4f}  "
              f"best {best['accuracy']:.4f}  {rec['epoch_s']:.1f}s")

        loop = dict(next_epoch=epoch + 1, best=best,
                    since_improved=since_improved, data_seed=args.seed,
                    rng=rng,
                    note="a resumed epoch restarts at its first batch")
        save_checkpoint(run_dir, "last", state, epoch, int(state.step),
                        config=args, batch_stats=state.batch_stats,
                        data_seed=args.seed, loop_state=loop)
        if improved:
            save_checkpoint(run_dir, "best", state, epoch, int(state.step),
                            config=args, batch_stats=state.batch_stats,
                            data_seed=args.seed, loop_state=loop,
                            notes=f"highest validation accuracy "
                                  f"{best['accuracy']:.6f} at epoch {epoch}")
        if since_improved >= args.patience:
            print(f"[*] early stop: {args.patience} epochs without improvement")
            break

    summary = dict(arm=args.arm, best=best, params=n_params,
                   state_counts=counts, epochs_run=stop_after - start_epoch,
                   completed=(since_improved >= args.patience
                              or stop_after >= args.epochs),
                   backend=backend, provenance=provenance())
    with open(os.path.join(run_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    print(f"[RESULT] {json.dumps({k: v for k, v in summary.items() if k != 'provenance'})}")
    return summary


if __name__ == "__main__":
    main()

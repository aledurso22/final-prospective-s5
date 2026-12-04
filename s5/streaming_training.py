"""Streaming gradients EXECUTED by the training loop (`--grad_impl streaming`).

One forward sweep over the frames of each sequence; at every frame the
instantaneous per-frame loss is differentiated and accumulated. Nothing indexed
by time is kept: the carry is the recurrent state, the rule's credit registers
and fixed-size gradient accumulators. Parameters are fixed for the whole batch;
the runner applies the SAME optimizer update (clipping, AdamW groups,
projections) as for the reverse-mode implementations.

    transport (rule online)  exact historical steering credit through the w
                             register, contracted with the readout cotangent at
                             every frame (s5.transport.model.streaming_grad)
    tss (rule rtrl)          forward RTRL with per-cell structured sensitivities
                             (s5.structured.rtrl.stream), ideal synchronized
                             teaching
    native_s5 / alpha_p_s5   the official TBPTT(1) spatial-only rule: each frame's
      (rule spatial)         loss is differentiated through that frame's
                             computation only (all layers, the current input
                             taps and the coefficients), with the previous state
                             and the delayed input tap as constants.

Dropout. The readout's dropout (flax Dropout, broadcast_dims=[0]) draws ONE
mask per sequence, shared by every frame; `dropout_masks` draws it explicitly
(scaled by 1/keep), so the stream needs no time-indexed randomness. The masks
are a different random stream from flax's internal one; the distribution is
identical (Bernoulli(keep) per hidden unit and sequence).

`reference_grads` differentiates the EXISTING single-sequence modules in
reverse mode with the same masks (flax method interception of the readout
Dropout), which is what the equivalence tests and the gate compare against.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import optax
from flax import linen as nn

from s5 import pooled_online as PO
from s5.structured import rtrl as SR
from s5.transport import model as TM

#: (arm family, rule) pairs with a streaming training implementation, per objective
STREAMING_RULES = {"transport": ("online",), "tss": ("rtrl",),
                   "native_s5": ("spatial",), "alpha_p_s5": ("spatial",)}
#: pooled_features objective (s5.pooled_online): the exact rules and the
#: truncated controls of the online families
STREAMING_RULES_POOLED = {"transport": ("online", "current"), "tss": ("rtrl", "spatial")}


def streaming_rules(objective):
    return STREAMING_RULES_POOLED if objective == "pooled_features" else STREAMING_RULES
S5_RESPONSES = {"native_s5": "one_tap", "alpha_p_s5": "alpha_p_two_tap"}


def _mean(t):
    return jax.tree_util.tree_map(lambda v: v.mean(0), t)


def dropout_masks(rng, batch, width, rate, dtype=jnp.float32):
    """(batch, width) per-sequence multipliers: 1/keep with prob. keep, else 0."""
    if rate == 0.0:
        return jnp.ones((batch, width), dtype)
    keep = 1.0 - rate
    keys = jax.random.split(rng, batch)
    m = jax.vmap(lambda k: jax.random.bernoulli(k, keep, (width,)))(keys)
    return jnp.where(m, jnp.asarray(1.0 / keep, dtype), jnp.zeros((), dtype))


# -- transport, exact online rule ------------------------------------------------

def transport_grads(model, params, x, y, masks, label_smoothing, frontend=None):
    """model: the single-sequence TransportClassifier. Returns
    (mean loss, mean grads, (B, C) frame-averaged logits)."""
    P = TM.make_projection(model.input_map, model.projection_seed, model.lines,
                           model.n_in, x.dtype)
    if frontend is not None and model.readout != "pooled_features":
        raise ValueError("the streaming front end is implemented for the pooled objective")
    if getattr(model, "formation", "steering") != "steering":
        raise ValueError("the transport streams implement the steering formation only")
    cfg = dict(input_map=model.input_map, disc_scale=model.disc_scale,
               clock_scale=model.clock_scale, representation=model.representation)
    if model.representation == "conventional" and (model.readout != "pooled_features"
                                                   or model.rule != "online"):
        raise ValueError("the conventional comparator streams its exact tangent "
                         "(rule online) under the pooled objective only")
    if model.readout == "pooled_features":
        if model.rule not in STREAMING_RULES_POOLED["transport"]:
            raise ValueError("pooled streaming transport = rule online or current")
        one = lambda xs, ys, m: PO.transport_pooled_grad(params, xs, ys, cfg, P, model.rule,
                                                         label_smoothing, m, frontend)
        l, g, lg = jax.vmap(one)(x, y, masks)
        return l.mean(), _mean(g), lg
    if model.rule != "online" or model.readout != "per_step":
        raise ValueError("streaming transport = rule online, per_step readout")
    one = lambda xs, ys, m: TM.streaming_grad(params, xs, ys, cfg, P, "per_step",
                                              label_smoothing, m, return_logits=True)
    l, g, lg = jax.vmap(one)(x, y, masks)
    return l.mean(), _mean(g), lg / x.shape[1]


# -- TSS, forward RTRL -----------------------------------------------------------

def tss_grads(model, params, x, y, masks, label_smoothing, frontend=None):
    rec, post = SR.tss_split(params)
    rec = {k: v.astype(x.dtype) for k, v in rec.items()}
    if model.readout == "pooled_features":
        if model.rule not in STREAMING_RULES_POOLED["tss"]:
            raise ValueError("pooled streaming TSS = rule rtrl or spatial")
        one = lambda xs, ys, m: PO.tss_pooled_grad(rec, post, xs, ys, model.rule,
                                                   label_smoothing, m, frontend,
                                                   model.time_scale)
        l, gr, gp, lg = jax.vmap(one)(x, y, masks)
        return l.mean(), SR.tss_join(_mean(gr), _mean(gp)), lg
    if model.rule != "rtrl" or model.readout != "per_step" or frontend is not None:
        raise ValueError("streaming TSS = rule rtrl, per_step readout (no front end)")

    def one(xs, ys, m):
        prob = SR.tss_problem(mask=m, smoothing=label_smoothing, with_logits=True,
                              n_classes=model.d_output, time_scale=model.time_scale)
        return SR.stream(prob, post, rec, xs, ys)
    l, gr, gp, lg = jax.vmap(one)(x, y, masks)
    return l.mean(), SR.tss_join(_mean(gr), _mean(gp)), lg / x.shape[1]


# -- S5 / alpha-P S5, spatial-only (official TBPTT(1)) ---------------------------

def _layer_coefficients(module):
    """Per layer: the EXECUTED discrete coefficients, read from the model's own
    SSM modules (clipping, alpha input gain and two-tap law included)."""
    out = []
    for layer in module.encoder.layers:
        s = layer.seq
        c = s.coefficients()
        d = dict(D=s.D, C=s.C_tilde, A=c["A_bar"])
        if s.response == "alpha_p_two_tap":
            d.update(B=c["B_plus"], Bm=c["B_minus"])
        elif s.response == "one_tap":
            d.update(B=c["B_bar"])
        else:
            raise ValueError(f"no streaming spatial rule for response {s.response!r}")
        out.append(d)
    return out


def _check_s5(model):
    s = model.ssm.keywords             # the SSM is a configured partial
    problems = []
    if model.readout != "per_step":
        problems.append("per_step readout")
    if model.batchnorm or model.final_norm != "layer":
        problems.append("LayerNorm blocks and final LayerNorm (BatchNorm is not causal)")
    if model.block_dropout != 0.0 or not model.prenorm or model.activation != "half_glu1":
        problems.append("prenorm half_glu1 blocks without block dropout")
    if s.get("scan_grad_mode", "full") != "spatial":
        problems.append("scan_grad_mode spatial")
    if not s.get("conj_sym") or s.get("bidirectional"):
        problems.append("conjugate-symmetric unidirectional SSM")
    if problems:
        raise ValueError("streaming spatial S5 requires: " + "; ".join(problems))


def s5_spatial_grads(model, params, x, y, masks, label_smoothing):
    """model: the single-sequence RawatClassifier with scan_grad_mode='spatial'."""
    _check_s5(model)
    n_layers = model.n_layers
    coef_fn = lambda p: model.apply({"params": p}, method=_layer_coefficients)
    coefs, coef_vjp = jax.vjp(coef_fn, params)
    T = x.shape[1]
    C = model.d_output

    def frame(p, cf, carry, xt, m, yv):
        hs, vs = carry                       # constants: no gradient into the past
        u = SR._dense(xt, p["encoder"]["encoder"])
        new_h, new_v = [], []
        for i in range(n_layers):
            lp, c = p["encoder"][f"layers_{i}"], cf[i]
            v = SR._ln(u, lp["norm"])
            h = c["A"] * hs[i] + c["B"] @ v.astype(c["B"].dtype)
            if "Bm" in c:
                h = h + c["Bm"] @ vs[i].astype(c["Bm"].dtype)
            yo = 2 * jnp.real(c["C"] @ h) + c["D"] * v
            g = jax.nn.gelu(yo, approximate=True)
            g = g * jax.nn.sigmoid(SR._dense(g, lp["out2"]))
            u = u + g
            new_h.append(h)
            new_v.append(v)
        logits = SR.readout_logits(p, u, m)
        loss = SR._ce(logits, yv, label_smoothing) / T
        return loss, (logits, new_h, new_v)

    grad_frame = jax.value_and_grad(frame, argnums=(0, 1), has_aux=True)
    zeros = lambda t: jax.tree_util.tree_map(jnp.zeros_like, t)

    def one(xs, ys, m):
        def tick(carry, xt):
            state, acc = carry
            (l, (lg, hs, vs)), (gp, gc) = grad_frame(params, coefs, state, xt, m, ys)
            acc = dict(loss=acc["loss"] + l, logits=acc["logits"] + lg,
                       p=jax.tree_util.tree_map(jnp.add, acc["p"], gp),
                       c=jax.tree_util.tree_map(jnp.add, acc["c"], gc))
            return ((hs, vs), acc), None
        h0 = [jnp.zeros_like(c["A"]) for c in coefs]
        v0 = [jnp.zeros((model.d_model,), xs.dtype) for _ in coefs]
        # carry dtypes = what one frame produces (float32 params can meet float64
        # HiPPO initial values under x64); the zero prehistory is the convention
        (l_s, (lg_s, h_s, v_s)), _ = jax.eval_shape(grad_frame, params, coefs,
                                                     (h0, v0), xs[0], m, ys)
        h0 = [jnp.zeros(a.shape, a.dtype) for a in h_s]
        v0 = [jnp.zeros(a.shape, a.dtype) for a in v_s]
        acc0 = dict(loss=jnp.zeros((), l_s.dtype), logits=jnp.zeros((C,), lg_s.dtype),
                    p=zeros(params), c=zeros(coefs))
        (_, acc), _ = jax.lax.scan(tick, ((h0, v0), acc0), xs)
        return acc["loss"], acc["p"], acc["c"], acc["logits"]

    l, gp, gc, lg = jax.vmap(one)(x, y, masks)
    g_coef, = coef_vjp(_mean(gc))
    grads = jax.tree_util.tree_map(jnp.add, _mean(gp), g_coef)
    return l.mean(), grads, lg / T


def grad_fn(arm, model, frontend=None):
    """The streaming per-batch gradient of an arm: f(params, x, y, masks, ls).
    frontend: the fixed acoustic front end's constants, run per tick inside the
    stream (x is then the raw waveform)."""
    if arm == "transport":
        return lambda p, x, y, m, ls: transport_grads(model, p, x, y, m, ls, frontend)
    if arm == "tss":
        return lambda p, x, y, m, ls: tss_grads(model, p, x, y, m, ls, frontend)
    if frontend is not None:
        raise ValueError(f"no streaming front-end implementation for arm {arm!r}")
    if arm in S5_RESPONSES:
        _check_s5(model)
        return lambda p, x, y, m, ls: s5_spatial_grads(model, p, x, y, m, ls)
    raise ValueError(f"no streaming implementation for arm {arm!r}")


def persistent_scalars(arm, model, n_in=20):
    """Logical real scalars carried per sequence by the EXECUTED stream (beyond
    the parameter-sized gradient accumulators that every implementation has)."""
    pooled = getattr(model, "readout", None) == "pooled_features"
    if arm == "transport":
        c = TM.storage_scalars(model.lines, model.rule if pooled else "online",
                               representation=getattr(model, "representation", "polarized"))
        out = dict(recurrent=c["forward_registers"] + c["payload_and_orientation"],
                   credit=c["credit_registers"], total=c["persistent"], time_indexed=0)
        if pooled:
            e = PO.pooled_extra_scalars(model.lines, model.lines * TM.TL.FEATURES,
                                        model.readout_width)
            out.update(pooled_objective=e, total=out["total"] + e["total"])
        return out
    if arm == "tss":
        c = SR.persistent_scalars(model.cells, n_in, 2)
        out = dict(recurrent=c["state"], credit=c["input_traces"] + c["pole_traces"],
                   total=c["total"], time_indexed=0)
        if pooled:
            e = PO.pooled_extra_scalars(model.cells * (2 + 2 * n_in), 2 * model.cells,
                                        model.readout_width)
            out.update(pooled_objective=e, total=out["total"] + e["total"])
            if model.rule == "spatial":
                out.update(note="spatial: the traces hold one-frame sensitivities only")
        return out
    P = model.ssm.keywords["P"]
    per_layer = 2 * P + (model.d_model if arm == "alpha_p_s5" else 0)
    return dict(recurrent=per_layer * model.n_layers, credit=0,
                total=per_layer * model.n_layers, time_indexed=0,
                note="spatial-only: state (and alpha-P delayed input) per layer; "
                     "no eligibility, no tape")


# -- the reference: existing modules, reverse mode, the same masks --------------

def _mask_interceptor(mask):
    def intercept(next_fun, args, kwargs, context):
        if (isinstance(context.module, nn.Dropout) and context.method_name == "__call__"
                and context.module.rate > 0.0):
            return args[0] * mask
        return next_fun(*args, **kwargs)
    return intercept


def reference_grads(model, params, x, y, masks, label_smoothing):
    """Reverse-mode gradient of the existing single-sequence module (its own
    rule: custom VJP for transport online/current, autodiff through the scan
    for TSS, the spatial surrogates), the model's objective (per-step, or
    pooled_features when model.readout says so), the given masks."""
    def one(xs, ys, m):
        def loss(p):
            with nn.intercept_methods(_mask_interceptor(m)):
                logits = model.apply({"params": p}, xs, jnp.ones(xs.shape[:1]), None,
                                     rngs={"dropout": jax.random.PRNGKey(0)})
            target = optax.smooth_labels(jax.nn.one_hot(ys, logits.shape[-1]),
                                         label_smoothing)
            per = optax.softmax_cross_entropy(logits, jnp.broadcast_to(target, logits.shape))
            if logits.ndim == 1:                  # pooled_features: one (C,) prediction
                return per, logits
            return per.mean(), logits.mean(0)
        (l, pooled), g = jax.value_and_grad(loss, has_aux=True)(params)
        return l, g, pooled
    l, g, pooled = jax.vmap(one)(x, y, masks)
    return l.mean(), _mean(g), pooled

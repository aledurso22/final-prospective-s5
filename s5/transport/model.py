"""One recurrent layer of independent transport lines + the S5 study's readout.

    x (T, 20 MFCC) --fixed P_u, unit circle--> (X_u, Y_u) (T, U)
      --U independent 12-cell transport lines, steering theta_u (trainable)-->
    R (T, 24 U) --LayerNorm -> Dense(64) -> Dense(256) -> GELU -> dropout -> Dense(10)

The readout is the SAME module stack, with the same parameter names, as
`s5.rawat_model.RawatClassifier` with final_norm="layer", so the head, the
objective and the evaluation are shared with the controlled S5 arms and only
the recurrent block differs. Nothing upstream of the lines is trainable: the
projection P is a constant generated from `projection_seed` and recorded with
every run. The exact online identity covers theta only because the inputs to
the lines carry no parameters.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import linen as nn

from s5.norm import layer_norm

from s5.transport import line as TL


class TransportClassifier(nn.Module):
    lines: int
    n_in: int = 20
    d_output: int = 10
    readout_width: int = 64
    mlp_hidden: int = 256
    mlp_dropout: float = 0.1
    training: bool = True
    rule: str = "online"               #: full | online | current
    readout: str = "per_step"          #: per_step | pooled_features
    projection_seed: int = 0
    input_map: str = "unit_circle"
    #: disc map only: the fixed per-line training-split scale (tuple of U floats)
    disc_scale: tuple = None
    #: optional FIXED per-line clock multipliers beta_u in (0, 1] (tuple of U
    #: floats): c = beta c_original. Not a parameter; None = the original clock.
    clock_scale: tuple = None
    #: "polarized" (the learner) or "conventional" (the two-payload comparator,
    #: s5.transport.line.conventional_run; rules full and online)
    representation: str = "polarized"
    #: EXECUTION options (the model, its parameters and its gradients are the
    #: same; see s5/transport/fused.py). scan_unroll: lax.scan unrolling of the
    #: line scan (and the fused front end). frontend_stats: None, or the fixed
    #: front end's constants ((mean...), (std...), dtype name): the input x is
    #: then the RAW waveform (T, 1) and the front end runs inside the line scan
    #: (one scan instead of acoustic_frontend.WithFrontend + the line scan).
    scan_unroll: int = 1
    frontend_stats: tuple = None
    #: FORMATION of the 1-per-line trainable parameter (s5/transport/line.py):
    #: "steering" (the original angle theta) or "log_clock_gain" (delta, init 0;
    #: the clock reads along the frozen angle `formation_alpha`, a tuple of U
    #: floats = the original learner's initial theta; delta is kept inside
    #: `formation_bounds`, U (lo, hi) pairs, by `project_formation`)
    formation: str = "steering"
    formation_alpha: tuple = None
    formation_bounds: tuple = None

    def setup(self):
        if self.rule not in TL.RULES:
            raise ValueError(f"rule must be one of {TL.RULES}")
        if self.readout not in ("per_step", "pooled_features"):
            raise ValueError(f"unknown readout {self.readout!r}")
        if self.representation not in ("polarized", "conventional"):
            raise ValueError(f"unknown representation {self.representation!r}")
        if self.representation == "conventional" and self.rule not in TL.CONVENTIONAL_RULES:
            raise ValueError("the conventional comparator has rules full (BPTT) and "
                             "online (its exact forward tangent)")
        if self.clock_scale is not None and len(self.clock_scale) != self.lines:
            raise ValueError("clock_scale needs one beta per line")
        if self.formation not in TL.FORMATIONS:
            raise ValueError(f"formation must be one of {TL.FORMATIONS}")
        if self.formation == "log_clock_gain":
            if self.representation != "polarized" or self.frontend_stats is not None:
                raise ValueError("log_clock_gain: polarized lines, unfused front end")
            if (self.formation_alpha is None or len(self.formation_alpha) != self.lines
                    or self.formation_bounds is None
                    or len(self.formation_bounds) != self.lines):
                raise ValueError("log_clock_gain needs formation_alpha and formation_bounds "
                                 "(one per line)")
            # the same parameter name, shape and optimizer group: delta, initialised 0
            self.steering = self.param("steering", lambda k, s: jnp.zeros(s), (self.lines,))
        else:
            if self.formation_alpha is not None or self.formation_bounds is not None:
                raise ValueError("formation_alpha / formation_bounds: log_clock_gain only")
            self.steering = self.param(
                "steering", lambda k, s: TL.init_theta(k, s[0]), (self.lines,))
        self.readout_norm = layer_norm()
        self.readout_proj = nn.Dense(self.readout_width)
        self.mlp_in = nn.Dense(self.mlp_hidden)
        self.mlp_out = nn.Dense(self.d_output)
        self.drop = nn.Dropout(self.mlp_dropout, broadcast_dims=[0],
                               deterministic=not self.training)

    def projection(self, dtype):
        return make_projection(self.input_map, self.projection_seed, self.lines,
                               self.n_in, dtype)

    def encode(self, x):
        if self.frontend_stats is not None:
            return self.encode_fused(x)
        X, Y = TL.project(x, self.projection(x.dtype), self.input_map, self.disc_scale)
        theta = self.steering.astype(x.dtype)
        beta = None if self.clock_scale is None else jnp.asarray(self.clock_scale, x.dtype)
        if self.representation == "conventional":
            feat = TL.conventional_bank(theta, X, Y, self.rule, beta,
                                        self.scan_unroll)            # (T, U, 24)
        elif self.formation == "log_clock_gain":
            feat = TL.bank(theta, X, Y, rule=self.rule, beta=beta, unroll=self.scan_unroll,
                           alpha=jnp.asarray(self.formation_alpha, x.dtype))
        else:
            feat = TL.bank(theta, X, Y, rule=self.rule, beta=beta,
                           unroll=self.scan_unroll)                  # (T, U, 24)
        return feat.reshape(x.shape[0], self.lines * TL.FEATURES)

    def encode_fused(self, x):
        """encode(front_end(x)) with the front end inside the line scan; x is the
        raw waveform (T, 1). The front-end constants are those WithFrontend
        would hold (acoustic_frontend.constants of the same statistics and dtype)."""
        from s5 import acoustic_frontend as FE
        from s5.transport import fused as TF
        mean, std, fe_dtype = self.frontend_stats
        aux = dict(P=self.projection(x.dtype), fe=FE.constants(mean, std, jnp.dtype(fe_dtype)),
                   scale=None if self.disc_scale is None
                   else jnp.asarray(self.disc_scale, x.dtype),
                   beta=None if self.clock_scale is None
                   else jnp.asarray(self.clock_scale, x.dtype))
        theta = self.steering.astype(x.dtype)
        feat = TF.bank(theta, x, aux, self.input_map, self.rule, self.representation,
                       self.scan_unroll)                             # (T, U, 24)
        return feat.reshape(x.shape[0], self.lines * TL.FEATURES)

    def __call__(self, x, integration_timesteps=None, lengths=None):
        if lengths is not None:
            raise ValueError("variable lengths are not used by this study")
        z = self.readout_proj(self.readout_norm(self.encode(x)))      # (T, 64)
        if self.readout == "per_step":
            return self.mlp_out(self.drop(nn.gelu(self.mlp_in(z))))   # (T, C)
        z = jnp.mean(z, axis=0)
        return self.mlp_out(self.drop(nn.gelu(self.mlp_in(z))))       # (C,)


def project_formation(params, model):
    """Post-update projection of the log clock gain onto its stable bounds
    (TSS's log-tau clip analogue). The identity, returning `params` itself, for
    every other model (steering formation, TSS, S5)."""
    bounds = getattr(model, "formation_bounds", None)
    if bounds is None:
        return params
    lo, hi = (jnp.asarray([b[i] for b in bounds], params["steering"].dtype) for i in (0, 1))
    return {**params, "steering": jnp.clip(params["steering"], lo, hi)}


def formation_record(params, model, tick_hz):
    """Learned per-line formation, for the epoch record: delta, the gain beta e^delta
    and the memory duration (nominal NC / c at X = Y = 0, and its range over the
    disc), in ms at `tick_hz` ticks per second. None for the steering formation."""
    if getattr(model, "formation", "steering") != "log_clock_gain":
        return None
    import numpy as onp
    delta = onp.asarray(params["steering"], onp.float64)
    beta = model.clock_scale
    beta = onp.ones_like(delta) if beta is None else onp.asarray(beta, onp.float64)
    nominal, short, long_ = (onp.asarray(v) * 1e3 / tick_hz
                             for v in TL.memory_ticks(delta, beta))
    lo, hi = (onp.asarray([b[i] for b in model.formation_bounds]) for i in (0, 1))
    return dict(delta=delta.tolist(), gain=(beta * onp.exp(delta)).tolist(),
                memory_ms=nominal.tolist(), memory_ms_range=[short.tolist(), long_.tolist()],
                memory_ms_median=float(onp.median(nominal)),
                memory_ms_min=float(nominal.min()), memory_ms_max=float(nominal.max()),
                at_lower_bound=int((delta <= lo).sum()), at_upper_bound=int((delta >= hi).sum()))


def make_projection(input_map, seed, lines, n_in, dtype=jnp.float32):
    if input_map == "disc":
        return TL.init_projection_disc(seed, lines, n_in, dtype)
    return TL.init_projection(jax.random.PRNGKey(seed), lines, n_in, dtype)


BatchTransportClassifier = nn.vmap(
    TransportClassifier,
    in_axes=(0, 0, 0), out_axes=0,
    variable_axes={"params": None, "dropout": None},
    split_rngs={"params": False, "dropout": True}, axis_name="batch")


def count_params(params):
    leaves = jax.tree_util.tree_leaves(params)
    steering = int(params["steering"].size)
    return dict(total=sum(int(v.size) for v in leaves), steering=steering,
                readout=sum(int(v.size) for v in leaves) - steering)


def storage_scalars(lines, rule, T=161, n_in=20, representation="polarized"):
    """Per-sequence recurrent storage of the transport block, in scalars.

    Logical accounting of the implementation in `line.py` / `streaming_grad`:
    two forward registers h, l (24 per line), the historical register w
    (12 per line, exact rule only), the previous projected payload (2 per line,
    each line has its own projection) and the cached orientation cos/sin
    (2 per line). Full BPTT keeps the forward registers of every tick for the
    reverse pass; the online rules keep none. The fixed projection (2 n_in
    per line) is a constant shared by all sequences.

    representation "conventional" (the two-payload comparator): two transported
    payload fields (24 per line), the exact steering tangent of both (24 per
    line, rule online only), the previous payload (2 per line); no orientation.
    """
    forward = 24 * lines
    if representation == "conventional":
        credit = 24 * lines if rule == "online" else 0
        other = 2 * lines
    else:
        credit = 12 * lines if rule == "online" else 0
        other = 4 * lines
    tape = 24 * lines * (T + 1) if rule == "full" else 0
    return dict(forward_registers=forward, credit_registers=credit,
                payload_and_orientation=other, persistent=forward + credit + other,
                reverse_tape=tape, fixed_projection=2 * n_in * lines)


# -- a streaming implementation of the exact online rule --------------------------

def _head(hp, r, mask=None):
    """The readout of one time step, written out (flax defaults: LN eps 1e-6,
    tanh-approximate GELU). Matches TransportClassifier's head exactly."""
    mu = r.mean(-1, keepdims=True)
    var = ((r - mu) ** 2).mean(-1, keepdims=True)
    z = (r - mu) / jnp.sqrt(var + 1e-6) * hp["readout_norm"]["scale"] + hp["readout_norm"]["bias"]
    z = z @ hp["readout_proj"]["kernel"] + hp["readout_proj"]["bias"]
    return z


def _mlp(hp, z, mask=None):
    a = jax.nn.gelu(z @ hp["mlp_in"]["kernel"] + hp["mlp_in"]["bias"], approximate=True)
    if mask is not None:
        a = a * mask
    return a @ hp["mlp_out"]["kernel"] + hp["mlp_out"]["bias"]


def streaming_grad(params, x, y, cfg, P, objective="per_step", label_smoothing=0.1,
                   dropout_mask=None, return_logits=False):
    """Loss and exact gradient of ONE sequence in a single forward sweep.

    Nothing indexed by time is stored: the carry is the line state (h, l, w,
    previous payload) plus running gradient accumulators. The head's
    vector-Jacobian product is taken at every tick and contracted with b w at
    once. per_step objective only: under pooled_features the readout pools
    proj(LayerNorm(R_t)), whose cotangent is known only at the end, so an
    exact stream would need a (64 x U) accumulator; that objective uses the
    (equally exact) custom-VJP rule instead.
    Returns (loss, grads) with the parameter tree of TransportClassifier, plus
    the per-sequence SUM of the frame logits (a (C,) accumulator) when
    return_logits. dropout_mask: the per-sequence multiplier (mlp_hidden,),
    already scaled by 1/keep (flax Dropout, broadcast over frames).
    """
    if objective != "per_step":
        raise NotImplementedError("streaming_grad implements the per_step objective")
    theta = params["steering"].astype(x.dtype)
    hp = {k: v for k, v in params.items() if k != "steering"}
    X, Y = TL.project(x, P.astype(x.dtype), cfg.get("input_map", "unit_circle"),
                      cfg.get("disc_scale"))
    T, U = X.shape
    C = hp["mlp_out"]["bias"].shape[0]
    target = ((1 - label_smoothing) * jax.nn.one_hot(y, C, dtype=x.dtype)
              + label_smoothing / C).astype(x.dtype)
    chi = jnp.arctan2(Y[0], X[0])
    phi = TL.WIND * theta + chi
    ac, as_ = jnp.cos(phi), jnp.sin(phi)
    PX, PY = TL.payload(X), TL.payload(Y)
    zeros_hp = jax.tree_util.tree_map(jnp.zeros_like, hp)
    beta = cfg.get("clock_scale")
    beta = None if beta is None else jnp.asarray(beta, x.dtype)

    def tick(carry, inp):
        field, lx, ly, acc = carry
        xx, yy, px, py = inp
        field, f, r = TL.step(field, TL.clock(theta, xx, yy, beta=beta), ac, as_, px, py, lx, ly, 3)
        R, Rw = f.reshape(-1), r.reshape(U, TL.FEATURES)

        def loss_t(hp_, R_):
            logits = _mlp(hp_, _head(hp_, R_), dropout_mask)
            return -jnp.sum(target * jax.nn.log_softmax(logits)) / T, logits
        (l, logits), (ghp, gR) = jax.value_and_grad(loss_t, argnums=(0, 1),
                                                    has_aux=True)(hp, R)
        gth = jnp.einsum("uj,uj->u", gR.reshape(U, TL.FEATURES), Rw)
        acc = dict(loss=acc["loss"] + l, hp=jax.tree_util.tree_map(jnp.add, acc["hp"], ghp),
                   theta=acc["theta"] + gth, logits=acc["logits"] + logits)
        return (field, px, py, acc), None

    acc0 = dict(loss=jnp.zeros((), x.dtype), hp=zeros_hp, theta=jnp.zeros_like(theta),
                logits=jnp.zeros((C,), x.dtype))
    field0 = jnp.zeros((U, TL.NC, 3), x.dtype)
    (_, _, _, acc), _ = jax.lax.scan(tick, (field0, PX[0], PY[0], acc0), (X, Y, PX, PY))
    grads = dict(acc["hp"], steering=acc["theta"])
    if return_logits:
        return acc["loss"], grads, acc["logits"]
    return acc["loss"], grads

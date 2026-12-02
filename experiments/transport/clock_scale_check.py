"""Pre-training validation of the fixed transport clock multipliers beta (c = beta c_original).

Trains nothing; reads the TRAINING split (disc scale) and VALIDATION split only.

    JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python -m experiments.transport.clock_scale_check \
        --cache <speaker-disjoint MFCC cache> --out clock_x64.json
    (and JAX_ENABLE_X64=0 for the float32 rows)

Sections, per beta in {1, 1/2, 1/4, 1/8} (beta = 1 is the completed control):

stability    the homogeneous 12-cell, three-register line map at a FROZEN clock,
             over the whole reachable input disc (|(X, Y)| <= 1, 9 x 9 grid of
             (ax, bx)): spectral radius, and max_k<=161 ||M^k||_2 of the h block
             (the transported payload; growth would be instability) and of the
             full map (l, w are driven by h; their growth is polynomial at most).
transfer     the line as a linear filter of the payload at the frozen mean clock
             (ax = bx = 0): DC gain of every cell (1 = no attenuation of slow
             input), group delay of every cell at DC against the advection
             delay, impulse centroid and width (numerical dispersion), and the
             amplitude response at modulation frequencies 1, 4, 8, 16 Hz
             (frame rate 160 Hz) at cells 0 and 11.
boundary     outflow: energy left in cells 0..10 after the impulse has passed
             cell 11 (reflection from the zero-gradient outflow boundary);
             inflow/start-up: frames until cell k first holds 1 % of the
             steady-state response to a step switched on at frame 0.
real         on validation sequences, with the initial steering angles and the
             actual input-dependent clock: impulse-response horizons (energy
             mean lag, 90 %, 99 %), the fraction of a frame-0 impulse still in
             the field at the final frame, feature RMS per cell (input vs
             downstream contributions), and the float32 forward error against
             float64 (when run in float64).
gradients    production size (U = 20, real batch B = 8, T = 161): exact online
             (custom VJP, w register) and the streaming implementation against
             BPTT through the two-register program, at this precision.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

from experiments.gp import rawat_benchmark as RB
from s5 import streaming_training as ST
from s5.transport import line as TL
from s5.transport import model as TM

X64 = jax.config.read("jax_enable_x64")
DT = jnp.float64 if X64 else jnp.float32
TOL = 1e-11 if X64 else 2e-4            # tests/test_transport_core.py EXACT
STOL = 1e-10 if X64 else 3e-3           # streaming vs reverse (probe training rows)
BETAS = (1.0, 0.5, 0.25, 0.125)
SPECS = ("1/2", "1/4", "1/8", "1,1/2,1/4,1/8")
FRAME_HZ = 16000 / 100


def _rel(a, b):
    fa, fb = (jax.flatten_util.ravel_pytree(t)[0] for t in (a, b))
    return float(jnp.linalg.norm(fa - fb) / jnp.linalg.norm(fb))


# -- frozen-clock linear algebra ------------------------------------------------------

def _q(beta, a, b):
    return TL.clock(jnp.zeros((), DT), jnp.asarray(a, DT), jnp.asarray(b, DT),
                    beta=jnp.asarray(beta, DT))


def line_map(beta, a, b):
    """(36 x 36) homogeneous map, state ordered [h(12), l(12), w(12)]; and the
    (36,) input maps of the current payload px and of the previous payload."""
    q, one, z = _q(beta, a, b), jnp.ones((), DT), jnp.zeros((), DT)

    def apply(F, px, lx):
        new, _, _ = TL.step(F.reshape(3, 12).T, q, one, z, px, z, lx, z, 3)
        return new.T.reshape(-1)
    M = np.asarray(jax.jacfwd(lambda F: apply(F, z, z))(jnp.zeros(36, DT)))
    bn = np.asarray(jax.jacfwd(lambda p: apply(jnp.zeros(36, DT), p, z))(z))
    bl = np.asarray(jax.jacfwd(lambda p: apply(jnp.zeros(36, DT), z, p))(z))
    return M, bn, bl


def stability(beta):
    rho = h_growth = full_growth = 0.0
    for a in np.linspace(-1, 1, 9):
        for b in np.linspace(-1, 1, 9):
            if a * a + b * b > 1 + 1e-12:
                continue
            M, _, _ = line_map(beta, a, b)
            rho = max(rho, float(max(abs(np.linalg.eigvals(M)))))
            Mk = np.eye(36)
            for _ in range(161):
                Mk = M @ Mk
                h_growth = max(h_growth, float(np.linalg.norm(Mk[:12, :12], 2)))
                full_growth = max(full_growth, float(np.linalg.norm(Mk, 2)))
    return dict(spectral_radius_max=rho, h_block_max_power_norm=h_growth,
                full_map_max_power_norm=full_growth, stable=rho < 1 and h_growth <= 1 + 1e-9)


def transfer(beta, T=2000):
    M, bn, bl = line_map(beta, 0.0, 0.0)
    c = beta / TL.WIDTH
    # impulse response of h (cells 0..11) to a unit payload at frame 0
    x = np.zeros(36)
    resp = np.zeros((T, 12))
    for t in range(T):
        x = M @ x + bn * (t == 0) + bl * (t == 1)
        resp[t] = x[:12]
    lag = np.arange(T)[:, None]
    dc = resp.sum(0)
    w = np.abs(resp) / np.abs(resp).sum(0, keepdims=True)
    centroid = (w * lag).sum(0)
    width = np.sqrt((w * (lag - centroid) ** 2).sum(0))
    # frequency response H_k(f) = sum_t resp_k(t) e^{-i 2 pi f t / frame rate}
    amp = {}
    for hz in (1, 4, 8, 16):
        e = np.exp(-2j * np.pi * hz / FRAME_HZ * np.arange(T))[:, None]
        H = (resp * e).sum(0)
        amp[f"{hz}Hz"] = dict(cell0=float(abs(H[0])), cell11=float(abs(H[11])))
    # reflection: energy in cells 0..10 after the impulse centroid has passed cell 11 by 3 widths
    after = int(centroid[11] + 3 * width[11])
    refl = float((resp[after:, :11] ** 2).sum() / (resp ** 2).sum())
    # start-up: unit step from frame 0, frames until cell k reaches 1 % / 50 % of its DC level
    x = np.zeros(36)
    step = np.zeros((T, 12))
    for t in range(T):
        x = M @ x + bn + bl * (t >= 1)
        step[t] = x[:12]
    first = lambda f: [int(np.argmax(step[:, k] >= f * dc[k])) for k in range(12)]
    return dict(courant=c, advection_delay_cell11=12 / c, dc_gain=dc.tolist(),
                centroid=centroid.tolist(), width=width.tolist(),
                width_over_centroid_cell11=float(width[11] / centroid[11]),
                width_in_cells_cell11=float(width[11] * c), amplitude=amp,
                reflection_energy_fraction=refl, step_1pct_frames=first(.01),
                step_50pct_frames=first(.5))


# -- real data ---------------------------------------------------------------------------

def _data(cache, n_val):
    from dataloaders import speech_commands10 as SC
    d, _ = SC.load_splits(cache, ("train", "val"))
    P = np.asarray(TM.make_projection("disc", 0, 20, 20, jnp.float32))
    scale = tuple(float(v) for v in TL.disc_scale(d["train"][0], P))
    xv, yv = d["val"]
    return np.asarray(xv[:n_val]), np.asarray(yv[:n_val]), scale


def real_section(xv, scale, beta, n=256):
    U = 20
    P = TM.make_projection("disc", 0, U, 20, DT)
    # equally spaced initial angles (the runner's family; offset from this key)
    theta = jnp.asarray(TL.init_theta(jax.random.PRNGKey(0), U, jnp.float64), DT)
    b = jnp.full((U,), beta, DT)

    def per_seq(x, s):
        X, Y = TL.project(x, P, "disc", scale)
        chi = jnp.arctan2(Y[0], X[0])
        phi = TL.WIND * theta + chi
        ac, as_ = jnp.cos(phi), jnp.sin(phi)
        T = X.shape[0]

        def run_payload(PX, PY):
            def body(carry, inp):
                f, lx, ly = carry
                xx, yy, px, py = inp
                f, R, _ = TL.step(f, TL.clock(theta, xx, yy, beta=b), ac, as_, px, py, lx, ly, 2)
                return (f, px, py), R.reshape(U, 12, 2)
            _, R = jax.lax.scan(body, (jnp.zeros((U, 12, 2), DT), PX[0], PY[0]), (X, Y, PX, PY))
            return R
        e = (jnp.arange(T) == s).astype(DT)[:, None] * jnp.ones((1, U), DT)
        E = (run_payload(e, 0 * e) ** 2).sum((-1, -2)) + (run_payload(0 * e, e) ** 2).sum((-1, -2))
        R = run_payload(TL.payload(X), TL.payload(Y))
        return E, (R ** 2).sum(-1)              # (T, U), (T, U, 12)
    xs = jnp.asarray(xv[:n], DT)
    E40, feat = jax.jit(jax.vmap(lambda x: per_seq(x, 40)))(xs)
    E0, _ = jax.jit(jax.vmap(lambda x: per_seq(x, 0)))(xs)
    E = np.asarray(E40.sum(0))[40:]            # (lags, U)
    w = E / E.sum(0, keepdims=True)
    lag = np.arange(E.shape[0])[:, None]
    cum = np.cumsum(w, 0)
    e0 = np.asarray(E0)                         # (n, T, U)
    retained = e0[:, -1] / e0.max(1)            # final-frame energy of a frame-0 impulse / its peak
    cell_rms = np.sqrt(np.asarray(feat).mean((0, 1, 2)))   # per cell, over seqs, frames, lines
    half = np.asarray(feat)[:, 80:].mean((0, 1, 2))
    return dict(mean_lag=float((w * lag).sum(0).mean()),
                lag90=[int(v) for v in (cum < .9).sum(0)], lag99=[int(v) for v in (cum < .99).sum(0)],
                lag90_median=float(np.median((cum < .9).sum(0))),
                lag99_median=float(np.median((cum < .99).sum(0))),
                horizon_truncated_by_sequence=bool(np.any(cum[-1] < .99)),
                frame0_impulse_energy_at_final_frame_over_peak=float(np.median(retained)),
                cell_rms=cell_rms.tolist(),
                cell_rms_second_half=np.sqrt(half).tolist(),
                downstream_over_input_cells_rms=float(cell_rms[8:].mean() / cell_rms[:4].mean()))


def precision_section(xv, scale, betas=BETAS, n=64):
    """float32 forward features and responses against float64 (needs x64 mode)."""
    if not X64:
        return dict(skipped="run with JAX_ENABLE_X64=1")
    U = 20
    out = {}
    for beta in betas:
        errs = {}
        for dt in (jnp.float32, jnp.float64):
            P = TM.make_projection("disc", 0, U, 20, dt)
            # the SAME angles in both precisions (init_theta's draw depends on the dtype)
            th = jnp.asarray(TL.init_theta(jax.random.PRNGKey(0), U, jnp.float64), dt)
            b = jnp.full((U,), beta, dt)
            f = jax.jit(jax.vmap(lambda x: TL.run(th, *TL.project(x, P, "disc", scale), 3, beta=b)))
            errs[dt] = [np.asarray(v, np.float64) for v in f(jnp.asarray(xv[:n], dt))]
        (f32, r32), (f64, r64) = errs[jnp.float32], errs[jnp.float64]
        out[str(beta)] = dict(
            feature_rel=float(np.linalg.norm(f32 - f64) / np.linalg.norm(f64)),
            response_rel=float(np.linalg.norm(r32 - r64) / np.linalg.norm(r64)),
            feature_max_abs=float(np.abs(f32 - f64).max()), feature_scale=float(np.abs(f64).max()))
    return out


def gradient_section(xv, yv, scale, spec, B=8):
    U = 20
    x, y = jnp.asarray(xv[:B], DT), jnp.asarray(yv[:B])
    kw = dict(learning="online", objective="per_step", norm="layer", final_norm="layer",
              lines=U, input_map="disc", disc_scale=scale, clock_scale=spec)
    single = RB.build_model("transport", 0, 0, 0, True, batched=False, **kw)
    full = RB.build_model("transport", 0, 0, 0, True, batched=False, **dict(kw, learning="full"))
    p = single.init({"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)},
                    x[0], jnp.ones(x.shape[1]), None)["params"]
    p = jax.tree_util.tree_map(lambda v: v.astype(DT), p)
    masks = ST.dropout_masks(jax.random.PRNGKey(5), B, 256, 0.1, DT)
    ls, gs, lgs = jax.jit(lambda q: ST.grad_fn("transport", single)(q, x, y, masks, 0.1))(p)
    lo, go, _ = jax.jit(lambda q: ST.reference_grads(single, q, x, y, masks, 0.1))(p)
    lf, gf, lgf = jax.jit(lambda q: ST.reference_grads(full, q, x, y, masks, 0.1))(p)
    return dict(spec=spec, B=B, T=int(x.shape[1]),
                online_vs_bptt_all=_rel(go, gf), online_vs_bptt_steering=_rel(go["steering"], gf["steering"]),
                streaming_vs_bptt_all=_rel(gs, gf), streaming_vs_bptt_steering=_rel(gs["steering"], gf["steering"]),
                streaming_vs_online_all=_rel(gs, go), loss_rel=abs(float(ls - lf)) / abs(float(lf)),
                logits_rel=_rel(lgs, lgf), steering_grad_norm=float(jnp.linalg.norm(gf["steering"])))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, help="speaker-disjoint MFCC cache (train + val read)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_val", type=int, default=256)
    a = ap.parse_args(argv)
    jax.config.update("jax_default_matmul_precision", "highest")
    out = dict(precision="float64" if X64 else "float32", backend=jax.default_backend(),
               tolerances=dict(online_vs_bptt=TOL, streaming=STOL))
    xv, yv, scale = _data(a.cache, a.n_val)
    if X64:
        # properties of the numerical scheme (exact linear algebra), evaluated in
        # float64 only; the float32 run records the training-precision rows
        out["stability"] = {str(b): stability(b) for b in BETAS}
        out["transfer"] = {str(b): transfer(b) for b in BETAS}
    else:
        out["stability"] = out["transfer"] = {}
    out["real"] = {str(b): real_section(xv, scale, b, a.n_val) for b in BETAS}
    out["float32_vs_float64"] = precision_section(xv, scale)
    out["gradients"] = [gradient_section(xv, yv, scale, s) for s in (None,) + SPECS]
    fails = [f"stability {b}" for b, r in out["stability"].items() if not r["stable"]]
    for b, r in out["transfer"].items():
        if max(abs(g - 1) for g in r["dc_gain"]) > 1e-6:
            fails.append(f"dc gain {b}")
    for r in out["gradients"]:
        if max(r["online_vs_bptt_all"], r["online_vs_bptt_steering"]) > TOL \
                or max(r["streaming_vs_bptt_all"], r["streaming_vs_online_all"], r["loss_rel"],
                       r["logits_rel"]) > STOL:
            fails.append(f"gradients {r['spec']}")
    out["failures"], out["passed"] = fails, not fails
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    _print(out)
    print("CLOCK_SCALE_CHECK", "PASS" if out["passed"] else f"FAIL {fails}")
    return 0 if out["passed"] else 1


def _print(o):
    print(f"precision {o['precision']}")
    if not o["stability"]:
        print("stability/transfer: float64 run only")
    print("beta    rho_max  |h^k|max  |M^k|max  c      12/c   DCgain_max_dev  cent11  width11 "
          "w/cent  w_cells  refl     1%fill_c11  50%fill_c11")
    for b in (map(str, BETAS) if o["stability"] else []):
        s, t = o["stability"][b], o["transfer"][b]
        print(f"{b:6s}  {s['spectral_radius_max']:.4f}  {s['h_block_max_power_norm']:.4f}    "
              f"{s['full_map_max_power_norm']:8.2f}  {t['courant']:.4f} {t['advection_delay_cell11']:6.1f} "
              f"{max(abs(g - 1) for g in t['dc_gain']):.1e}         {t['centroid'][11]:6.1f}  "
              f"{t['width'][11]:6.1f}  {t['width_over_centroid_cell11']:.3f}  {t['width_in_cells_cell11']:.2f}  "
              f"{t['reflection_energy_fraction']:.1e}  {t['step_1pct_frames'][11]:5d}  {t['step_50pct_frames'][11]:5d}")
    print("beta    |H| cell0/cell11 at 1, 4, 8, 16 Hz")
    for b in (map(str, BETAS) if o["transfer"] else []):
        am = o["transfer"][b]["amplitude"]
        print(f"{b:6s}  " + "  ".join(f"{am[k]['cell0']:.3f}/{am[k]['cell11']:.3f}" for k in am))
    print("beta    real: mean_lag  lag90_med  lag99_med  truncated  frame0_final/peak  cellRMS c0 c5 c11  downstream/input")
    for b in map(str, BETAS):
        r = o["real"][b]
        print(f"{b:6s}  {r['mean_lag']:8.1f}  {r['lag90_median']:8.0f}  {r['lag99_median']:8.0f}  "
              f"{str(r['horizon_truncated_by_sequence']):9s}  {r['frame0_impulse_energy_at_final_frame_over_peak']:.2e}  "
              f"{r['cell_rms'][0]:.3f} {r['cell_rms'][5]:.3f} {r['cell_rms'][11]:.3f}  "
              f"{r['downstream_over_input_cells_rms']:.3f}")
    if "skipped" not in o["float32_vs_float64"]:
        for b, r in o["float32_vs_float64"].items():
            print(f"float32 vs float64 beta {b}: features {r['feature_rel']:.2e}, responses {r['response_rel']:.2e}")
    for r in o["gradients"]:
        print(f"grad {str(r['spec']):14s} online-vs-BPTT {r['online_vs_bptt_all']:.2e} "
              f"(steering {r['online_vs_bptt_steering']:.2e})  streaming-vs-BPTT {r['streaming_vs_bptt_all']:.2e} "
              f"(steering {r['streaming_vs_bptt_steering']:.2e})  loss {r['loss_rel']:.1e}  "
              f"|g_steer| {r['steering_grad_norm']:.2e}")


if __name__ == "__main__":
    sys.exit(main())

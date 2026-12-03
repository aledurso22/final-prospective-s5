"""Why the transport learner needs adapting on raw waveforms, and what a minimal
adaptation does (MEASUREMENTS ONLY: nothing here is used by a model).

    python -m experiments.raw_audio.transport_diagnostic --cache RAW --mfcc_cache MFCC --out d.json

Sections
  line       the 12-cell line near the disc centre (where raw samples land),
             as a function of the fixed clock multiplier beta and the tick rate:
             impulse horizon (90 / 99 % of the response energy) in ticks and ms,
             and the gain at a set of physical frequencies (relative to 1 Hz).
             Compared: MFCC frames (100 Hz) at beta = 1/2 (the g5 selection) and
             raw samples (16 kHz) at beta = 1, 1/2 and 1/320 (= 1/2 x 100/16000,
             the same horizon in physical time).
  radius     projected radius under the disc map (training-split max scale):
             MFCC frames; raw samples; the prototype envelope front end.
  frontend   the prototype: 20 fixed causal band-pass biquads (mel-spaced
             centres 100 Hz - 7 kHz, Q from the spacing), full-wave rectifier,
             one-pole low-pass (tau 10 ms), log(. + 1e-3), per-band training
             standardisation. Zero trainable parameters.
TRAINING rows only; never the test split.
"""
from __future__ import annotations

import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as onp

from dataloaders import speech_commands10 as SC
from s5.transport import line as TL
from s5.transport import model as TM

FS = 16000.0


def line_response(beta, fs, T, eps=1e-3, freqs=(1, 4, 8, 16, 32, 64, 250, 1000)):
    """One line (theta = 0), input X = eps (1 + u_t), Y = 0: the first-order
    response to u (difference to the u = 0 run). Returns horizons and gains."""
    theta = jnp.zeros((1,), jnp.float64)
    b = None if beta == 1 else jnp.asarray([beta], jnp.float64)

    def feats(u):
        X = (eps * (1. + u))[:, None]
        Y = jnp.zeros_like(X)
        return TL.run(theta, X, Y, registers=2, beta=b)[0][:, 0, :]     # (T, 24)

    base = feats(jnp.zeros((T,), jnp.float64))
    t0 = 10
    imp = feats(jnp.zeros((T,), jnp.float64).at[t0].set(1.)) - base
    e = (imp[t0:] ** 2).sum(-1)
    c = onp.cumsum(onp.asarray(e)) / float(e.sum())
    h90, h99 = int(onp.searchsorted(c, .9)), int(onp.searchsorted(c, .99))
    t = jnp.arange(T) / fs
    gains = {}
    half = T // 2
    for f in freqs:
        if f >= fs / 2:
            continue
        r = feats(jnp.sin(2 * jnp.pi * f * t)) - base
        gains[f] = float(jnp.sqrt((r[half:] ** 2).mean()))
    ref = gains.get(1) or 1.0
    return dict(beta=beta, fs=fs, courant=beta / TL.WIDTH,
                horizon90=dict(ticks=h90, ms=1e3 * h90 / fs),
                horizon99=dict(ticks=h99, ms=1e3 * h99 / fs),
                gain_rel_1Hz={str(k): v / ref for k, v in gains.items()})


# -- prototype front end (diagnostic only) -------------------------------------------

def mel(f):
    return 2595. * onp.log10(1. + f / 700.)


def imel(m):
    return 700. * (10 ** (m / 2595.) - 1.)


def biquads(n=20, lo=100., hi=7000.):
    cm = onp.linspace(mel(lo), mel(hi), n)
    fc = imel(cm)
    edges = imel(onp.concatenate([[cm[0] - (cm[1] - cm[0])], cm, [cm[-1] + (cm[-1] - cm[-2])]]))
    bw = (edges[2:] - edges[:-2]) / 2
    Q = fc / bw
    w0 = 2 * onp.pi * fc / FS
    alpha = onp.sin(w0) / (2 * Q)
    a0 = 1 + alpha
    b = onp.stack([alpha, onp.zeros_like(alpha), -alpha], 1) / a0[:, None]   # 0 dB peak band-pass
    a = onp.stack([onp.ones_like(alpha), -2 * onp.cos(w0) / a0, (1 - alpha) / a0], 1)
    return fc, Q, b, a


def frontend(x, tau=0.010, floor=1e-3):
    """x (N, T) standardised waveform -> log envelopes (N, T, 20), causal, per sample."""
    from scipy.signal import lfilter
    fc, Q, b, a = biquads()
    k = 1. - onp.exp(-1. / (tau * FS))
    out = onp.empty(x.shape + (len(fc),), onp.float32)
    for j in range(len(fc)):
        y = lfilter(b[j], a[j], x, axis=-1)
        env = lfilter([k], [1., -(1. - k)], onp.abs(y), axis=-1)
        out[..., j] = onp.log(env + floor)
    return out, dict(centres_hz=[float(v) for v in fc], Q=[float(v) for v in Q], tau_s=tau,
                     floor=floor, trainable_parameters=0,
                     fixed_constants=len(fc) * (5 + 1) + 2 * len(fc),
                     state_scalars_per_sequence=3 * len(fc),
                     flops_per_sample=len(fc) * (9 + 1 + 3 + 1 + 2))


def radius_stats(X, U=20, seed=0, stats_rows=None):
    """Disc map with the training-max scale computed on the same rows."""
    P = onp.asarray(TM.make_projection("disc", seed, U, X.shape[-1], jnp.float32), onp.float64)
    scale = TL.disc_scale(X, P)
    v = onp.einsum("uan,btn->btua", P, X.astype(onp.float64))
    r = onp.sqrt((v * v).sum(-1)) / scale[None, None, :]
    q = onp.quantile(r, [.5, .9, .999])
    return dict(median=float(q[0]), p90=float(q[1]), p999=float(q[2]),
                clock_modulation_median=float(TL.STRENGTH * q[0]),
                first_frame_radius_min=float(r[:, 0].min()))


# -- operating-regime horizons (the g5 analysis definition) -----------------------

def operating_horizons(Xin, P, scale, theta, beta, s, tick_s, batch=8):
    """experiments/transport/analyze_runs.py's impulse definition, unchanged: the
    clock is driven by the real input sequences Xin (N, T, n); a unit impulse
    enters the payload (each of the two payload axes, separately) at tick s;
    the response energy of the line's 24 features is summed over sequences;
    lag90 / lag99 = number of ticks whose cumulative energy share is < .9 / .99;
    mean lag = energy-weighted mean. Reported per line, then the median over
    lines, in ticks and in milliseconds (tick_s seconds per tick)."""
    U = P.shape[0]
    b = None if beta is None else jnp.full((U,), beta, jnp.float32)
    P = jnp.asarray(P, jnp.float32)
    th = jnp.asarray(theta, jnp.float32)

    def impulse(x):
        X, Y = TL.project(x, P, "disc", scale)
        chi = jnp.arctan2(Y[0], X[0])
        phi = TL.WIND * th + chi
        ac, as_ = jnp.cos(phi), jnp.sin(phi)
        T = X.shape[0]
        e = (jnp.arange(T) == s).astype(x.dtype)[:, None] * jnp.ones((1, U), x.dtype)

        def energy(PX, PY):
            def body(carry, inp):
                f, lx, ly = carry
                xx, yy, px, py = inp
                f, R, _ = TL.step(f, TL.clock(th, xx, yy, beta=b), ac, as_, px, py, lx, ly, 2)
                return (f, px, py), (R ** 2).sum(-1)
            _, E = jax.lax.scan(body, (jnp.zeros((U, 12, 2), x.dtype), PX[0], PY[0]), (X, Y, PX, PY))
            return E
        return energy(e, 0 * e) + energy(0 * e, e)
    f = jax.jit(jax.vmap(impulse))
    E = 0
    for i in range(0, Xin.shape[0], batch):
        E = E + onp.asarray(f(jnp.asarray(Xin[i:i + batch], jnp.float32)), onp.float64).sum(0)
    E = E[s:]
    w = E / E.sum(0, keepdims=True)
    cum = onp.cumsum(w, 0)
    lag = onp.arange(E.shape[0])[:, None]
    l90, l99, ml = (cum < .9).sum(0), (cum < .99).sum(0), (w * lag).sum(0)
    med = lambda v: float(onp.median(v))
    return dict(beta=beta, tick_ms=1e3 * tick_s, impulse_tick=s, window_ticks=int(E.shape[0]),
                window_ms=1e3 * tick_s * E.shape[0],
                lag90=dict(ticks=med(l90), ms=1e3 * tick_s * med(l90)),
                lag99=dict(ticks=med(l99), ms=1e3 * tick_s * med(l99)),
                mean_lag=dict(ticks=med(ml), ms=1e3 * tick_s * med(ml)),
                truncated_lines=int((cum[-1] < .99).sum()),
                per_line_lag90_ms=[float(1e3 * tick_s * v) for v in l90])


def horizons_main(raw_cache, mfcc_cache, rows, betas_raw, out):
    from s5 import acoustic_frontend as FE
    U = 20
    theta = onp.asarray(TL.init_theta(jax.random.PRNGKey(0), U))
    dm, man = SC.load_splits(mfcc_cache, ("train",))
    hop = man.get("mfcc", {}).get("hop_length", 100)
    fps = FS / hop
    Xm = onp.asarray(dm["train"][0][:rows], onp.float32)
    Pm = onp.asarray(TM.make_projection("disc", 0, U, Xm.shape[-1], jnp.float32))
    sm = [float(v) for v in TL.disc_scale(onp.asarray(dm["train"][0][:2000]), Pm)]
    res = dict(mfcc_frames_per_s=fps, mfcc_hop=hop, rows=rows,
               theta="initialisation (seed 0); no trained angles exist for raw input",
               scales="disc scale: MFCC from 2000 training rows, front end from the same "
                      "`rows` training rows (statistics too)")
    res["mfcc_beta_1_2"] = operating_horizons(Xm, Pm, sm, theta, .5, 40, 1 / fps)
    dr, _ = SC.load_splits(raw_cache, ("train",))
    Xr = onp.asarray(dr["train"][0][:rows], onp.float32)
    mu, sd = FE.fit_stats(Xr)
    c = FE.constants(mu, sd)
    V = onp.asarray(jax.jit(lambda x: FE.run_batch(c, x))(jnp.asarray(Xr)))
    Pr = onp.asarray(TM.make_projection("disc", 0, U, FE.BANDS, jnp.float32))
    sr = [float(v) for v in TL.disc_scale(V, Pr)]
    s_raw = int(round(40 * FS / fps))
    for bta in betas_raw:
        res[f"frontend_beta_{bta}"] = operating_horizons(V, Pr, sr, theta, float(eval(bta)),
                                                         s_raw, 1 / FS)
    json.dump(res, open(out, "w"), indent=2)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--mfcc_cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=200)
    ap.add_argument("--horizons", action="store_true",
                    help="only the operating-regime horizons (g5 definition)")
    ap.add_argument("--betas", default="1/200")
    a = ap.parse_args(argv)
    if a.horizons:
        r = horizons_main(a.cache, a.mfcc_cache, a.rows, a.betas.split(","), a.out)
        print(json.dumps({k: (v if not isinstance(v, dict) else
                              {kk: vv for kk, vv in v.items() if kk != "per_line_lag90_ms"})
                          for k, v in r.items()}, indent=1))
        return
    jax.config.update("jax_enable_x64", True)
    out = {}
    t0 = time.time()
    out["line"] = [line_response(.5, 100., 400),
                   line_response(1., FS, 400), line_response(.5, FS, 400),
                   line_response(1 / 320, FS, 16000)]
    data, _ = SC.load_splits(a.cache, ("train",))
    Xr = onp.asarray(data["train"][0][:a.rows], onp.float64)          # (N, 16000, 1)
    dm, _ = SC.load_splits(a.mfcc_cache, ("train",))
    Xm = onp.asarray(dm["train"][0][:a.rows], onp.float64)
    fe, info = frontend(Xr[..., 0])
    mu, sd = fe.mean((0, 1)), fe.std((0, 1))
    fe = (fe - mu) / sd
    out["frontend"] = dict(info, note="standardisation and disc scale from these training rows")
    out["radius"] = dict(mfcc=radius_stats(Xm), raw=radius_stats(Xr), frontend=radius_stats(fe))
    out["seconds"] = time.time() - t0
    json.dump(out, open(a.out, "w"), indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

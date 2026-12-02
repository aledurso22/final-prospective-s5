import json, numpy as onp, jax, jax.numpy as jnp, optax
from common import *
from s5.transport import line as TL, model as TM
out = {}
def q(v): return onp.round(onp.percentile(v, [0, 10, 50, 90, 100]), 2).tolist()
# TSS timescales
a, model, em, s0, best, last, mb, ml = states(ARMS[1])
for nm, st in (("init", s0), ("best", best)):
    tau = onp.exp(onp.asarray(st.params["tss"]["log_tau"], onp.float64))
    om = onp.asarray(st.params["tss"]["omega"], onp.float64)
    out[f"tss_{nm}"] = dict(tau_quantiles=q(tau), frac_tau_gt_20=float((tau > 20).mean()), frac_tau_gt_80=float((tau > 80).mean()),
                           rot_rad_per_frame_abs_quantiles=q(onp.abs(om/tau)))
    print("TSS", nm, out[f"tss_{nm}"])
t0 = onp.exp(onp.asarray(s0.params["tss"]["log_tau"])); tb = onp.exp(onp.asarray(best.params["tss"]["log_tau"]))
print("TSS |log tau change| median/max", onp.median(onp.abs(onp.log(tb/t0))), onp.abs(onp.log(tb/t0)).max(), "corr", onp.corrcoef(onp.log(t0), onp.log(tb))[0,1])
# alpha_p S5 timescales: A_bar = exp(Lambda Delta), Re Lambda clipped <= -1e-4
for arm in ARMS[2:]:
    a, model, em, s0, best, last, mb, ml = states(arm)
    for nm, st in (("init", s0), ("best", best)):
        taus = []
        for l in ("layers_0", "layers_1"):
            s = st.params["encoder"][l]["seq"]
            re = onp.minimum(onp.asarray(s["Lambda_re"], onp.float64), -1e-4)
            dt = onp.exp(onp.asarray(s["log_step"][:, 0], onp.float64))
            taus.append(1/(-re*dt))
        out[f"{arm}_{nm}"] = {l: q(t) for l, t in zip(("layer0", "layer1"), taus)}
        print(arm, nm, "tau frames quantiles [0,10,50,90,100]:", out[f"{arm}_{nm}"])
# transport: chi, the per-sequence launch angle from frame 0
a, model, em, s0, best, last, mb, ml = states(ARMS[0])
P = TM.make_projection("disc", 0, 20, 20)
Xva, Yva = data()["val"]
X0, Y0 = jax.vmap(lambda x: TL.project(x[:1], P, "disc", a.disc_scale))(jnp.asarray(Xva))
chi = onp.arctan2(onp.asarray(Y0)[:, 0], onp.asarray(X0)[:, 0])        # (N, U)
R = onp.abs(onp.exp(1j*chi).mean(0))
print("chi circular concentration per line (1 = identical across sequences, 0 = uniform):", onp.round(R, 3))
out["chi_resultant_length"] = R.tolist()
r0 = onp.hypot(onp.asarray(X0)[:, 0], onp.asarray(Y0)[:, 0])
print("radius of frame 0: median", onp.median(r0), "p10", onp.percentile(r0, 10))
json.dump(out, open("step4.json", "w"), indent=1)

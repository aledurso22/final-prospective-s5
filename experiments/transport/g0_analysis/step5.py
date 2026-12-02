import json, numpy as onp
from common import *
lr = lambda s: 1e-6 + 0.5*(1e-3-1e-6)*(1+onp.cos(onp.pi*min(s, 961*300)/(961*300)))
out = {}
for arm in ARMS:
    m = [r for r in metrics(arm) if r.get("mode") == "train"]
    E = onp.array([r["epoch"] for r in m]); va = onp.array([r["val_accuracy"] for r in m])
    tl = onp.array([r["train_loss"] for r in m]); ta = onp.array([r["train_acc"] for r in m])
    vce = onp.array([r["val_cross_entropy"] for r in m]); ts = onp.cumsum([r["train_s"] for r in m])
    gn = onp.array([r["grad_norm"] for r in m])
    b = int(va.argmax())
    o = dict(epochs=len(m), best_epoch=int(E[b]), best_val=float(va[b]), lr_at_stop=lr(m[-1]["updates"]), lr_frac_of_peak=lr(m[-1]["updates"])/1e-3,
             train_s_per_epoch=float(onp.median([r["train_s"] for r in m])),
             val_at_epoch={int(e): float(va[e]) for e in (0, 4, 9, 19, 29, 47, 68) if e < len(va)},
             best_val_by_epoch={int(e): float(va[:e+1].max()) for e in (9, 19, 29, 47, 68) if e < len(va)},
             last20_val_mean=float(va[-20:].mean()), last20_val_std=float(va[-20:].std()),
             train_loss_first_last20=[float(tl[-40:-20].mean()), float(tl[-20:].mean())],
             train_acc_running_last5=float(ta[-5:].mean()), val_last5=float(va[-5:].mean()),
             val_ce_best_epoch=float(vce[b]), val_ce_min=float(vce.min()), val_ce_min_epoch=int(vce.argmin()),
             grad_norm_last10=float(gn[-10:].mean()), cum_train_s=ts.tolist(), val=va.tolist(), train_loss=tl.tolist())
    out[arm] = o
    print(arm, {k: v for k, v in o.items() if k not in ("cum_train_s", "val", "train_loss")})
# matched compute: best val so far within a training-time budget (measured GPU seconds on the same RTX 4090 node)
for budget in (193, 500, 984, 1240, 3545):
    row = {}
    for arm in ARMS:
        ts = onp.array(out[arm]["cum_train_s"]); va = onp.array(out[arm]["val"])
        k = (ts <= budget)
        row[arm] = (float(va[k].max()) if k.any() else None, int(k.sum()))
    print("train-seconds budget", budget, row)
json.dump(out, open("step5.json", "w"), indent=1)

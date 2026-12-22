"""2.39 study (فيلدي): one main stock and one backup a day. Which daily rule picks the best single stock out of
sample? Walk-forward 2019-2026 scores from forecast.study; judged on the next session and the next 5 sessions."""
import json

import pandas as pd

from lab_common import frames, save
from engine import costs, forecast, nextday

fr, notes = frames(fresh=False)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
X0 = nextday.features(fr)
keep = {}
forecast.study(fr, fee_rt_pct=fee, X=X0, kinds=("gbm",), keep=keep)
X = forecast.add_targets(X0, fr)
D = (pd.DataFrame({"s5": keep[(5, "gbm")]["score"]}).join(pd.DataFrame({"s1": keep[(1, "gbm")]["score"]}), how="inner")
     .join(X[["n5", "nxt", "liq", "std20"]], how="inner").dropna(subset=["s5", "s1", "n5", "nxt"]))
g = D.groupby(level="date")
D["r5"], D["r1"], D["rl"], D["rv"] = g["s5"].rank(pct=True), g["s1"].rank(pct=True), g["liq"].rank(pct=True), g["std20"].rank(pct=True)
D["m5"], D["m1"] = g["n5"].transform("mean"), g["nxt"].transform("mean")
RULES = {
    "top5": lambda x: x["r5"],
    "top5_liq": lambda x: x["r5"].where(x["rl"] >= 0.5),
    "top5_liq_h1": lambda x: x["r5"].where((x["rl"] >= 0.5) & (x["r1"] >= 0.6)),
    "sum_liq": lambda x: (x["r5"] + x["r1"]).where(x["rl"] >= 0.5),
    "sum_liq_calm": lambda x: (x["r5"] + x["r1"]).where((x["rl"] >= 0.5) & (x["rv"] <= 0.8)),
    "top5_liq_calm": lambda x: x["r5"].where((x["rl"] >= 0.5) & (x["rv"] <= 0.8)),
}
out = {"notes": notes, "rows": int(len(D)), "rules": {}}
for name, fn in RULES.items():
    rows = []
    for d, x in D.groupby(level="date"):
        if len(x) < 20:
            continue
        sc = fn(x).dropna()
        if len(sc) < 2:
            continue
        top = sc.nlargest(2).index
        for k, i in enumerate(top):
            r = x.loc[i]
            rows.append((d, k, r["nxt"] - r["m1"], r["n5"] - r["m5"], r["n5"] > r["m5"], r["n5"] > 0, r["n5"], r["nxt"] > r["m1"]))
    R = pd.DataFrame(rows, columns=["d", "k", "x1", "x5", "beat5", "up5", "n5", "beat1"])
    res = {}
    for k, lab in ((0, "main"), (1, "backup")):
        q = R[R.k == k]
        yrs = q.groupby(pd.DatetimeIndex(q.d).year)["x5"].mean() * 100
        res[lab] = {"n": int(len(q)), "x1_pct": round(float(q.x1.mean() * 100), 3), "beat1_pct": round(float(q.beat1.mean() * 100), 1),
                    "x5_pct": round(float(q.x5.mean() * 100), 3), "beat5_pct": round(float(q.beat5.mean() * 100), 1),
                    "up5_pct": round(float(q.up5.mean() * 100), 1), "bad5_pct": round(float((q.n5 < -0.05).mean() * 100), 1),
                    "years_x5": {str(y): round(float(v), 2) for y, v in yrs.items()}, "pos_years": int((yrs > 0).sum())}
    out["rules"][name] = res
    print(name, json.dumps(res), flush=True)
save("myfield.json", out)

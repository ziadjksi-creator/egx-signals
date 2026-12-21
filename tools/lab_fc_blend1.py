"""2.33 study (the reverse): does the 5-session ranking help the next-day ranking? Both models' out-of-sample nightly scores
(walk-forward, years never trained on), blended as day-ranks: rank5 + w * rank1. Judged on the 5-session ranking (IC)
and the top-10's 5-session margin over the average stock, year by year. Taken only if it holds up in most years."""
import json

import numpy as np
import pandas as pd

from lab_common import frames, save
from engine import costs, forecast, nextday

fr, notes = frames(fresh=False)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
X0 = nextday.features(fr)
keep = {}
forecast.study(fr, fee_rt_pct=fee, X=X0, kinds=("gbm",), keep=keep, cfg={**forecast.CFG, "blend1": 0})
X = forecast.add_targets(X0, fr)
s1, s5 = keep[(1, "gbm")]["score"], keep[(5, "gbm")]["score"]
D = pd.DataFrame({"s5": s5}).join(pd.DataFrame({"s1": s1}), how="inner").join(X[["nxt"]].rename(columns={"nxt": "n5"}), how="inner").dropna()
g = D.groupby(level="date")
D["r5"] = g["s5"].rank(pct=True)
D["r1"] = g["s1"].rank(pct=True)
D["ry"] = g["n5"].rank(pct=True)
D["yr"] = D.index.get_level_values("date").year
out = {"notes": notes, "rows": int(len(D)), "w": {}}
days = sorted(set(D.index.get_level_values("date")))
every5 = set(days)   # next-day: every night
for w in (0.0, 0.15, 0.3, 0.5, 1.0):
    D["b"] = D["r1"] + w * D["r5"]
    ic = D.groupby(level="date").apply(lambda x: np.corrcoef(x["b"].rank(), x["ry"])[0, 1] if len(x) > 20 else np.nan).dropna()
    sel = D[D.index.get_level_values("date").isin(every5)]
    top = sel.groupby(level="date").apply(lambda x: x.nlargest(10, "b")["n5"].mean() - x["n5"].mean() if len(x) > 20 else np.nan).dropna() * 100
    yrs = {}
    for y in sorted(set(D["yr"])):
        a = ic[ic.index.year == y]
        b = top[top.index.year == y]
        yrs[str(y)] = [round(float(a.mean()), 4), round(float(b.mean()), 3)]
    out["w"][str(w)] = {"ic": round(float(ic.mean()), 4), "ic_t": round(float(ic.mean() / ic.std() * np.sqrt(len(ic))), 2),
                        "top10_minus_avg_pct": round(float(top.mean()), 3), "years": yrs}
    print(w, json.dumps(out["w"][str(w)]), flush=True)
base = out["w"]["0.0"]["years"]
for w, r in out["w"].items():
    r["better_years_ic"] = sum(1 for y in r["years"] if r["years"][y][0] > base[y][0])
    r["better_years_top"] = sum(1 for y in r["years"] if r["years"][y][1] > base[y][1])
save("fc_blend1.json", out)
print(json.dumps({w: (r["ic"], r["top10_minus_avg_pct"], r["better_years_ic"], r["better_years_top"]) for w, r in out["w"].items()}))

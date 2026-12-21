"""2.33 study: on top of the 2.33.0 blend (5-session + half the next-day ranking, per learner), does adding the ridge
learner's blended ranking to the boosted trees' one help the 5-session list? Walk-forward 2019-2026, unseen years."""
import json

import numpy as np
import pandas as pd

from lab_common import frames, save
from engine import costs, forecast, nextday

fr, notes = frames(fresh=False)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
X0 = nextday.features(fr)
keep = {}
forecast.study(fr, fee_rt_pct=fee, X=X0, kinds=("lin", "gbm"), keep=keep)
X = forecast.add_targets(X0, fr)
D = pd.DataFrame({"g": keep[(5, "gbm")]["score"]}).join(pd.DataFrame({"l": keep[(5, "lin")]["score"]}), how="inner").join(X[["n5"]], how="inner").dropna()
g = D.groupby(level="date")
D["rg"], D["rl"], D["ry"] = g["g"].rank(pct=True), g["l"].rank(pct=True), g["n5"].rank(pct=True)
out = {"notes": notes, "rows": int(len(D)), "w": {}}
days = sorted(set(D.index.get_level_values("date")))
every5 = set(days[::5])
for w in (0.0, 0.25, 0.5, 1.0):
    D["b"] = D["rg"] + w * D["rl"]
    ic = D.groupby(level="date").apply(lambda x: np.corrcoef(x["b"].rank(), x["ry"])[0, 1] if len(x) > 20 else np.nan).dropna()
    sel = D[D.index.get_level_values("date").isin(every5)]
    top = sel.groupby(level="date").apply(lambda x: x.nlargest(10, "b")["n5"].mean() - x["n5"].mean() if len(x) > 20 else np.nan).dropna() * 100
    yrs = {str(y): [round(float(ic[ic.index.year == y].mean()), 4), round(float(top[top.index.year == y].mean()), 3)] for y in sorted(set(ic.index.year))}
    out["w"][str(w)] = {"ic": round(float(ic.mean()), 4), "top10_minus_avg_pct": round(float(top.mean()), 3), "years": yrs}
    print(w, json.dumps(out["w"][str(w)]), flush=True)
base = out["w"]["0.0"]["years"]
for w, r in out["w"].items():
    r["better_years_ic"] = sum(1 for y in r["years"] if r["years"][y][0] > base[y][0])
    r["better_years_top"] = sum(1 for y in r["years"] if r["years"][y][1] > base[y][1])
save("fc_blend2.json", out)
print(json.dumps({w: (r["ic"], r["top10_minus_avg_pct"], r["better_years_ic"], r["better_years_top"]) for w, r in out["w"].items()}))

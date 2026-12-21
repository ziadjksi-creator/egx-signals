"""2.34 study: a third model that ranks stocks on their next 10 sessions, blended into the 2.33 five-session ranking
(rank5 + w * rank10). Walk-forward 2019-2026 on years never trained on; judged on the 5-session ranking (IC) and the
top 10's 5-session margin over the average stock (non-overlapping), year by year."""
import json
import math

import numpy as np
import pandas as pd

from lab_common import frames, save
from engine import costs, forecast, nextday

fr, notes = frames(fresh=False)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
_add = forecast.add_targets


def add10(X, frames_):
    X = _add(X, frames_)
    C = nextday._panel(frames_, "close")
    n10 = (C.shift(-10) / C - 1).stack(future_stack=True).reindex(X.index)
    X["n10"] = n10
    X["z10"] = (X["n10"] / (X["sig"] * math.sqrt(10))).clip(-forecast.ZCLIP, forecast.ZCLIP)
    X["k10"] = X["n10"].groupby(level="date").rank(pct=True) - 0.5
    return X


forecast.add_targets = add10
forecast._ret_col = lambda h: {1: "nxt", 5: "n5", 10: "n10"}[h]
forecast.HORIZONS = (1, 5, 10)
X0 = nextday.features(fr)
keep = {}
forecast.study(fr, fee_rt_pct=fee, X=X0, kinds=("gbm",), keep=keep)
X = add10(X0, fr)
D = pd.DataFrame({"s5": keep[(5, "gbm")]["score"]}).join(pd.DataFrame({"s10": keep[(10, "gbm")]["score"]}), how="inner").join(X[["n5"]], how="inner").dropna()
g = D.groupby(level="date")
D["r5"], D["r10"], D["ry"] = g["s5"].rank(pct=True), g["s10"].rank(pct=True), g["n5"].rank(pct=True)
out = {"notes": notes, "rows": int(len(D)), "w": {}}
days = sorted(set(D.index.get_level_values("date")))
every5 = set(days[::5])
for w in (0.0, 0.25, 0.5, 1.0):
    D["b"] = D["r5"] + w * D["r10"]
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
save("fc_h10.json", out)
print(json.dumps({w: (r["ic"], r["top10_minus_avg_pct"], r["better_years_ic"], r["better_years_top"]) for w, r in out["w"].items()}))

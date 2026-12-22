"""2.45 study: is the five-session forecast better on some stocks than on others, and does that last?

Walk-forward 2019-2026 (years never trained on), the production five-session score. For every stock and year:
- ic: the time-series rank correlation between where the stock stood in the night's ranking and where its real
  five-session move stood among all stocks that night;
- hit: how often "upper half" / "lower half" came true (same idea in plain words).
Persistence: across stocks, does last years' skill (all earlier judged years, shrunk toward 0) line up with this year's?
Use: does leaning on that past skill improve the top 10 (non-overlapping five-session margin over the average stock)?
The answer decides whether the app may use it in the ranking (only if it wins year after year) or shows it as a record only."""
import json
import os

import numpy as np
import pandas as pd

from lab_common import frames, save
from engine import costs, forecast, nextday

if os.environ.get("DRY"):
    import pickle
    D, notes = pickle.load(open(os.environ["DRY"], "rb")), {}
else:
    fr, notes = frames(fresh=False)
    fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
    X0 = nextday.features(fr)
    keep = {}
    forecast.study(fr, fee_rt_pct=fee, X=X0, kinds=("gbm",), keep=keep)
    X = forecast.add_targets(X0, fr)
    D = keep[(5, "gbm")][["pct"]].join(X[["n5"]], how="inner").dropna()
D["ry"] = D.groupby(level="date")["n5"].rank(pct=True)
D["hit"] = ((D["pct"] > 0.5) == (D["ry"] > 0.5)).astype(float)
dates = D.index.get_level_values("date")
D["yr"] = dates.year
syms = D.index.get_level_values(-1)
D["tick"] = syms


def _ic(g):
    if len(g) < 40:
        return np.nan
    return float(np.corrcoef(g["pct"].rank(), g["ry"].rank())[0, 1])


per = D.groupby(["tick", "yr"]).apply(lambda g: pd.Series({"ic": _ic(g), "hit": g["hit"].mean(), "n": len(g)}))
per = per.dropna()
years = sorted(set(per.index.get_level_values("yr")))
out = {"notes": notes, "rows": int(len(D)), "years": {}, "use": {}}

# shrunk prior skill: sum of earlier yearly ics / (number of earlier years + K)
K = 2.0
prior = {}
for y in years:
    past = per[per.index.get_level_values("yr") < y]
    if past.empty:
        continue
    g = past.groupby(level="tick")
    prior[y] = (g["ic"].sum() / (g["ic"].count() + K)).rename("prior")
    now = per.xs(y, level="yr")
    j = now.join(prior[y], how="inner")
    if len(j) < 30:
        continue
    rho = float(j["prior"].rank().corr(j["ic"].rank()))
    q = pd.qcut(j["prior"], 3, labels=False, duplicates="drop")
    out["years"][str(y)] = {"stocks": int(len(j)), "rho_prior_vs_now": round(rho, 3),
                            "ic_now_by_prior_third": [round(float(j[q == k]["ic"].mean()), 4) for k in range(3)],
                            "hit_now_by_prior_third": [round(float(j[q == k]["hit"].mean()), 3) for k in range(3)],
                            "ic_all": round(float(j["ic"].mean()), 4)}
    print(y, json.dumps(out["years"][str(y)]), flush=True)

alld = sorted(set(dates))
every5 = set(alld[::5])
S = D[dates.isin(every5)].copy()
S["prior"] = [float(prior.get(y, pd.Series(dtype=float)).get(s, 0.0)) if y in prior else np.nan for y, s in zip(S["yr"], S["tick"])]
S = S[S["prior"].notna()]
for lam in (0.0, 0.25, 0.5, 1.0):
    S["b"] = S["pct"] + lam * S["prior"]
    top = S.groupby(level="date").apply(lambda x: x.nlargest(10, "b")["n5"].mean() - x["n5"].mean() if len(x) > 20 else np.nan).dropna() * 100
    out["use"][f"lean_{lam}"] = {"top10_minus_avg_pct": round(float(top.mean()), 3),
                                 "years": {str(y): round(float(top[top.index.year == y].mean()), 3) for y in sorted(set(top.index.year))}}
S["b"] = S["pct"].where(S["prior"] >= 0, -1)
top = S.groupby(level="date").apply(lambda x: x.nlargest(10, "b")["n5"].mean() - x["n5"].mean() if len(x) > 20 else np.nan).dropna() * 100
out["use"]["drop_negative_prior"] = {"top10_minus_avg_pct": round(float(top.mean()), 3),
                                     "years": {str(y): round(float(top[top.index.year == y].mean()), 3) for y in sorted(set(top.index.year))}}
base = out["use"]["lean_0.0"]["years"]
for r in out["use"].values():
    r["better_years"] = sum(1 for y in r["years"] if r["years"][y] > base.get(y, 9))
    r["worse_years"] = sum(1 for y in r["years"] if r["years"][y] < base.get(y, -9))

# the per-stock record the page can show: every judged year pooled (and the last two years alone)
last2 = [y for y in years if y >= years[-1] - 1]
rec = {}
for s, g in D.groupby("tick"):
    r = {"n": int(len(g)), "hit": round(float(g["hit"].mean()), 3), "ic": round(_ic(g), 3) if len(g) >= 40 else None}
    g2 = g[g["yr"].isin(last2)]
    if len(g2) >= 40:
        r["hit2"] = round(float(g2["hit"].mean()), 3)
        r["ic2"] = round(_ic(g2), 3)
    rec[s] = r
out["record"] = rec
save("stock_skill.json", out)
print(json.dumps({k: (v["top10_minus_avg_pct"], v["better_years"], v["worse_years"]) for k, v in out["use"].items()}))

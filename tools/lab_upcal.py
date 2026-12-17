"""«يطلع X من 10» in a weak market (17 Dec 2026). Live, over the first 4 judged nights (213 stocks, a falling market),
the 1-session chance said 43.7% and 31.0% really rose. On 2019-2026 years it never saw it was calibrated
(said 33-46%, real 36-47%). Question: is the live gap a market-state effect the chance ignores, and does a
fixed adjustment for the market's state make the chance truer on years it never saw?

Pre-registered (decided before looking at any result; 2 trials, added to the multiple-testing count):
  A  live:  chance per place in the night's ranking, fitted on the 3 judged years before (exactly the live map)
  B  ma50:  A shifted in log-odds by how much more/less often stocks rose on nights when the equal-weight market
            was below (or above) its 50-session average, against all nights, on the same 3 prior years
  C  r5:    the same with the market's last-5-session move in 3 bands (cut points from the prior years)
Judged per year on the 1-session horizon: Brier score, calibration error (10 bins, |said-real| weighted), and the
calibration on weak-market nights only (market below its 50-session average). A variant is adopted only if it is
better than A on Brier overall AND in at least 6 of the 8 years, and its weak-night gap is smaller.
Writes lab_out/upcal.json. Display only: it never changes a trading rule.
"""
import json
import time

import numpy as np
import pandas as pd

from lab_common import frames, save
from engine import costs, forecast, nextday

t0 = time.time()
fr, notes = frames(fresh=False)
X = nextday.features(fr)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
keep = {}
forecast.study(fr, fee, X, kinds=("gbm",), keep=keep)
Xt = forecast.add_targets(X, fr)
print("study done", round(time.time() - t0), "s", flush=True)

# market state known at the close of each night
C = pd.DataFrame({s: f["Close"] for s, f in fr.items()}).sort_index()
r1 = C.pct_change(fill_method=None).clip(-0.2, 0.2)
eq = (1 + r1.mean(axis=1).fillna(0)).cumprod()
st = pd.DataFrame({"ma50": (eq / eq.rolling(50, min_periods=40).mean() - 1), "r5": eq / eq.shift(5) - 1})


def lg(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def sig(x):
    return 1 / (1 + np.exp(-x))


def cal_err(p, y, bins=10):
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    d = pd.DataFrame({"p": p, "y": y, "q": q}).groupby("q").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    return float((abs(d.p - d.y) * d.n).sum() / d.n.sum())


h = 1
rc = forecast._ret_col(h)
oos = keep[(h, "gbm")]
df = oos[["pct"]].join(Xt[[rc]], how="left").dropna()
dates = df.index.get_level_values("date")
df["ma50"] = st["ma50"].reindex(dates).to_numpy()
df["r5"] = st["r5"].reindex(dates).to_numpy()
df = df.dropna()
dates = df.index.get_level_values("date")
df["y"] = (df[rc] > 0).astype(float)
yrs = sorted(set(dates.year))
res = {k: {} for k in "ABC"}
pool = {k: {"p": [], "y": [], "weak": []} for k in "ABC"}
for yr in yrs:
    pm = (dates.year >= yr - forecast.EDGE_YEARS) & (dates.year < yr)
    if pm.sum() < 2000:
        continue
    prior, te = df[pm], df[dates.year == yr]
    ed = forecast.fit_edge(prior[["pct", rc]], rc)
    if not ed or not ed.get("u"):
        continue
    pA = forecast.edge_up(ed, te["pct"].to_numpy())
    b_all = prior["y"].mean()
    # B: below / above the 50-session average
    wk_p = prior["ma50"] < 0
    shiftB = np.where(te["ma50"] < 0, lg(prior.loc[wk_p, "y"].mean()) - lg(b_all), lg(prior.loc[~wk_p, "y"].mean()) - lg(b_all))
    pB = sig(lg(pA) + shiftB)
    # C: last-5-session move in 3 bands
    c1, c2 = np.quantile(prior["r5"], [1 / 3, 2 / 3])
    band = lambda v: np.digitize(v, [c1, c2])   # noqa: E731
    pb, tb = band(prior["r5"].to_numpy()), band(te["r5"].to_numpy())
    sh = {k: lg(prior["y"].to_numpy()[pb == k].mean()) - lg(b_all) for k in range(3)}
    pC = sig(lg(pA) + np.vectorize(sh.get)(tb))
    y = te["y"].to_numpy()
    weak = (te["ma50"] < 0).to_numpy()
    for k, p in (("A", pA), ("B", pB), ("C", pC)):
        res[k][str(yr)] = {"brier": round(float(((p - y) ** 2).mean()), 5), "cal": round(cal_err(p, y) * 100, 2),
                           "weak_said": round(float(p[weak].mean()) * 100, 1) if weak.any() else None,
                           "weak_real": round(float(y[weak].mean()) * 100, 1) if weak.any() else None,
                           "n": int(len(y))}
        pool[k]["p"].append(p)
        pool[k]["y"].append(y)
        pool[k]["weak"].append(weak)

summary = {}
for k in "ABC":
    p, y, w = (np.concatenate(pool[k][x]) for x in ("p", "y", "weak"))
    summary[k] = {"brier": round(float(((p - y) ** 2).mean()), 5), "cal": round(cal_err(p, y) * 100, 2),
                  "weak_said": round(float(p[w].mean()) * 100, 1), "weak_real": round(float(y[w].mean()) * 100, 1),
                  "strong_said": round(float(p[~w].mean()) * 100, 1), "strong_real": round(float(y[~w].mean()) * 100, 1),
                  "n": int(len(y)), "weak_n": int(w.sum())}
verdict = {}
for k in "BC":
    better = sum(res[k][yy]["brier"] < res["A"][yy]["brier"] for yy in res["A"])
    gapA = abs(summary["A"]["weak_said"] - summary["A"]["weak_real"])
    gapK = abs(summary[k]["weak_said"] - summary[k]["weak_real"])
    verdict[k] = {"years_better": f"{better}/{len(res['A'])}", "brier_better": summary[k]["brier"] < summary["A"]["brier"],
                  "weak_gap_before": round(gapA, 1), "weak_gap_after": round(gapK, 1),
                  "adopt": bool(summary[k]["brier"] < summary["A"]["brier"] and better >= 6 and gapK < gapA)}
out = {"notes": notes, "years": res, "summary": summary, "verdict": verdict, "secs": round(time.time() - t0)}
save("upcal.json", out)
print(json.dumps({"summary": summary, "verdict": verdict}, ensure_ascii=False, indent=1))

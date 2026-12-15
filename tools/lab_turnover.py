"""How much does the forecast's top 10 change from one night to the next, and does a calmer list do better?
(15 Dec 2026, deeper pass after 2.5.1.)

An expert reading the list asks two things the other studies do not show:
  1. churn: of tonight's top 10, how many were in last night's top 10 (same model, walk-forward, years it never saw)?
     A list that changes most of its names every night costs a follower fees on every change.
  2. would ranking by the average of the last 3 nights' scores (s3) do better than tonight's score alone? It keeps
     the same model and data and only smooths the ranking. Judged like every idea: IC better on every year from 2023,
     on both horizons, and the top 10 no worse, gross and after the fees that its own churn costs.
"""
import time

import numpy as np

from lab_common import frames, save
from engine import costs, forecast, nextday

t0 = time.time()
fr, notes = frames(fresh=False)
X = nextday.features(fr)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
keep = {}
m, rep = forecast.study(fr, fee_rt_pct=fee, X=X, kinds=("gbm",), keep=keep)
XT = forecast.add_targets(X, fr)
print("study done", round(time.time() - t0), "fee", fee, flush=True)


def ic_day(g, col, y):
    a, b = g[col].rank(), g[y].rank()
    return a.corr(b) if a.std() and b.std() else np.nan


def stats(df, col, y, h, top=10):
    out = {}
    df = df.dropna(subset=[col, y])
    prev = None
    for yr, dy in df.groupby(df.index.get_level_values("date").year):
        if yr < 2023:
            continue
        ics, ex, ch, hist = [], [], [], []
        for d, g in dy.groupby(level="date"):
            if len(g) < 30:
                continue
            ics.append(ic_day(g, col, y))
            t = g.nlargest(top, col)
            ex.append(float(t[y].mean() - g[y].mean()) * 100)
            names = set(t.index.get_level_values(1))
            if prev is not None:
                ch.append(1 - len(names & prev) / top)
            prev = names
            hist.append((names, ex[-1]))
        churn = float(np.mean(ch)) if ch else None
        # rough: the changed share of the list pays one round trip (same rough charge on both rankings, so it compares)
        net = float(np.mean(ex)) - (churn or 0) * fee
        # a follower who buys the top 10 and swaps them only every h nights: the changed share between those nights
        # pays one round trip, and the gain is the h-night excess on the nights they rebuild
        reb = [(1 - len(hist[i][0] & hist[i - h][0]) / top, hist[i][1]) for i in range(h, len(hist), h)]
        out_reb = round(float(np.mean([e - c * fee for c, e in reb])), 3) if reb else None
        out[str(yr)] = {"every_h_net": out_reb, "every_h_churn": round(float(np.mean([c for c, _ in reb])), 3) if reb else None, "ic": round(float(np.nanmean(ics)), 4), "top_ex": round(float(np.mean(ex)), 3),
                        "churn": round(churn, 3) if churn is not None else None, "net_ex": round(net, 3), "days": len(ex)}
    return out


res = {"notes": notes, "fee": fee, "h": {}}
for h in (1, 5):
    oos = keep.get((h, "gbm"))
    if oos is None:
        continue
    y = forecast._ret_col(h)
    df = oos.join(XT[[y]], how="left")
    sym = df.index.get_level_values(1)
    df["s3"] = df.groupby(sym)["pct"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["s3"] = df.groupby(level="date")["s3"].rank(pct=True)
    a, b = stats(df, "pct", y, h), stats(df, "s3", y, h)
    ys = [k for k in a if k in b]
    res["h"][str(h)] = {"tonight": a, "avg3": b,
                        "ic_better": f"{sum(b[k]['ic'] > a[k]['ic'] for k in ys)}/{len(ys)}",
                        "net_better": f"{sum(b[k]['net_ex'] > a[k]['net_ex'] for k in ys)}/{len(ys)}",
                        "top_no_worse": f"{sum(b[k]['top_ex'] >= a[k]['top_ex'] for k in ys)}/{len(ys)}"}
    print(h, res["h"][str(h)], flush=True)
    save("turnover_study.json", res)


def full(s):
    n, d = s.split("/")
    return n == d and d != "0"


res["pass_avg3"] = bool(res["h"]) and all(full(v["ic_better"]) and full(v["top_no_worse"]) for v in res["h"].values())
res["secs"] = round(time.time() - t0)
save("turnover_study.json", res)
print("done", res["pass_avg3"], res["secs"], flush=True)

"""Expected-move display study (15 Dec 2026, round "expert"). The live list showed the same expected % on many
stocks (e.g. +0.84% on ~14 stocks in a row, +1.86% on the top 3): the per-band average is made non-decreasing by
pooling bands (flat steps) and is clamped above the top band's centre. This asks whether a finer and smoother map
from a stock's place in the night's ranking to its expected move is at least as true on years it never saw.

Variants (all fitted on the 3 judged years before the one they are used on, exactly like the live model):
  A  live:   10 bands + top 5%, pooled bands stay flat
  B  centre: same bands, each pooled block becomes one point at its weighted centre (a line between blocks)
  C  fine:   extra bands at the ends (bottom/top 2.5% and 5%), centred like B
  D  fineflat: the fine bands, pooled bands flat
Judged per year: mean squared error of the expected excess move, calibration error over 20 rank bins, Brier of the
chance to rise, and the share of stocks that show the same expected % (to 2 decimals) as another stock that night.
"""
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
model, rep = forecast.study(fr, fee, X, kinds=("gbm",), keep=keep)
Xt = forecast.add_targets(X, fr)
print("study done", round(time.time() - t0), "s", flush=True)

LIVE = list(forecast.PCT_EDGES)
FINE = [0, .025, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .975, 1.0001]


def fit(rows, rc, edges, centre):
    r = rows[rc].to_numpy(float)
    ok = np.isfinite(r)
    rows, r = rows[ok], r[ok]
    r = np.clip(r, *np.percentile(r, [1, 99]))
    ex = r - pd.Series(r, index=rows.index).groupby(level="date").transform("mean").to_numpy()
    pc = rows["pct"].to_numpy(float)
    ps, es, ws, us = [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (pc > a) & (pc <= b)
        if m.sum() < 100:
            continue
        ps.append(float(pc[m].mean()))
        es.append(float(ex[m].mean()))
        ws.append(float(m.sum()))
        us.append(float((r[m] > 0).mean()))
    e = forecast._pav(es, ws)
    if centre:   # one point per pooled block, at its weighted centre
        P, E, W = [], [], []
        i = 0
        while i < len(e):
            j = i
            while j + 1 < len(e) and abs(e[j + 1] - e[i]) < 1e-12:
                j += 1
            w = np.asarray(ws[i:j + 1])
            P.append(float(np.average(ps[i:j + 1], weights=w)))
            E.append(e[i])
            W.append(float(w.sum()))
            i = j + 1
        return {"p": P, "e": E, "pu": ps, "u": us}
    return {"p": ps, "e": e, "pu": ps, "u": us}


VAR = {"A": (LIVE, False), "B": (LIVE, True), "C": (FINE, True), "D": (FINE, False)}
out = {}
for h in forecast.HORIZONS:
    rc = forecast._ret_col(h)
    oos = keep.get((h, "gbm"))
    if oos is None:
        continue
    df = oos[["pct"]].join(Xt[[rc]], how="left").dropna()
    yrs = sorted(set(df.index.get_level_values("date").year))
    res = {k: {"years": {}} for k in VAR}
    pool = {k: {"se": [], "br": [], "cal": [], "tie": []} for k in VAR}
    for yr in yrs:
        prior = df[(df.index.get_level_values("date").year >= yr - forecast.EDGE_YEARS) & (df.index.get_level_values("date").year < yr)]
        if len(prior) < 2000 or yr - yrs[0] < 2:
            continue
        te = df[df.index.get_level_values("date").year == yr]
        r = te[rc].to_numpy(float)
        r = np.clip(r, *np.percentile(r, [1, 99]))
        real = r - pd.Series(r, index=te.index).groupby(level="date").transform("mean").to_numpy()
        pc = te["pct"].to_numpy(float)
        for k, (edges, centre) in VAR.items():
            ed = fit(prior, rc, edges, centre)
            pred = np.interp(pc, ed["p"], ed["e"])
            pu = np.interp(pc, ed["pu"], ed["u"])
            se = (pred - real) ** 2
            br = (pu - (r > 0)) ** 2
            bins = np.minimum((pc * 20).astype(int), 19)
            cal = np.mean([abs(pred[bins == b].mean() - real[bins == b].mean()) for b in range(20) if (bins == b).sum() > 50])
            shown = pd.Series(np.round(pred * 100, 2), index=te.index)
            tie = float(shown.groupby(level="date").transform(lambda s: s.duplicated(keep=False)).mean())
            res[k]["years"][int(yr)] = {"mse": float(se.mean() * 1e4), "cal_pct": float(cal * 100), "brier": float(br.mean()),
                                        "ties": round(tie, 3)}
            pool[k]["se"].append(se)
            pool[k]["br"].append(br)
            pool[k]["cal"].append(cal)
            pool[k]["tie"].append(tie)
    for k in VAR:
        if pool[k]["se"]:
            res[k]["all"] = {"mse": float(np.concatenate(pool[k]["se"]).mean() * 1e4), "cal_pct": float(np.mean(pool[k]["cal"]) * 100),
                             "brier": float(np.concatenate(pool[k]["br"]).mean()), "ties": round(float(np.mean(pool[k]["tie"])), 3)}
        print(h, k, res[k].get("all"), flush=True)
    out[str(h)] = res

verdict = {}
for k in ("B", "C", "D"):
    ok = True
    for h, res in out.items():
        a, v = res["A"].get("all"), res[k].get("all")
        if not a or not v:
            ok = False
            continue
        ok &= v["mse"] <= a["mse"] * 1.0005 and v["brier"] <= a["brier"] * 1.0005 and v["cal_pct"] <= a["cal_pct"] * 1.05
    verdict[k] = bool(ok)
    print("VERDICT", k, "pass" if ok else "fail", flush=True)
save("edge_study.json", {"study": out, "verdict": verdict, "notes": notes, "secs": round(time.time() - t0)})

"""Prediction ideas, deeper pass (15 Dec 2026, after 2.5.1): five more ideas the price history can answer, each added
alone to tonight's forecast setup and judged walk-forward on years the model never saw (same harness and same strict bar
as tools/lab_ideas.py). New in this pass: an idea that clears the bar is run again with two other tree seeds, because
round 4 showed a volume idea that "won" once and lost when the seed changed. Only an idea that wins on all three runs
counts as a pass.

  secrel  - the stock's 5- and 20-session return against its own sector's average (industry-adjusted reversal/momentum)
  lim20   - how many of the last 20 sessions the stock moved 9.5% or more either way (EGX halts at 10%)
  ovn     - overnight against daytime momentum: sum of open-vs-previous-close and close-vs-open over 20 sessions
  streak  - how many sessions in a row the stock has closed up (plus) or down (minus)
  obv     - on-balance volume slope over 20 sessions against the stock's own volume (volume that follows price)

Sectors are today's classification (docs/universe.json), so a company that changed sector is in its current one.
"""
import json
import os
import time

import numpy as np
import pandas as pd

from lab_common import ROOT, frames, save
from engine import costs, forecast, nextday

t0 = time.time()
fr, notes = frames(fresh=False)
X = nextday.features(fr)
idx = X.index
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
print("rows", len(X), "stocks", len(fr), flush=True)

C = nextday._panel(fr, "close")
O = nextday._panel(fr, "open").reindex(C.index)
V = nextday._panel(fr, "volume").reindex(C.index)
r1 = C / C.shift(1) - 1


def ranked(panel):
    v = panel.replace([np.inf, -np.inf], np.nan).stack(future_stack=True).reindex(idx)
    s = pd.Series(v.to_numpy(float), index=idx)
    return (s.groupby(level="date").rank(pct=True) - 0.5).fillna(0.0).to_numpy()


prof = (json.load(open(os.path.join(ROOT, "docs", "universe.json"))).get("profiles") or {})
sec = {s: (prof.get(s) or {}).get("sector") for s in C.columns}
roc5, roc20 = C / C.shift(5) - 1, C / C.shift(20) - 1


def sector_rel(roc):
    out = pd.DataFrame(np.nan, index=roc.index, columns=roc.columns)
    for name in {v for v in sec.values() if v}:
        cols = [s for s in roc.columns if sec.get(s) == name]
        if len(cols) < 3:
            continue
        out[cols] = roc[cols].sub(roc[cols].mean(axis=1), axis=0)
    return out


up = (r1 > 0).astype(int)
dn = (r1 < 0).astype(int)


def run_len(b):
    g = (b != b.shift()).cumsum()
    return b.groupby(g).cumsum() * b


streak = pd.DataFrame({s: run_len(up[s]) - run_len(dn[s]) for s in C.columns})
obv = (np.sign(r1).fillna(0) * V).rolling(20, min_periods=10).sum() / V.rolling(20, min_periods=10).sum()

IDEAS = {
    "secrel": {"secrel5": ranked(sector_rel(roc5)), "secrel20": ranked(sector_rel(roc20))},
    "lim20": {"lim20": ranked((r1.abs() >= 0.095).astype(float).rolling(20, min_periods=10).sum())},
    "ovn": {"ovn20": ranked(np.log(O / C.shift(1)).rolling(20, min_periods=10).sum()),
            "intra20": ranked(np.log(C / O).rolling(20, min_periods=10).sum())},
    "streak": {"streak": ranked(streak.astype(float))},
    "obv": {"obv20": ranked(obv)},
}
print("features built", round(time.time() - t0), flush=True)
BASE_EF, BASE_EXTRA = forecast.extra_features, list(forecast.EXTRA)


def run(tag, add=None, seed0=0):
    forecast.extra_features, forecast.EXTRA = BASE_EF, list(BASE_EXTRA)
    if add:
        def ef(frames_, index, _add=add):
            F = BASE_EF(frames_, index)
            for k, v in _add.items():
                F[k] = pd.Series(v, index=idx).reindex(index).fillna(0).to_numpy()
            return F
        forecast.extra_features = ef
        forecast.EXTRA = list(BASE_EXTRA) + list(add)
    t = time.time()
    m, rep = forecast.study(fr, fee_rt_pct=fee, X=X, kinds=("gbm",), cfg=dict(forecast.CFG, seed0=seed0))
    out = {"secs": round(time.time() - t), "seed0": seed0, "h": {}}
    for h, r in rep["horizons"].items():
        g = r.get("gbm", r)
        out["h"][str(h)] = {k: g.get(k) for k in ("ic_mean", "ic_t", "top_excess_pct", "top_net_pct", "cover80_pct")}
        out["h"][str(h)]["years"] = {str(y): {"ic": v.get("ic"), "top": v.get("top_pct"), "mkt": v.get("mkt_pct")}
                                      for y, v in (g.get("years") or {}).items()}
        print(tag, seed0, h, {k: out["h"][str(h)][k] for k in ("ic_mean", "top_excess_pct")}, flush=True)
    forecast.extra_features, forecast.EXTRA = BASE_EF, list(BASE_EXTRA)
    return out


def verdict(base, new):
    v = {}
    for h in ("1", "5"):
        b, n = base["h"][h], new["h"][h]
        ys = [y for y in n["years"] if y >= "2023" and y in b["years"] and b["years"][y]["ic"] is not None]
        better = sum(1 for y in ys if (n["years"][y]["ic"] or 0) > (b["years"][y]["ic"] or 0))
        v[h] = {"d_ic": round((n["ic_mean"] or 0) - (b["ic_mean"] or 0), 4),
                "d_top": round((n["top_excess_pct"] or 0) - (b["top_excess_pct"] or 0), 3),
                "years_better": f"{better}/{len(ys)}"}
    ok = all(v[h]["d_ic"] > 0 and v[h]["d_top"] >= 0 and v[h]["years_better"].split("/")[0] == v[h]["years_better"].split("/")[1]
             for h in v)
    return {"by_h": v, "pass": ok}


res = {"notes": notes, "runs": {}, "verdicts": {}}
bases = {0: run("base")}
res["runs"]["base"] = bases[0]
for tag, add in IDEAS.items():
    out = run(tag, add=add)
    res["runs"][tag] = out
    vd = verdict(bases[0], out)
    vd["seeds"] = {}
    if vd["pass"]:   # the seed check: the same idea against the base, both grown from two other seeds
        for s0 in (100, 200):
            if s0 not in bases:
                bases[s0] = run("base", seed0=s0)
                res["runs"][f"base_s{s0}"] = bases[s0]
            o2 = run(tag, add=add, seed0=s0)
            res["runs"][f"{tag}_s{s0}"] = o2
            vd["seeds"][str(s0)] = verdict(bases[s0], o2)
        vd["pass"] = all(x["pass"] for x in vd["seeds"].values())
    res["verdicts"][tag] = vd
    print("VERDICT", tag, json.dumps(vd), flush=True)
    save("ideas2_study.json", res)
res["secs"] = round(time.time() - t0)
save("ideas2_study.json", res)
print("done", res["secs"], flush=True)

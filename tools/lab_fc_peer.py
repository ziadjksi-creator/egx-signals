"""2.45 study: do a stock's closest peers lead it? Peers are picked from the price history alone (no sector labels):
every 21 sessions, each stock's 10 most correlated stocks over the trailing 120 sessions (correlation above 0.2, using
only days already past). New measures, each a ranking among the day's stocks: the peers' 1-day and 5-day move
(correlation-weighted), and the gap between that and the stock's own move ("its peers rose, it did not yet").
Baseline = the live setup (CFG). Judged walk-forward on years the model never trained on, both horizons, year by year.
Taken only if it holds up year by year (sector-label measures failed this test in 2.31)."""
import json
import time

import numpy as np
import pandas as pd

from lab_common import frames, save
from engine import costs, forecast, nextday

fr, notes = frames(fresh=False)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
NEW = ["peer_r1", "peer_r5", "peer_gap1", "peer_gap5"]
STEP, WIN, TOPK = 21, 120, 10
orig = forecast.extra_features


def peer_moves(C):
    r1 = (C / C.shift(1) - 1).clip(-0.2, 0.2)
    A = r1.to_numpy(float)
    P1 = np.full(A.shape, np.nan)
    n = A.shape[0]
    for s0 in range(WIN, n, STEP):
        W = pd.DataFrame(A[s0 - WIN:s0]).corr(min_periods=60).to_numpy().copy()
        np.fill_diagonal(W, np.nan)
        W = np.where(W > 0.2, W, np.nan)
        keepm = np.zeros_like(W)
        for j in range(W.shape[0]):
            row = W[j]
            ok = np.where(~np.isnan(row))[0]
            if len(ok) >= 3:
                top = ok[np.argsort(row[ok])[-TOPK:]]
                keepm[j, top] = row[top]
        seg = A[s0:s0 + STEP]
        X = np.nan_to_num(seg)
        M = (~np.isnan(seg)).astype(float)
        num = X @ keepm.T
        den = M @ keepm.T
        with np.errstate(invalid="ignore", divide="ignore"):
            P1[s0:s0 + STEP] = np.where(den > 0, num / den, np.nan)
    P1 = pd.DataFrame(P1, index=C.index, columns=C.columns)
    P5 = P1.rolling(5, min_periods=3).sum()
    return r1, P1, P5


def ext(frames_, index):
    F = orig(frames_, index)
    C = nextday._panel(frames_, "close")
    r1, P1, P5 = peer_moves(C)
    r5 = r1.rolling(5, min_periods=3).sum()
    raw = {"peer_r1": P1, "peer_r5": P5, "peer_gap1": P1 - r1, "peer_gap5": P5 - r5}
    add = {}
    for k, v in raw.items():
        add[k] = v.replace([np.inf, -np.inf], np.nan).stack(future_stack=True).reindex(index).to_numpy(float)
    A = pd.DataFrame(add, index=index)
    A = (A.groupby(level="date").rank(pct=True) - 0.5).fillna(0.0)
    return pd.concat([F, A], axis=1)


def summ(rep):
    out = {}
    for h, r in rep["horizons"].items():
        g = r.get("gbm") or {}
        out[h] = {k: g.get(k) for k in ("ic_mean", "ic_t", "top_excess_pct", "top_excess_t", "top_net_pct", "cover80_pct", "dir_hit_pct")}
        out[h]["years"] = {y: (v.get("ic"), v.get("top_pct"), v.get("mkt_pct")) for y, v in (g.get("years") or {}).items()}
    return out


X0 = nextday.features(fr)
res = {"notes": notes, "fee_rt_pct": fee, "new": NEW}
t = time.time()
_, rb = forecast.study(fr, fee_rt_pct=fee, X=X0, kinds=("gbm",))
res["base"] = summ(rb)
res["base_secs"] = round(time.time() - t)
print("base", json.dumps(res["base"])[:1500], flush=True)
forecast.extra_features = ext
forecast.EXTRA = list(forecast.EXTRA) + NEW
t = time.time()
_, rs = forecast.study(fr, fee_rt_pct=fee, X=X0, kinds=("gbm",))
res["peer"] = summ(rs)
res["peer_secs"] = round(time.time() - t)
print("peer", json.dumps(res["peer"])[:1500], flush=True)
for h in res["base"]:
    b, s = res["base"][h]["years"], res["peer"][h]["years"]
    res.setdefault("by_year", {})[h] = {y: {"ic": [b[y][0], s[y][0]], "top_minus_mkt": [round((b[y][1] or 0) - (b[y][2] or 0), 3),
                                                                                          round((s[y][1] or 0) - (s[y][2] or 0), 3)]}
                                        for y in b if y in s}
save("fc_peer.json", res)
print(json.dumps(res.get("by_year"), indent=0)[:3000])

"""2.45 study: can the app forecast a whole month (the next 20 sessions) with real skill, as its own number beside the
5-session one? Same learner and setup as the 5-session model (CFG by_h[5]), target = the stock's place in the day's
ranking of 20-session moves, walk-forward 2019-2026 on years never trained on (training stops 20+5 sessions before each
judged year). Judged by the ranking's strength (IC, t-stat on every 20th day) and the top 10's 20-session margin over the
average stock on non-overlapping months, year by year, against the simple yardstick of last year's 20-session move
(momentum) ranked the same way. Shipped only if it is positive in most years and beats the yardstick."""
import json
import math

import numpy as np

from lab_common import frames, save
from engine import costs, forecast, nextday

fr, notes = frames(fresh=False)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
_add = forecast.add_targets


def add20(X, frames_):
    X = _add(X, frames_)
    C = nextday._panel(frames_, "close")
    n20 = (C.shift(-20) / C - 1).stack(future_stack=True).reindex(X.index)
    X["n20"] = n20
    X["z20"] = (X["n20"] / (X["sig"] * math.sqrt(20))).clip(-forecast.ZCLIP, forecast.ZCLIP)
    X["k20"] = X["n20"].groupby(level="date").rank(pct=True) - 0.5
    mom = (C / C.shift(20) - 1).stack(future_stack=True).reindex(X.index)
    X["mom20"] = mom
    return X


forecast.add_targets = add20
forecast._ret_col = lambda h: {1: "nxt", 5: "n5", 20: "n20"}[h]
forecast.HORIZONS = (1, 5, 20)
forecast.CFG["by_h"][20] = dict(forecast.CFG["by_h"][5])
X0 = nextday.features(fr)
keep = {}
_, rep = forecast.study(fr, fee_rt_pct=fee, X=X0, kinds=("gbm",), keep=keep)
X = add20(X0, fr)
out = {"notes": notes, "fee_rt_pct": fee}
g20 = (rep["horizons"].get("20") or {}).get("gbm") or {}
out["study20"] = {k: g20.get(k) for k in ("ic_mean", "ic_t", "top_excess_pct", "top_excess_t", "top_net_pct", "cover80_pct", "dir_hit_pct")}
out["study20"]["years"] = {y: (v.get("ic"), v.get("top_pct"), v.get("mkt_pct")) for y, v in (g20.get("years") or {}).items()}
D = keep[(20, "gbm")][["score"]].join(X[["n20", "mom20"]], how="inner").dropna()
days = sorted(set(D.index.get_level_values("date")))
every20 = set(days[::20])
S = D[D.index.get_level_values("date").isin(every20)]
res = {}
for name, col in (("model", "score"), ("momentum", "mom20"), ("reversal", None)):
    def ic_f(x, c=col):
        s = x[c] if c else -x["mom20"]
        return np.corrcoef(s.rank(), x["n20"].rank())[0, 1] if len(x) > 20 else np.nan

    def top_f(x, c=col):
        s = x[c] if c else -x["mom20"]
        return x.loc[s.nlargest(10).index, "n20"].mean() - x["n20"].mean() if len(x) > 20 else np.nan
    ic = S.groupby(level="date").apply(ic_f).dropna()
    top = S.groupby(level="date").apply(top_f).dropna() * 100
    res[name] = {"ic": round(float(ic.mean()), 4), "top10_minus_avg_pct": round(float(top.mean()), 3),
                 "years": {str(y): [round(float(ic[ic.index.year == y].mean()), 4), round(float(top[top.index.year == y].mean()), 3)]
                           for y in sorted(set(ic.index.year))}}
    res[name]["positive_years_top"] = sum(1 for v in res[name]["years"].values() if v[1] > 0)
    print(name, json.dumps(res[name]), flush=True)
out["monthly"] = res
save("fc_h20.json", out)
print(json.dumps(out["study20"])[:1500])

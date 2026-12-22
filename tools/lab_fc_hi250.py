"""2.45 study: closeness to the one-year high as a forecast measure. tools/lab_screen_hist.py found that stocks within 5%
of their 250-session high beat the average stock over the next 5 sessions in 10 of 10 years (+0.49%, before costs). The
model already sees distance from the one-year low (d_lo250) and one-year return, not distance from the high. New measures,
each a ranking among the day's stocks: d_hi250 (close / highest high of 250 sessions - 1) and d_hi60 (same over 60).
Baseline = the live setup (CFG). Walk-forward on years never trained on, both horizons, year by year; taken only if the
top 10 improves in most years, not only the ranking strength."""
import json
import time

import numpy as np
import pandas as pd

from lab_common import frames, save
from engine import costs, forecast, nextday

fr, notes = frames(fresh=False)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
NEW = ["d_hi250", "d_hi60"]
orig = forecast.extra_features


def ext(frames_, index):
    F = orig(frames_, index)
    C = nextday._panel(frames_, "close")
    H = nextday._panel(frames_, "high").reindex(C.index)
    raw = {"d_hi250": C / H.rolling(250, min_periods=120).max() - 1, "d_hi60": C / H.rolling(60, min_periods=30).max() - 1}
    add = {k: v.replace([np.inf, -np.inf], np.nan).stack(future_stack=True).reindex(index).to_numpy(float) for k, v in raw.items()}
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
res["new"] = summ(rs)
res["new_secs"] = round(time.time() - t)
print("new", json.dumps(res["new"])[:1500], flush=True)
for h in res["base"]:
    b, s = res["base"][h]["years"], res["new"][h]["years"]
    res.setdefault("by_year", {})[h] = {y: {"ic": [b[y][0], s[y][0]], "top_minus_mkt": [round((b[y][1] or 0) - (b[y][2] or 0), 3),
                                                                                          round((s[y][1] or 0) - (s[y][2] or 0), 3)]}
                                        for y in b if y in s}
save("fc_hi250.json", res)
print(json.dumps(res.get("by_year"), indent=0)[:3000])

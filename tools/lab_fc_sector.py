"""2.31 study: do sector-relative measures help the forecast? Five new measures per stock and day, each a ranking:
the sector's 5- and 20-day move, the stock's move against its sector over 5 and 20 days, and the share of the sector
that rose over 5 days. Baseline = the live setup (CFG). Both judged walk-forward on years the model never trained on,
boosted trees only, both horizons. A change is taken only if it holds up year by year."""
import json
import os
import time

import numpy as np
import pandas as pd

from lab_common import ROOT, frames, save
from engine import costs, forecast, nextday

fr, notes = frames(fresh=False)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
P = json.load(open(os.path.join(ROOT, "docs", "universe.json"), encoding="utf-8")).get("profiles", {})
SEC = {s: (P.get(s) or {}).get("sector") or "other" for s in fr}
NEW = ["sec_r5", "sec_r20", "rel_sec5", "rel_sec20", "sec_up5"]
orig = forecast.extra_features


def ext(frames_, index):
    F = orig(frames_, index)
    C = nextday._panel(frames_, "close")
    r5, r20 = C / C.shift(5) - 1, C / C.shift(20) - 1
    groups = pd.Series({s: SEC.get(s, "other") for s in C.columns})
    raw = {}
    s5 = r5.T.groupby(groups).transform("mean").T
    s20 = r20.T.groupby(groups).transform("mean").T
    up = (r5 > 0).astype(float).where(r5.notna()).T.groupby(groups).transform("mean").T
    raw = {"sec_r5": s5, "sec_r20": s20, "rel_sec5": r5 - s5, "rel_sec20": r20 - s20, "sec_up5": up}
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
res["sector"] = summ(rs)
res["sector_secs"] = round(time.time() - t)
print("sector", json.dumps(res["sector"])[:1500], flush=True)
for h in res["base"]:
    b, s = res["base"][h]["years"], res["sector"][h]["years"]
    res.setdefault("by_year", {})[h] = {y: {"ic": [b[y][0], s[y][0]], "top_minus_mkt": [round((b[y][1] or 0) - (b[y][2] or 0), 3),
                                                                                          round((s[y][1] or 0) - (s[y][2] or 0), 3)]}
                                        for y in b if y in s}
save("fc_sector.json", res)
print(json.dumps(res.get("by_year"), indent=0)[:3000])

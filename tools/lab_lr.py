"""Slower or faster learning for the next-day model (2.16 setup otherwise): learning rate 0.02 with 600 rounds, 0.05 with
250, and 0.03 with 400 rounds but 80% of the measures per split instead of 60%. Judged on unseen years 2019-2026 on the
server's own history: the ranking (IC), the top-10 margin and the daily list at 5,000 EGP. Changes nothing by itself."""
import json
import time

from lab_common import frames, save
from engine import costs, forecast, nextday

fr, notes = frames(fresh=False)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
X = nextday.features(fr)
forecast.HORIZONS = (1,)
base = json.loads(json.dumps(forecast.CFG))
base["by_h"] = {}
G = dict(base["gbm"])
V = {"lr02": {"learning_rate": 0.02, "max_iter": 600}, "lr05": {"learning_rate": 0.05, "max_iter": 250},
     "mf08": {"max_features": 0.8}}

out = {"notes": notes, "stocks": len(fr), "fee_rt_pct": fee}
for name, g in V.items():
    t = time.time()
    keep = {}
    m, rep = forecast.study(fr, fee_rt_pct=fee, X=X, kinds=("gbm",), keep=keep, cfg={**base, "gbm": {**G, **g}})
    r = rep["horizons"][1]["gbm"] if 1 in rep["horizons"] else rep["horizons"]["1"]["gbm"]
    d = forecast.day_by_capital(keep[(1, "gbm")]["score"], fr)["caps"]["5000"]
    res = {"secs": round(time.time() - t), "ic": r["ic_mean"], "top": r["top_excess_pct"],
           "years": {y: (x["ic"], x["top_pct"]) for y, x in r["years"].items()},
           "day5000": {"pos_years": d["pos_years"], "worst": d["all"]["worst_pct"], "per_day": d["all"]["per_day_pct"],
                       "years": {y: x["acct_pct"] for y, x in d["years"].items()}}}
    out[name] = res
    print(name, res, flush=True)
    save("lr.json", out)

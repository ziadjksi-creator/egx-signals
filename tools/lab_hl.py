"""How much should recent years weigh? The next-day model (2.16 setup) trained with recent sessions weighing more by a
half-life of 1, 1.5, 3 and 5 years (2.0 is in use), each judged on unseen years 2019-2026 on the server's own history:
the ranking (IC), the top-10 margin and the daily list at 5,000 EGP. Informs a decision; changes nothing by itself."""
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

out = {"notes": notes, "stocks": len(fr), "fee_rt_pct": fee}
for hl in (1.0, 1.5, 3.0, 5.0):
    t = time.time()
    keep = {}
    m, rep = forecast.study(fr, fee_rt_pct=fee, X=X, kinds=("gbm",), keep=keep, cfg={**base, "half_life": hl})
    r = rep["horizons"][1]["gbm"] if 1 in rep["horizons"] else rep["horizons"]["1"]["gbm"]
    d = forecast.day_by_capital(keep[(1, "gbm")]["score"], fr)["caps"]["5000"]
    res = {"secs": round(time.time() - t), "ic": r["ic_mean"], "top": r["top_excess_pct"],
           "years": {y: (x["ic"], x["top_pct"]) for y, x in r["years"].items()},
           "day5000": {"pos_years": d["pos_years"], "worst": d["all"]["worst_pct"], "per_day": d["all"]["per_day_pct"],
                       "years": {y: x["acct_pct"] for y, x in d["years"].items()}}}
    out[f"hl{hl}"] = res
    print(hl, res, flush=True)
    save("hl.json", out)

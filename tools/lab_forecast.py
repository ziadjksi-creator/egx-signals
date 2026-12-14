"""Forecast engine (engine/forecast.py) on the real 10-year history: with and without the order-flow features,
ridge vs boosted trees, tomorrow and 5 sessions. Everything out of sample, walk-forward by year."""
import time

from lab_common import frames, save
from engine import costs, forecast, nextday

fr, notes = frames(fresh=False)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
X = nextday.features(fr)
out = {"notes": notes, "stocks": len(fr), "fee_rt_pct": fee}
for flow in (False, True):
    t = time.time()
    m, rep = forecast.study(fr, fee_rt_pct=fee, X=X, flow=flow)
    rep["secs"] = round(time.time() - t)
    out["flow" if flow else "base"] = rep
    print("flow", flow, rep["secs"], {h: {k: (v["ic_mean"], v["ic_t"], v["cover80_pct"], v["top_excess_pct"], v["top_net_pct"])
                                          for k, v in r.items() if k != "chosen"} for h, r in rep["horizons"].items()}, flush=True)
    if flow:
        p = forecast.today(m, fr, rep, X=X)
        out["sample_today"] = p[:15]
save("forecast_study.json", out)

"""Would the daily list hold up if it only bought the more traded stocks? The page warns that part of the big years
comes from small stocks that are hard to buy at the open in size. The 2.16 next-day model, judged on unseen years
2019-2026 on the server's own history, with the daily list restricted to the top 70%, 50% and 30% of the night's
liquid stocks by 20-day traded value. Informs a decision; changes nothing by itself."""
import json

from lab_common import frames, save
from engine import costs, forecast, nextday

fr, notes = frames(fresh=False)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
X = nextday.features(fr)
forecast.HORIZONS = (1,)
base = json.loads(json.dumps(forecast.CFG))
base["by_h"] = {}
keep = {}
forecast.study(fr, fee_rt_pct=fee, X=X, kinds=("gbm",), keep=keep, cfg=base)
sc = keep[(1, "gbm")]["score"]
liq = X["liq"].reindex(sc.index)

out = {"notes": notes, "stocks": len(fr), "fee_rt_pct": fee}
for name, cut in (("all", None), ("top70", -0.2), ("top50", 0.0), ("top30", 0.2)):
    s = sc if cut is None else sc[liq > cut]
    r = forecast.day_by_capital(s, fr)["caps"]
    out[name] = {c: {"pos_years": v["pos_years"], "worst": v["all"]["worst_pct"], "per_day": v["all"]["per_day_pct"],
                     "years": {y: x["acct_pct"] for y, x in v["years"].items()}} for c, v in r.items() if c in ("5000", "100000")}
    print(name, out[name]["5000"], flush=True)
    save("liq.json", out)

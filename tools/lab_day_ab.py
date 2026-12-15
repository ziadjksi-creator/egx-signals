"""A/B on the real 10-year history (the server's own price cache): the next-day model setups of 2.10 (31 leaves,
800 rows a leaf, one model), 2.11 (63 / 400) and 2.16 (63 / 400, a team of 3), each judged on unseen years for the
ranking and for the daily list, with the opening-gap rule before 2.15 (9% for all) and after (90% of the band), and
with the market rule in use vs the breadth rule on trial. Informs a decision; changes nothing by itself."""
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
V = {"v210": {"bag": 1, "gbm": {**G, "max_leaf_nodes": 31, "min_samples_leaf": 800}},
     "v211": {"bag": 1, "gbm": {**G, "max_leaf_nodes": 63, "min_samples_leaf": 400}},
     "v216": {"bag": 3, "gbm": {**G, "max_leaf_nodes": 63, "min_samples_leaf": 400}}}
orig_on = forecast.market_on


def brd(frames_, ma=None):
    on, mk = orig_on(frames_, ma)
    return forecast.breadth_on(frames_)[0].reindex(on.index).fillna(False), mk


def day(score, gap_lim, rule):
    forecast.DAY["gap_lim"] = gap_lim
    forecast.market_on = brd if rule == "breadth" else orig_on
    r = forecast.day_by_capital(score, fr)
    forecast.market_on = orig_on
    forecast.DAY["gap_lim"] = 0.9
    return {c: {"pos_years": v["pos_years"], "worst": v["all"]["worst_pct"], "per_day": v["all"]["per_day_pct"],
                "years": {y: x["acct_pct"] for y, x in v["years"].items()}} for c, v in r["caps"].items() if c in ("3000", "5000", "10000", "100000")}


out = {"notes": notes, "stocks": len(fr), "fee_rt_pct": fee}
for name, v in V.items():
    t = time.time()
    keep = {}
    m, rep = forecast.study(fr, fee_rt_pct=fee, X=X, kinds=("gbm",), keep=keep, cfg={**base, **v})
    r = rep["horizons"][1]["gbm"] if 1 in rep["horizons"] else rep["horizons"]["1"]["gbm"]
    sc = keep[(1, "gbm")]["score"]
    res = {"secs": round(time.time() - t), "ic": r["ic_mean"], "top": r["top_excess_pct"], "cover80": r["cover80_pct"],
           "years": {y: (x["ic"], x["top_pct"]) for y, x in r["years"].items()},
           "day_new_gap": day(sc, 0.9, "ma"), "day_old_gap": day(sc, 10.0, "ma"), "day_breadth": day(sc, 0.9, "breadth")}
    out[name] = res
    print(name, res["secs"], res["ic"], res["top"], res["years"], {k: res[k]["5000"] for k in ("day_new_gap", "day_old_gap", "day_breadth")}, flush=True)
    save("day_ab.json", out)

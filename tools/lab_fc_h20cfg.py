"""2.51 study: tune the month (20-session) model. Same walk-forward 2019-2026 on years never trained on; only the
20-session horizon is fitted. Variants: the live setup (5-session trees, bag 3), the next-day model's leaf-wise trees,
a slower half-life (3 years: a month horizon may want longer memory), and twice the training rows. Judged by the ranking
strength (IC) and the top 10's margin over the average stock per 20 sessions, year by year; a change is taken only if
the top 10 improves in most years without hurting the 80% range."""
import json

from lab_common import frames, save
from engine import costs, forecast, nextday

fr, notes = frames(fresh=False)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
X0 = nextday.features(fr)
forecast.HORIZONS = (20,)
base = forecast.CFG
variants = {
    "live": {**base},
    "leafwise": {**base, "by_h": {**base["by_h"], 20: {"bag": 3, "gbm": base["gbm"]}}},
    "hl3": {**base, "half_life": 3.0},
    "rows800k": {**base},
}


def summ(rep):
    g = (rep["horizons"].get("20") or {}).get("gbm") or {}
    out = {k: g.get(k) for k in ("ic_mean", "ic_t", "top_excess_pct", "cover80_pct", "dir_hit_pct")}
    out["years"] = {y: [v.get("ic"), round((v.get("top_pct") or 0) - (v.get("mkt_pct") or 0), 3)] for y, v in (g.get("years") or {}).items()}
    return out


res = {"notes": notes}
for name, cfg in variants.items():
    forecast.MAX_TRAIN = 800_000 if name == "rows800k" else 400_000
    _, rep = forecast.study(fr, fee_rt_pct=fee, X=X0, kinds=("gbm",), cfg=cfg)
    res[name] = summ(rep)
    print(name, json.dumps(res[name]), flush=True)
b = res["live"]["years"]
for name in variants:
    r = res[name]
    r["better_top"] = sum(1 for y in r["years"] if r["years"][y][1] > b[y][1])
    r["worse_top"] = sum(1 for y in r["years"] if r["years"][y][1] < b[y][1])
    r["better_ic"] = sum(1 for y in r["years"] if r["years"][y][0] > b[y][0])
save("fc_h20cfg.json", res)
print(json.dumps({k: (v["ic_mean"], v["top_excess_pct"], v["cover80_pct"], v.get("better_top"), v.get("worse_top")) for k, v in res.items() if k != "notes"}))

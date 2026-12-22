"""2.51 study: does the 5-session and next-day forecast gain from more training rows? MAX_TRAIN caps a fit at the most
recent 400,000 stock-days so the nightly research stays inside its time box. Variant: 800,000. Same walk-forward
2019-2026 on years never trained on. Taken only if the top 10 improves in most years at both horizons."""
import json

from lab_common import frames, save
from engine import costs, forecast, nextday

fr, notes = frames(fresh=False)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
X0 = nextday.features(fr)
forecast.HORIZONS = (1, 5)


def summ(rep):
    out = {}
    for h, r in rep["horizons"].items():
        g = r.get("gbm") or {}
        out[h] = {k: g.get(k) for k in ("ic_mean", "top_excess_pct", "cover80_pct")}
        out[h]["years"] = {y: [v.get("ic"), round((v.get("top_pct") or 0) - (v.get("mkt_pct") or 0), 3)] for y, v in (g.get("years") or {}).items()}
    return out


res = {"notes": notes}
for name, n in (("rows400k", 400_000), ("rows800k", 800_000)):
    forecast.MAX_TRAIN = n
    _, rep = forecast.study(fr, fee_rt_pct=fee, X=X0, kinds=("gbm",))
    res[name] = summ(rep)
    print(name, json.dumps(res[name]), flush=True)
for h in res["rows400k"]:
    b, n_ = res["rows400k"][h]["years"], res["rows800k"][h]["years"]
    res.setdefault("compare", {})[h] = {"better_top": sum(1 for y in n_ if n_[y][1] > b[y][1]), "worse_top": sum(1 for y in n_ if n_[y][1] < b[y][1]),
                                        "better_ic": sum(1 for y in n_ if n_[y][0] > b[y][0])}
save("fc_rows.json", res)
print(json.dumps(res["compare"]))

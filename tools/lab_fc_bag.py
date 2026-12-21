"""2.34 study: the 5-session model with 6 trees-teams instead of 3 (bag), on top of the 2.33 blend. Walk-forward
2019-2026, unseen years; the study's own year-by-year numbers for both setups."""
import json

from lab_common import frames, save
from engine import costs, forecast, nextday

fr, notes = frames(fresh=False)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
X0 = nextday.features(fr)
out = {"notes": notes}
for name, cfg in (("base", forecast.CFG),
                  ("bag6", {**forecast.CFG, "by_h": {5: {"bag": 6, "gbm": forecast.CFG_250_GBM}}})):
    _, rep = forecast.study(fr, fee_rt_pct=fee, X=X0, kinds=("gbm",), cfg=cfg)
    g = rep["horizons"]["5"]["gbm"]
    out[name] = {k: g.get(k) for k in ("ic_mean", "ic_t", "top_excess_pct", "top_net_pct", "cover80_pct")}
    out[name]["years"] = {y: (v.get("ic"), round((v.get("top_pct") or 0) - (v.get("mkt_pct") or 0), 3)) for y, v in g["years"].items()}
    print(name, json.dumps(out[name]), flush=True)
b, s = out["base"]["years"], out["bag6"]["years"]
out["better_ic"] = sum(1 for y in b if s[y][0] > b[y][0])
out["better_top"] = sum(1 for y in b if s[y][1] > b[y][1])
save("fc_bag.json", out)
print(out["better_ic"], out["better_top"])

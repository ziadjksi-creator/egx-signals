"""2.53 study (24 Dec, the user approved LightGBM): the scikit-learn trees in use against LightGBM with the same setup,
for all three horizons, walk-forward on years never trained on, plus the daily list after Thndr's fees for the
next-day model. Variant via LAB_LGBM_EXTRA (JSON of LightGBM-only options). Informs a decision; changes nothing."""
import json
import os
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm==4.7.0"], check=True)
from lab_common import frames, save  # noqa: E402
from engine import costs, forecast, nextday  # noqa: E402

name = os.environ.get("LAB_NAME", "lgbm")
extra = json.loads(os.environ.get("LAB_LGBM_EXTRA", "{}"))
kinds = tuple(os.environ.get("LAB_KINDS", "gbm,lgbm").split(","))
fr, notes = frames(fresh=False)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
X = nextday.features(fr)
cfg = json.loads(json.dumps(forecast.CFG))
cfg["lgbm"] = extra
out = {"notes": notes, "stocks": len(fr), "fee_rt_pct": fee, "extra": extra, "kinds": kinds}
t = time.time()
keep = {}
m, rep = forecast.study(fr, fee_rt_pct=fee, X=X, kinds=kinds, keep=keep, cfg=cfg)
out["secs"] = round(time.time() - t)
for h, hr in rep["horizons"].items():
    out[h] = {"chosen": hr.get("chosen")}
    for k in kinds:
        r = hr.get(k)
        if not r:
            continue
        out[h][k] = {"ic": r["ic_mean"], "top": r["top_excess_pct"], "cover80": r.get("cover80_pct"),
                     "years": {y: (x["ic"], x["top_pct"]) for y, x in r["years"].items()}}
        if h == "1":
            d = forecast.day_by_capital(keep[(1, k)]["score"], fr)
            out[h][k]["day5000"] = {kk: d["caps"]["5000"][kk] for kk in ("pos_years",)} | {
                "per_day": d["caps"]["5000"]["all"]["per_day_pct"], "worst": d["caps"]["5000"]["all"]["worst_pct"],
                "years": {y: x["acct_pct"] for y, x in d["caps"]["5000"]["years"].items()}}
    print(h, json.dumps(out[h]), flush=True)
save(f"{name}.json", out)
print("done", out["secs"])

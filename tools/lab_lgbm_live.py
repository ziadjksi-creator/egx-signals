"""2.53.0 check of the exact setup going live: next-day on the scikit-learn trees, 5 sessions and month on LightGBM with
extra_trees (forecast.LGBM_H), against the 2.52 setup, in one run on the same data, walk-forward on unseen years."""
import copy
import json
import os
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm==4.7.0"], check=True)
from lab_common import frames, save  # noqa: E402
from engine import costs, forecast, nextday  # noqa: E402

fr, notes = frames(fresh=False)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
X = nextday.features(fr)
old = copy.deepcopy(forecast.CFG)   # deepcopy, not JSON: by_h is keyed by the horizon as a number
new = copy.deepcopy(forecast.CFG)
for h in new["by_h"].values():
    h.update(copy.deepcopy(forecast.LGBM_H))
n63 = copy.deepcopy(new)    # the setup the first study measured: LightGBM with the next-day tree sizes
for h in n63["by_h"].values():
    h["gbm"] = dict(forecast.CFG["gbm"])
which = os.environ.get("LAB_WHICH", "new,old").split(",")
out = {"notes": notes, "stocks": len(fr)}
for name, cfg in [(k, {"new": new, "old": old, "new63": n63}[k]) for k in which]:
    t = time.time()
    m, rep = forecast.study(fr, fee_rt_pct=fee, X=X, cfg=cfg)
    o = {"secs": round(time.time() - t)}
    for h, hr in rep["horizons"].items():
        ch = hr["chosen"]
        r = hr[ch]
        o[h] = {"chosen": ch, "ic": r["ic_mean"], "top": r["top_excess_pct"], "cover80": r.get("cover80_pct"),
                "years": {y: (x["ic"], x["top_pct"]) for y, x in r["years"].items()},
                "blend1": m["horizons"][h].get("blend1"), "blend_kind": m["horizons"][h].get("blend_kind")}
    try:
        tn = forecast.today(m, fr, rep, X=X)
        o["today_n"] = len((tn or {}).get("preds") or [])
    except Exception as e:  # noqa: BLE001
        o["today_err"] = f"{type(e).__name__}: {e}"
    out[name] = o
    print(name, json.dumps(o), flush=True)
    save(f"lgbm_live_{'_'.join(which)}.json", out)

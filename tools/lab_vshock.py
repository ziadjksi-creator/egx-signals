"""Confirmation of the one near-winner of the 15 Dec ideas study: "vshock", today's volume against its 60-day normal.
It lifted the ranking power (IC) on both horizons and was never worse in a judged year, but by little. A small gain
can be the luck of the trees' random draws, so the same comparison is run again with two other sets of random seeds.
It ships only if it beats the base on both horizons with both seed sets and is no worse in any year from 2023."""
import time

import numpy as np
import pandas as pd

from lab_common import frames, save
from engine import costs, forecast, nextday

t0 = time.time()
fr, notes = frames(fresh=False)
X = nextday.features(fr)
idx = X.index
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
C = nextday._panel(fr, "close")
V = nextday._panel(fr, "volume").reindex(C.index)


def ranked(panel):
    v = panel.replace([np.inf, -np.inf], np.nan).stack(future_stack=True).reindex(idx)
    s = pd.Series(v.to_numpy(float), index=idx)
    return (s.groupby(level="date").rank(pct=True) - 0.5).fillna(0.0).to_numpy()


VS = ranked(np.log((V / V.rolling(60, min_periods=20).mean().shift(1)).replace(0, np.nan)))
BASE_EF, BASE_EXTRA = forecast.extra_features, list(forecast.EXTRA)


def run(tag, seed0, add):
    forecast.extra_features, forecast.EXTRA = BASE_EF, list(BASE_EXTRA)
    if add:
        def ef(frames_, index):
            F = BASE_EF(frames_, index)
            F["vshock"] = pd.Series(VS, index=idx).reindex(index).fillna(0).to_numpy()
            return F
        forecast.extra_features, forecast.EXTRA = ef, list(BASE_EXTRA) + ["vshock"]
    m, rep = forecast.study(fr, fee_rt_pct=fee, X=X, kinds=("gbm",), cfg=dict(forecast.CFG, seed0=seed0))
    out = {}
    for h, r in rep["horizons"].items():
        g = r.get("gbm", r)
        out[str(h)] = {"ic": g.get("ic_mean"), "top": g.get("top_excess_pct"),
                       "years": {str(y): v.get("ic") for y, v in (g.get("years") or {}).items()}}
    print(tag, seed0, out, flush=True)
    forecast.extra_features, forecast.EXTRA = BASE_EF, list(BASE_EXTRA)
    return out


res, ok = {"notes": notes, "runs": {}}, True
for s0 in (100, 200):
    b, n = run("base", s0, False), run("vshock", s0, True)
    res["runs"][str(s0)] = {"base": b, "vshock": n}
    for h in b:
        worse = [y for y in n[h]["years"] if y >= "2023" and (n[h]["years"][y] or 0) < (b[h]["years"].get(y) or 0)]
        good = (n[h]["ic"] or 0) > (b[h]["ic"] or 0) and not worse
        print("CHECK", s0, h, "d_ic", round((n[h]["ic"] or 0) - (b[h]["ic"] or 0), 4), "d_top",
              round((n[h]["top"] or 0) - (b[h]["top"] or 0), 3), "worse years", worse, "ok" if good else "no", flush=True)
        ok &= good
    save("vshock_check.json", res)
res["pass"] = bool(ok)
print("VERDICT vshock", "pass" if ok else "fail", round(time.time() - t0), flush=True)
save("vshock_check.json", res)

"""2.37 study: "توقع بكرة" ranks stocks with a logistic model (IC about 0.07 on unseen years), while the next-day
forecast ranks them with gradient-boosted trees (IC about 0.13). Does ranking "will it beat the market tomorrow" by
the trees, or by a blend of both, do better? Both are out-of-sample, year by year (each year judged by models that
never saw it). Judged on the same rows: IC against tomorrow's move over the market, the top-10's real hit rate
(beat the market) and their real next-day margin over the market, per year."""
import json

import numpy as np
import pandas as pd

from lab_common import frames, save
from engine import costs, forecast, nextday as N

fr, notes = frames(fresh=False)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
X0 = N.features(fr)
keep = {}
forecast.study(fr, fee_rt_pct=fee, X=X0, kinds=("gbm",), keep=keep)
s1 = keep[(1, "gbm")]["score"].rename("s1")
X = X0[X0["nxt"].notna()]
dates = X.index.get_level_values("date")
years = [y for y in sorted(set(dates.year)) if y >= N.FIRST_YEAR]
cols = N._cols("beat")
parts = []
for yr in years:
    w = N._fit_on(X, "beat", pd.Timestamp(f"{yr}-01-01"))
    te = X[dates.year == yr]
    if w is None or te.empty:
        continue
    parts.append(pd.DataFrame({"nd": N.predict_raw(w, te[cols].to_numpy()), "y": N._labels(te, "beat").to_numpy(),
                               "nxt": te["nxt"].to_numpy()}, index=te.index))
D = pd.concat(parts).join(s1, how="inner").dropna()
g = D.groupby(level="date")
D["rnd"] = g["nd"].rank(pct=True)
D["r1"] = g["s1"].rank(pct=True)
D["ry"] = g["nxt"].rank(pct=True)
D["mk"] = g["nxt"].transform("mean")
D["yr"] = D.index.get_level_values("date").year
out = {"notes": notes, "rows": int(len(D)), "v": {}}
for name, col in (("logistic", "rnd"), ("trees", "r1"), ("blend", None)):
    D["b"] = D[col] if col else D["rnd"] + D["r1"]
    ic = D.groupby(level="date").apply(lambda x: np.corrcoef(x["b"], x["ry"])[0, 1] if len(x) > 20 else np.nan).dropna()
    top = D.groupby(level="date", group_keys=False).apply(lambda x: x.nlargest(10, "b") if len(x) > 20 else x.iloc[:0])
    yrs = {}
    for y in sorted(set(D["yr"])):
        t = top[top["yr"] == y]
        yrs[str(y)] = [round(float(ic[ic.index.year == y].mean()), 4), round(float(t["y"].mean() * 100), 1),
                       round(float((t["nxt"] - t["mk"]).mean() * 100), 3)]
    out["v"][name] = {"ic": round(float(ic.mean()), 4), "top_hit_pct": round(float(top["y"].mean() * 100), 2),
                      "top_margin_pct": round(float((top["nxt"] - top["mk"]).mean() * 100), 3), "years": yrs}
    print(name, json.dumps(out["v"][name]), flush=True)
save("next_blend.json", out)

"""2.47 study: does the month forecast (20 sessions) help pick the 5-session top 10?
Walk-forward 2019-2026 on years never trained on, the production setup with the 20-session horizon (2.46). On every 5th
night (no overlap): the top 10 by the 5-session ranking (baseline) against (a) the same top 10 taken only from stocks the
month ranking also places in its upper half / upper 30%, and (b) the 5-session place plus w x the month place (w .25, .5).
Judged by the top 10's 5-session margin over the average stock, year by year. Taken only if it holds in most years."""
import json

import numpy as np
import pandas as pd

from lab_common import frames, save
from engine import costs, forecast, nextday

fr, notes = frames(fresh=False)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
X0 = nextday.features(fr)
keep = {}
forecast.study(fr, fee_rt_pct=fee, X=X0, kinds=("gbm",), keep=keep)
X = forecast.add_targets(X0, fr)
D = pd.DataFrame({"s5": keep[(5, "gbm")]["score"]}).join(pd.DataFrame({"s20": keep[(20, "gbm")]["score"]}), how="inner").join(X[["n5"]], how="inner").dropna()
g = D.groupby(level="date")
D["r5"], D["r20"] = g["s5"].rank(pct=True), g["s20"].rank(pct=True)
days = sorted(set(D.index.get_level_values("date")))
S = D[D.index.get_level_values("date").isin(set(days[::5]))]


def top_margin(pick):
    t = S.groupby(level="date").apply(lambda x: (pick(x)["n5"].mean() - x["n5"].mean()) if len(x) > 20 else np.nan).dropna() * 100
    return {"all": round(float(t.mean()), 3), "years": {str(y): round(float(t[t.index.year == y].mean()), 3) for y in sorted(set(t.index.year))}}


out = {"notes": notes, "rules": {}}
out["rules"]["base"] = top_margin(lambda x: x.nlargest(10, "r5"))
out["rules"]["month_upper_half"] = top_margin(lambda x: x[x["r20"] >= 0.5].nlargest(10, "r5"))
out["rules"]["month_upper_30"] = top_margin(lambda x: x[x["r20"] >= 0.7].nlargest(10, "r5"))
for w in (0.25, 0.5):
    out["rules"][f"blend_{w}"] = top_margin(lambda x, w=w: x.assign(b=x["r5"] + w * x["r20"]).nlargest(10, "b"))
base = out["rules"]["base"]["years"]
for k, r in out["rules"].items():
    r["better"] = sum(1 for y in r["years"] if r["years"][y] > base[y])
    r["worse"] = sum(1 for y in r["years"] if r["years"][y] < base[y])
    print(k, json.dumps(r), flush=True)
save("fc_agree.json", out)

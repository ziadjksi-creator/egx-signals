"""2.51 study: does a calmer top 10 keep the forecast's edge with fewer big drops?
Walk-forward 2019-2026 on years never trained on, the production 5-session model. On every 5th night (no overlap):
the top 10 by forecast score (baseline) against (a) the 10 calmest of the top 20 by past 20-session swing, (b) the
forecast rank divided by past swing (a risk-adjusted rank). Judged by the 5-session margin over the average stock year
by year, and by how often a pick fell 5% or more. Shown in the app only if it keeps the margin in most years."""
import json

import pandas as pd

from lab_common import frames, save
from engine import costs, forecast, nextday

fr, notes = frames(fresh=False)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
X0 = nextday.features(fr)
keep = {}
forecast.study(fr, fee_rt_pct=fee, X=X0, kinds=("gbm",), keep=keep)
X = forecast.add_targets(X0, fr)
C = nextday._panel(fr, "close")
vol = (C / C.shift(1) - 1).clip(-0.25, 0.25).rolling(20, min_periods=15).std().stack()
vol.index.names = ["date", "sym"]
D = pd.DataFrame({"s5": keep[(5, "gbm")]["score"]}).join(X[["n5"]], how="inner")
D["vol"] = vol.reindex(D.index).values
D = D.dropna()
days = sorted(set(D.index.get_level_values("date")))
S = D[D.index.get_level_values("date").isin(set(days[::5]))]


def stats(pick):
    rows = []
    for d, x in S.groupby(level="date"):
        if len(x) <= 20:
            continue
        p = pick(x)
        rows.append((d, (p["n5"].mean() - x["n5"].mean()) * 100, float((p["n5"] <= -0.05).mean()) * 100))
    t = pd.DataFrame(rows, columns=["d", "m", "drop"]).set_index("d")
    t.index = pd.to_datetime(t.index)
    return {"all": round(float(t["m"].mean()), 3), "drop5_pct": round(float(t["drop"].mean()), 2),
            "years": {str(y): round(float(t.loc[t.index.year == y, "m"].mean()), 3) for y in sorted(set(t.index.year))}}


out = {"notes": notes, "rules": {}}
out["rules"]["base"] = stats(lambda x: x.nlargest(10, "s5"))
out["rules"]["calm_of_top20"] = stats(lambda x: x.nlargest(20, "s5").nsmallest(10, "vol"))
out["rules"]["score_per_swing"] = stats(lambda x: x.assign(q=x["s5"].rank(pct=True) / x["vol"].clip(lower=1e-3)).nlargest(10, "q"))
base = out["rules"]["base"]["years"]
for k, r in out["rules"].items():
    r["better"] = sum(1 for y in r["years"] if r["years"][y] > base[y])
    r["worse"] = sum(1 for y in r["years"] if r["years"][y] < base[y])
    print(k, json.dumps(r), flush=True)
save("fc_riskadj.json", out)

"""2.51 study: does a 20-session breakout add to the forecast's top picks? (2.51.6: also split by market trend)
Walk-forward 2019-2026 on years never trained on, production 5-session model, every 5th night (no overlap).
Compares: top 10 by forecast (baseline); top-20 stocks that broke out (close = highest close of 20 sessions);
top-20 stocks that did not; and a top 10 that puts breakouts first inside the top 20. Judged by the 5-session
margin over the average stock year by year and by how often a pick fell 5% or more. Shown only if it holds most years."""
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
brk = (C >= C.rolling(20, min_periods=20).max() - 1e-9).where(C.rolling(20, min_periods=20).count() == 20).stack()
brk.index.names = ["date", "sym"]
D = pd.DataFrame({"s5": keep[(5, "gbm")]["score"]}).join(X[["n5"]], how="inner")
D["brk"] = brk.reindex(D.index).values
R = (C / C.shift(1) - 1).clip(-0.25, 0.25).mean(axis=1).fillna(0)
M = (1 + R).cumprod()
up = (M > M.rolling(50, min_periods=50).mean()).rename("mup")
D = D.join(up, on="date")
D = D.dropna()
D["brk"] = D["brk"].astype(bool)
days = sorted(set(D.index.get_level_values("date")))
S = D[D.index.get_level_values("date").isin(set(days[::5]))]


def stats(pick, mup=None):
    rows = []
    for d, x in S.groupby(level="date"):
        if mup is not None and bool(x["mup"].iloc[0]) != mup:
            continue
        if len(x) <= 20:
            continue
        p = pick(x)
        if len(p) == 0:
            continue
        rows.append((d, (p["n5"].mean() - x["n5"].mean()) * 100, float((p["n5"] <= -0.05).mean()) * 100, len(p)))
    t = pd.DataFrame(rows, columns=["d", "m", "drop", "n"]).set_index("d")
    t.index = pd.to_datetime(t.index)
    return {"all": round(float(t["m"].mean()), 3), "drop5_pct": round(float(t["drop"].mean()), 2),
            "nights": int(len(t)), "avg_n": round(float(t["n"].mean()), 2),
            "years": {str(y): round(float(t.loc[t.index.year == y, "m"].mean()), 3) for y in sorted(set(t.index.year))}}


out = {"notes": notes, "rules": {}}
out["rules"]["base_top10"] = stats(lambda x: x.nlargest(10, "s5"))
out["rules"]["top20_all"] = stats(lambda x: x.nlargest(20, "s5"))
out["rules"]["top20_brk"] = stats(lambda x: (lambda t: t[t["brk"]])(x.nlargest(20, "s5")))
out["rules"]["top20_nobrk"] = stats(lambda x: (lambda t: t[~t["brk"]])(x.nlargest(20, "s5")))
out["rules"]["top10_brk_first"] = stats(lambda x: x.nlargest(20, "s5").sort_values(["brk", "s5"], ascending=False).head(10))
out["rules"]["brk_any"] = stats(lambda x: x[x["brk"]])
for tag, m in (("up", True), ("down", False)):
    out["rules"]["base_top10_" + tag] = stats(lambda x: x.nlargest(10, "s5"), m)
    out["rules"]["top20_brk_" + tag] = stats(lambda x: (lambda t: t[t["brk"]])(x.nlargest(20, "s5")), m)
base = out["rules"]["base_top10"]["years"]
for k, r in out["rules"].items():
    r["better"] = sum(1 for y in r["years"] if y in base and r["years"][y] > base[y])
    r["worse"] = sum(1 for y in r["years"] if y in base and r["years"][y] < base[y])
    print(k, json.dumps(r), flush=True)
save("fc_brk.json", out)

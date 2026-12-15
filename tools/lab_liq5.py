"""Does the 5-session list lean on thinly traded stocks too? The 5-session model as in use, judged on unseen years
2019-2026 on the server's own history: per year, how much the top 10 beat the average liquid stock over the next 5
sessions, choosing among all liquid stocks vs only the top 70%, 50% and 30% by 20-day traded value. Before costs.
Informs the page's warning; changes nothing by itself."""
import pandas as pd

from lab_common import frames, save
from engine import costs, forecast, nextday

fr, notes = frames(fresh=False)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
X = nextday.features(fr)
forecast.HORIZONS = (5,)
keep = {}
forecast.study(fr, fee_rt_pct=fee, X=X, kinds=("gbm",), keep=keep)
sc = keep[(5, "gbm")]["score"]
C = nextday._panel(fr, "close")
n5 = (C.shift(-5) / C - 1).stack(future_stack=True).reindex(sc.index)
liq = X["liq"].reindex(sc.index)
df = pd.DataFrame({"s": sc, "r": n5, "liq": liq}).dropna()
out = {"notes": notes, "stocks": len(fr)}
for name, cut in (("all", None), ("top70", -0.2), ("top50", 0.0), ("top30", 0.2)):
    d = df if cut is None else df[df["liq"] > cut]
    rows = []
    for day, g in d.groupby(level="date"):
        if len(g) >= 20:
            rows.append((day, g.nlargest(10, "s")["r"].mean() - g["r"].mean()))
    e = pd.Series(dict(rows))
    out[name] = {"all_pct": round(float(e.mean() * 100), 3),
                 "years": {str(y): round(float(v * 100), 3) for y, v in e.groupby(e.index.year).mean().items()}}
    print(name, out[name], flush=True)
    save("liq5.json", out)

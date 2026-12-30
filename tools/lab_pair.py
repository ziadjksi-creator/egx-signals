"""2.98 study (30 Dec 2026, night shift). Written down before it was run.

مقارناتي now shows each stock's sector. When the first two of the 5-session forecast share a sector, do they fall together more
often? Nights split by same / different sector (TradingView's sector today on all years). Measures: the pair's average margin after
cost, the worst 5 of 100 nights of the pair's average, and how often both lost more than 5% on the same night. A note goes on the page
only if same-sector nights are worse on 2019-2023 and after 2024; nothing in the picks changes."""
import json
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm==4.7.0"], check=True)
import pandas as pd  # noqa: E402

from lab_common import frames, save  # noqa: E402
from engine import costs, data, forecast, nextday, referee  # noqa: E402

fr, notes = frames(fresh=False)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3)
got = {}
orig = forecast._metrics


def grab(te, h, f):
    m = orig(te, h, f)
    got.setdefault(h, []).append((te.copy(), m["ic_mean"]))
    return m


forecast._metrics = grab
forecast.study(fr, fee_rt_pct=fee, X=nextday.features(fr))
forecast._metrics = orig
K = pd.DataFrame({s: pd.Series(referee.cost(f), index=f.index) for s, f in fr.items()}).sort_index() / 100
out = {"notes": notes, "fee": fee}




H = 5
te = max(got[H], key=lambda x: x[1])[0]
T = pd.DataFrame({s: pd.Series(referee.raw(f, H), index=f.index) for s, f in fr.items()}).sort_index()
d = te[["pct"]].copy()
d["t"] = T.stack(future_stack=True).reindex(d.index).to_numpy() - K.stack(future_stack=True).reindex(d.index).to_numpy()
d = d.dropna()
P = d["pct"].unstack()
prof = data.tradingview_profiles()
sec = pd.Series({c: (prof.get(c) or {}).get("sector") or c for c in P.columns})
out["sectors"] = int(sec.nunique())
R = d["t"].unstack().reindex_like(P)
ex = R.sub(R.mean(axis=1), axis=0)
rk = P.rank(axis=1, ascending=False, method="first")
top = rk.le(2)
res = {}
rows = []
for dt in P.index:
    m = top.loc[dt]
    ss = list(m[m].index)
    if len(ss) < 2:
        continue
    rr = (R.loc[dt, ss] * 100).to_numpy()
    rows.append((dt, sec[ss[0]] == sec[ss[1]], float(ex.loc[dt, ss].mean() * 100), float(rr.mean()), bool((rr < -5).all())))
T = pd.DataFrame(rows, columns=["d", "same", "x2", "pair", "both5"]).set_index("d")
for part, sel in (("seen", T.index.year < 2024), ("sealed", T.index.year >= 2024)):
    r = {}
    for nm, g in (("same", T.same), ("diff", ~T.same)):
        v = T[sel & g.to_numpy()]
        r[nm] = {"x2": round(float(v.x2.mean()), 3), "worst5": round(float(v.pair.quantile(0.05)), 2),
                 "both_lost5": round(float(v.both5.mean() * 100), 1), "nights": int(len(v))}
    res[part] = r
out["5"] = res
print(json.dumps(res), flush=True)
save("pair.json", out)

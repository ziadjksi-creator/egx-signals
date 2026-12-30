"""2.98 study (30 Dec 2026, night shift). Written down before it was run.

How to put the order in. The app measures a pick bought at the next session's average price (high + low + close) / 3. Execution
papers on thin markets say a limit under the last close gets a better price but misses some of the best names. For the first two of
the 5-session forecast, bought on the next session and sold at the average price 5 sessions after the buy: avg (today's measure),
open, close, and lim1 / lim2 (a limit 1% / 2% under the pick night's close, filled only if the session's low reached it, else no
trade). The margin over the average stock bought the same way, after each stock's cost, and how often a limit was filled. Nothing in
the app changes unless one way is better on 2019-2023 and after 2024."""
import json
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm==4.7.0"], check=True)
import pandas as pd  # noqa: E402

from lab_common import frames, save  # noqa: E402
from engine import costs, forecast, nextday, referee  # noqa: E402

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


def col(c):
    return pd.DataFrame({s: f[c].astype(float) for s, f in fr.items() if c in f}).sort_index().reindex(columns=P.columns)


O, Hh, Lw, Cl = col("open"), col("high"), col("low"), col("close")
TP = (Hh + Lw + Cl) / 3
ex_px = TP.shift(-(1 + H))
Kp = (K * 100).reindex(index=Cl.index, columns=P.columns)
ways = {"avg": TP.shift(-1), "open": O.shift(-1), "close": Cl.shift(-1)}
for n, c in (("lim1", 0.99), ("lim2", 0.98)):
    lim = Cl * c
    ways[n] = lim.where(Lw.shift(-1) <= lim)
rk = P.rank(axis=1, ascending=False, method="first")
res = {}
for nm, buy in ways.items():
    r = ((ex_px / buy - 1) * 100 - Kp).reindex_like(P).clip(-50, 100).where(P.notna())
    base = ((ex_px / TP.shift(-1) - 1) * 100 - Kp).reindex_like(P).clip(-50, 100).where(P.notna())
    pick = r.where(rk <= 2)
    m = pick.mean(axis=1) - base.mean(axis=1)
    filled = pick.notna().sum(axis=1) / (rk <= 2).sum(axis=1).clip(lower=1)
    for part, sel in (("seen", P.index.year < 2024), ("sealed", P.index.year >= 2024)):
        res.setdefault(part, {})[nm] = {"x2": round(float(m[sel].mean()), 3), "pos": round(float((m[sel] > 0).mean() * 100), 1),
                                        "filled": round(float(filled[sel].mean() * 100), 1), "nights": int(m[sel].notna().sum())}
out["5"] = res
# is the open a real price? (Yahoo can repeat the last close as the open on thin names)
same = (O.shift(-1) == Cl).reindex_like(P).where(P.notna())
outside = ((O.shift(-1) > Hh.shift(-1) * 1.0001) | (O.shift(-1) < Lw.shift(-1) * 0.9999)).reindex_like(P).where(P.notna())
gap = ((O.shift(-1) / Cl - 1) * 100).reindex_like(P).where(rk <= 2)
q = {}
for part, sel in (("seen", P.index.year < 2024), ("sealed", P.index.year >= 2024)):
    m2 = ((ex_px / O.shift(-1) - 1) * 100 - Kp).reindex_like(P).clip(-50, 100).where(P.notna()).where(rk <= 2)
    real = m2.where((O.shift(-1) != Cl).reindex_like(P))
    base = ((ex_px / TP.shift(-1) - 1) * 100 - Kp).reindex_like(P).clip(-50, 100).where(P.notna())
    q[part] = {"open_is_last_close_pct": round(float(same[sel].stack().mean() * 100), 1),
               "open_outside_range_pct": round(float(outside[sel].stack().mean() * 100), 2),
               "first2_gap_pct": round(float(gap[sel].stack().mean()), 3),
               "open_x2_when_open_moved": round(float((real.mean(axis=1) - base.mean(axis=1))[sel].mean()), 3)}
out["open_check"] = q
print(json.dumps(res), flush=True)
save("entry.json", out)

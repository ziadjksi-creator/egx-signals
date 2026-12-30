"""2.98 study (30 Dec 2026, night shift). Written down before it was run.

Thursday-night picks lag in their first 5 sessions (lab_dow, lab_hol). Would waiting one session help: buy on Monday at the average
price instead of Sunday, and sell 5 sessions after the buy? Thursday nights only, against the same stocks bought on Sunday, after
cost, relative to the average stock bought the same day. Logged only; the advice in the app does not change without زياد's word."""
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
thu = pd.Series(P.index.dayofweek == 3, index=P.index)
rk = P.rank(axis=1, ascending=False, method="first")
res = {}
for nm, k in (("sunday", 1), ("monday", 2)):
    buy = TP.shift(-k)
    sell = TP.shift(-(k + H))
    r = ((sell / buy - 1) * 100 - Kp).reindex_like(P).clip(-50, 100).where(P.notna())
    m = (r.where(rk <= 2).mean(axis=1) - r.mean(axis=1))[thu]
    for part, sel in (("seen", m.index.year < 2024), ("sealed", m.index.year >= 2024)):
        res.setdefault(part, {})[nm] = {"x2": round(float(m[sel].mean()), 3), "pos": round(float((m[sel] > 0).mean() * 100), 1),
                                        "nights": int(m[sel].notna().sum())}
out["5"] = res
print(json.dumps(res), flush=True)
save("thuwait.json", out)

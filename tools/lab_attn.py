"""2.98 study (30 Dec 2026, night shift). Written down before it was run.

Attention papers (abnormal volume, 2024-2026) say a sudden jump in trading draws buyers for a few days and then fades. For the first
places of the 5-session forecast: now; skip3 (skip a stock whose last session traded more than 3 times its 20-session median value);
calm (skip one that traded under half its median); hot_only (keep only those above 1.5 times). Same measures and rule as before."""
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
C = pd.DataFrame({s: f["close"].astype(float) for s, f in fr.items() if "close" in f}).sort_index()
Vv = pd.DataFrame({s: f["volume"].astype(float) for s, f in fr.items() if "volume" in f}).sort_index().reindex_like(C) * C
Q = (Vv / Vv.rolling(20, min_periods=10).median().shift(1)).reindex_like(P)
arms = {"now": P, "skip3": P.where(~(Q > 3)), "calm": P.where(~(Q < 0.5)), "hot_only": P.where(Q > 1.5)}
R = d["t"].unstack()
res = {}
for nm, S in arms.items():
    S = S.reindex_like(R)
    ic = S.rank(axis=1).corrwith(R.rank(axis=1), axis=1)
    ex = R.sub(R.mean(axis=1), axis=0)
    rk = S.rank(axis=1, ascending=False, method="first")
    def top(k, ex=ex, rk=rk):
        return ex.where(rk <= k).mean(axis=1)
    t2 = (rk <= 2)
    chg = 1 - (t2 & t2.shift(1)).sum(axis=1) / 2
    yr = S.index.year
    for part, sel in (("seen", yr < 2024), ("sealed", yr >= 2024)):
        res.setdefault(part, {})[nm] = {"ic": round(float(ic[sel].mean()), 4), "x1": round(float(top(1)[sel].mean() * 100), 3),
            "x2": round(float(top(2)[sel].mean() * 100), 3), "x10": round(float(top(10)[sel].mean() * 100), 3),
            "change2": round(float(chg[sel].mean() * 100), 1), "nights": int(sel.sum())}
out["5"] = res
print(json.dumps(res), flush=True)
save("attn.json", out)

"""2.98 study (30 Dec 2026, night shift). Written down before it was run.

The cost study (2.98.2) found that ranking after each stock's own cost ranks the whole market better but picks worse first stocks
after 2024. A softer form keeps the ranking and only skips, for the first places, stocks whose own round-trip cost that night is
above a cap. Arms: now; cap1 (skip cost above 1%), cap15 (above 1.5%), cap2 (above 2%). Same measures and rule as before."""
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
Kp = (K * 100).reindex_like(P)
arms = {"now": P, **{n: P.where(Kp <= c) for n, c in (("cap1", 1.0), ("cap15", 1.5), ("cap2", 2.0))}}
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
save("liq.json", out)

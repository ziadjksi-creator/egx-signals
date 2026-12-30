"""2.98 study (30 Dec 2026, night shift). Written down before it was run.

Thursday-night picks were weaker over 5 sessions (lab_dow). Is it the closure before the next session? Nights split by the calendar
days until the next session: 1 (an ordinary night), 3 (Thursday to Sunday) and 4 or more (a holiday). The first-2 margin after cost.
Logged only; nothing in the picks changes."""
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
R = d["t"].unstack().reindex_like(P)
ex = R.sub(R.mean(axis=1), axis=0)
rk = P.rank(axis=1, ascending=False, method="first")
t2 = ex.where(rk <= 2).mean(axis=1) * 100
idx = t2.index
nxt = pd.Series(idx, index=idx).shift(-1)
gapd = (nxt - pd.Series(idx, index=idx)).dt.days
res = {}
for part, sel in (("seen", idx.year < 2024), ("sealed", idx.year >= 2024)):
    r = {}
    for nm, g in (("1", gapd == 1), ("2", gapd == 2), ("3", gapd == 3), ("4plus", gapd >= 4)):
        v = t2[sel & g.to_numpy()]
        r[nm] = {"x2": round(float(v.mean()), 3), "pos": round(float((v > 0).mean() * 100), 1), "nights": int(v.size)}
    res[part] = r
out["5"] = res
print(json.dumps(res), flush=True)
save("hol.json", out)

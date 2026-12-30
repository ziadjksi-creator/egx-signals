"""2.98 study, repeated at 20 sessions (the hold فيلدي uses is about 15) (30 Dec 2026, night shift). Written down before it was run.

Calendar papers on emerging markets report weekday effects. Does the 5-session forecast's first-2 margin after cost depend on
the night the pick is made (Sunday to Thursday in Egypt)? A weekday is worth a note in the app only if it is the weakest both on
2019-2023 and after 2024; nothing changes in the picks either way."""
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




H = 20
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
res = {}
names = {6: "sun", 0: "mon", 1: "tue", 2: "wed", 3: "thu"}
for part, sel in (("seen", t2.index.year < 2024), ("sealed", t2.index.year >= 2024)):
    x = t2[sel]
    res[part] = {names.get(k, str(k)): {"x2": round(float(v.mean()), 3), "pos": round(float((v > 0).mean() * 100), 1), "nights": int(v.size)}
                 for k, v in x.groupby(x.index.dayofweek)}
out["20"] = res
print(json.dumps(res), flush=True)
save("dow20.json", out)

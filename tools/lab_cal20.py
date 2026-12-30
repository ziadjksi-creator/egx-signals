"""2.98 study (30 Dec 2026, night shift). Written down before it was run.

Two more calendar effects that papers report for Egypt and other emerging markets: the turn of the month (the last 3 and first 2
sessions) and Ramadan (lower volume, a different mood). Ramadan 2027 starts around 8 Feb, so it matters soon. The first-2 margin
after cost of the 5-session forecast, by group. A group gets a note only if it is weaker than the rest on 2019-2023 and after 2024;
nothing in the picks changes."""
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
RAM = [("2019-05-06", "2019-06-04"), ("2020-04-24", "2020-05-23"), ("2021-04-13", "2021-05-12"), ("2022-04-02", "2022-05-01"),
       ("2023-03-23", "2023-04-20"), ("2024-03-11", "2024-04-09"), ("2025-03-01", "2025-03-29"), ("2026-02-18", "2026-03-19")]
idx = t2.index
ram = pd.Series(False, index=idx)
for x, y in RAM:
    ram |= (idx >= x) & (idx <= y)
mo = pd.Series(idx.to_period("M"), index=idx)
pos_in = mo.groupby(mo).cumcount()
left = mo.groupby(mo).cumcount(ascending=False)
tom = (left < 3) | (pos_in < 2)
res = {}
for part, sel in (("seen", idx.year < 2024), ("sealed", idx.year >= 2024)):
    r = {}
    for nm, g in (("ramadan", ram), ("not_ramadan", ~ram), ("turn", tom & ~ram), ("mid", ~tom & ~ram)):
        v = t2[sel & g.to_numpy()]
        r[nm] = {"x2": round(float(v.mean()), 3), "pos": round(float((v > 0).mean() * 100), 1), "nights": int(v.size)}
    res[part] = r
out["20"] = res
print(json.dumps(res), flush=True)
save("cal20.json", out)

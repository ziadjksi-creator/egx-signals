"""2.98 study (30 Dec 2026, زياد: «ليه فيلدي كان بيكسب ودلوقتي لأ»). Written down before it was run.

فيلدي's picks of 14-20 Dec were made with the market 4-7% under its 50-session average, right after a fall, and beat the market
by about 3% in 5 sessions; the picks of 21-29 Dec were made while the market climbed back to its average, and trailed it. Is that
the market's state or luck? The first-2 margin after cost of the 5-session forecast, by how far the equal-weight market stood from
its 50-session average on the pick night, and by the market's last 5 sessions. Logged; the pick rule changes only if a state is
clearly better on 2019-2023 and after 2024 and the change is tested."""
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
C = pd.DataFrame({s: f["close"].astype(float) for s, f in fr.items() if "close" in f}).sort_index()
r1 = C.pct_change(fill_method=None).clip(-0.3, 0.3)
mkt = (1 + r1.mean(axis=1).fillna(0)).cumprod()
dist = ((mkt / mkt.rolling(50, min_periods=40).mean() - 1) * 100).reindex(t2.index)
last5 = ((mkt / mkt.shift(5) - 1) * 100).reindex(t2.index)
res = {}
for part, sel in (("seen", t2.index.year < 2024), ("sealed", t2.index.year >= 2024)):
    r = {}
    for nm, g in (("deep_under5", dist < -5), ("under2_5", (dist >= -5) & (dist < -2)), ("near_under", (dist >= -2) & (dist < 0)),
                  ("over", dist >= 0), ("fell5d_3", last5 < -3), ("flat5d", (last5 >= -3) & (last5 <= 3)), ("rose5d_3", last5 > 3)):
        v = t2[sel & g.to_numpy()]
        r[nm] = {"x2": round(float(v.mean()), 3), "pos": round(float((v > 0).mean() * 100), 1), "nights": int(v.size)}
    res[part] = r
out["5"] = res
print(json.dumps(res), flush=True)
save("regime.json", out)

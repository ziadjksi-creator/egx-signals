"""2.96 study (30 Dec 2026, night shift). Written down before it was run.

Multi-horizon blend (2025-2026 papers on combining forecast horizons): the 5-session place mixed with the month (20-session)
place, 0.8/0.2 and 0.6/0.4, judged like the smoothing study below (same measures, same rule to adopt). Earlier text kept:


The night's ranking moves a lot from one night to the next, and a stock that is first tonight may be tenth tomorrow on noise.
Papers on cross-sectional signals in 2025-2026 (signal decay and "temporal ensembling" of nightly scores) smooth the score over
the last nights so the ranking keeps what is lasting and drops one-night noise. Arms on the 5-session forecast, judged on the
tradeable 5-session move after cost against the average stock of the same night:
  * now: tonight's place (pct) only;  * m2 / m3: the mean of the place over the last 2 / 3 nights;  * ema: 0.5 tonight + 0.5 the
    smoothed value of last night. A stock with no place on an earlier night uses tonight's.
Measures: IC by night, the first 1 / 2 / 10 margin over the average stock, the share of the first 2 that change from last night.
Adopted only if better on 2019-2023 on IC and the first-2 margin, and not reversed on 2024 onward."""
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
te20 = max(got[20], key=lambda x: x[1])[0]
P20 = te20["pct"].unstack().reindex_like(P)
arms = {"now": P, "mix80": (0.8 * P + 0.2 * P20.fillna(P)).where(P.notna()), "mix60": (0.6 * P + 0.4 * P20.fillna(P)).where(P.notna())}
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
save("mixh.json", out)

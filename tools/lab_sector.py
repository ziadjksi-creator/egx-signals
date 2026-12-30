"""2.97 study (30 Dec 2026, night shift «اقرا كل الابحاث»). Written down before it was run.

Cross-sectional papers (2025-2026, industry-neutral ranking and "within-group" signals) find much of a stock's edge is its
industry: a ranking can be the same bet on one hot sector many times. Arms on the 5-session forecast, sector from TradingView
today (the app keeps the history only from 30 Dec 2026, so older nights use today's sector; most EGX stocks never change sector):
  * now: tonight's place;  * neu: the place minus its sector's mean place tonight (best against its own sector);
  * half: half the place, half the place inside its sector;  * tilt: the place plus 0.3 x its sector's mean place (lean to the
    sectors the forecast likes as a whole). Sectors with fewer than 3 stocks that night count as their own place.
Same measures and rule as the smoothing study: adopted only if better on 2019-2023 on IC and the first-2 margin, and not
reversed after 2024."""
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
L = P.stack().rename("p").reset_index()
L.columns = ["date", "s", "p"]
L["g"] = L["s"].map(sec)
gs = L.groupby(["date", "g"])["p"]
n = gs.transform("size")
gm = gs.transform("mean").where(n >= 3, L["p"])
gr = gs.rank(pct=True).where(n >= 3, L["p"])
L["neu"], L["half"], L["tilt"] = L["p"] - gm, 0.5 * L["p"] + 0.5 * gr, L["p"] + 0.3 * gm
W = {k: L.pivot(index="date", columns="s", values=k).reindex_like(P) for k in ("neu", "half", "tilt")}
arms = {"now": P, **W}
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
save("sector.json", out)

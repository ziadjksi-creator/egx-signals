"""2.96 study (29 Dec 2026, night shift «اقرا كل الابحاث ال تطور البرنامج»). Written down before it was run.

Live, the 8-in-10 range for 5 sessions has held 93 of 100 in the first weeks (the page says so), while on the years the model never
saw it held 79-80. A fixed band can be right on average and wrong for months at a time, because the market's swing comes in waves.
Adaptive conformal inference (Gibbs & Candès 2021, and its 2024-2026 follow-ups on time series: rolling / "conformal PID") keeps a
range honest *as it goes*: each night, look at the forecasts that have already been judged, and widen or narrow the band so the
last ones would have held 8 in 10.

Arms, all on the tradeable after-cost move (bought at the next session's average, the same move the page shows since 2.87):
  * now   : the live bands (per place in the night's ranking, the last 3 judged years, scaled by the stock's own swing);
  * rollW : the same band times m, m = the 80th percentile of the normalised miss u over the forecasts judged in the last W nights
            (W = 20, 60, 120), u = how far the move went past the middle as a share of the half-range on its side (inside iff u <= 1);
  * half60: m shrunk half way to 1 (m' = 1 + (m-1)/2), the cautious version;
  * aci   : Gibbs-Candès on the level, a_{t+1} = a_t + g(0.2 - miss_t), g = 0.005, the band's own z-quantile at 1-a/2 per side.
Only forecasts judged before the night count (made at least h+2 sessions earlier). Judged per year on: the share inside (aim 80),
how far each month's share was from 80 (the mean, and the share of months outside 70-90), the width, and the interval score
(width + 10 x the distance outside; lower is better: it rewards narrow ranges that still hold). Chosen on 2019-2023; 2024 onward
apart and must not reverse it; for all stocks and the night's first 10."""
import json
import math
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm==4.7.0"], check=True)
import numpy as np  # noqa: E402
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
E = forecast.PCT_EDGES
out = {"notes": notes, "fee": fee}


def band(p):
    return np.clip(np.searchsorted(E, p, side="left") - 1, 0, len(E) - 2)


def judge(x, lo, hi):
    t = x.t.to_numpy()
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    inside = (t >= lo) & (t <= hi)
    miss = np.where(t < lo, lo - t, np.where(t > hi, t - hi, 0.0))
    mo = pd.Series(inside, index=x.index.get_level_values("date").to_period("M")).groupby(level=0).mean() * 100
    return {"n": int(len(t)), "cover": round(float(inside.mean() * 100), 1),
            "month_dev": round(float(np.mean(np.abs(mo - 80))), 1), "months_off": round(float(np.mean((mo < 70) | (mo > 90)) * 100), 1),
            "width": round(float(np.mean(hi - lo) * 100), 2), "iscore": round(float(np.mean(hi - lo + 10 * miss) * 100), 2)}


for h in (5, 1):
    te = max(got[h], key=lambda x: x[1])[0]
    T = pd.DataFrame({s: pd.Series(referee.raw(f, h), index=f.index) for s, f in fr.items()}).sort_index()
    d = te[["pct", "sig"]].copy()
    k = d["sig"].to_numpy() * math.sqrt(h)
    d["c"] = K.stack(future_stack=True).reindex(d.index).to_numpy()
    d["t"] = T.stack(future_stack=True).reindex(d.index).to_numpy() - d["c"]
    d["k"] = k
    d["rk"] = d.groupby(level="date")["pct"].rank(ascending=False, method="first")
    d = d.dropna(subset=["t", "c", "k"])
    d["b"] = band(d["pct"].to_numpy())
    d["z"] = d["t"] / d["k"]
    yr = d.index.get_level_values("date").year.to_numpy()
    dt = d.index.get_level_values("date")
    for c in ("lo", "mid", "hi"):
        d[c] = np.nan
    for y in sorted(set(yr)):
        pr = d[(yr >= y - 3) & (yr < y) & (dt < pd.Timestamp(f"{y}-01-01") - pd.Timedelta(days=30))]
        if len(pr) < 5000:
            continue
        for b in range(len(E) - 1):
            q = pr[pr.b == b]
            m = (yr == y) & (d.b.to_numpy() == b)
            if len(q) < 300 or not m.any():
                continue
            z10, z50, z90 = np.quantile(q.z, [0.1, 0.5, 0.9])
            d.loc[m, "lo"], d.loc[m, "mid"], d.loc[m, "hi"] = z10 * d.loc[m, "k"], z50 * d.loc[m, "k"], z90 * d.loc[m, "k"]
    d = d.dropna(subset=["lo"]).sort_index(level="date")
    up, dn = (d.hi - d.mid).clip(lower=1e-6), (d.mid - d.lo).clip(lower=1e-6)
    d["u"] = np.where(d.t >= d.mid, (d.t - d.mid) / up, (d.mid - d.t) / dn)
    nights = np.sort(d.index.get_level_values("date").unique())
    lag = h + 2
    by = d.groupby(level="date")
    U = {n: g.u.to_numpy() for n, g in by}
    M = {n: float(np.mean(g.u.to_numpy() > 1)) for n, g in by}
    arms = {}
    for W in (20, 60, 120):
        m = {}
        for i, n in enumerate(nights):
            j0, j1 = max(0, i - lag - W), i - lag
            if j1 <= j0:
                continue
            v = np.concatenate([U[nights[j]] for j in range(j0, j1)])
            m[n] = float(np.quantile(v, 0.8)) if len(v) > 300 else np.nan
        arms[f"roll{W}"] = m
    arms["half60"] = {n: 1 + (v - 1) / 2 for n, v in arms["roll60"].items()}
    a, ma = 0.2, {}
    for i, n in enumerate(nights):
        ma[n] = a
        if i - lag >= 0:
            a = float(np.clip(a + 0.005 * (0.2 - M[nights[i - lag]]), 0.02, 0.6))
    dd = d.index.get_level_values("date")
    res = {}
    keep = np.isfinite(pd.Series(arms["roll120"]).reindex(dd).to_numpy())
    x0 = d[keep]
    yr0 = x0.index.get_level_values("date").year.to_numpy()
    for part, sel in (("seen", yr0 < 2024), ("sealed", yr0 >= 2024)):
        for grp, g2 in (("all", np.ones(len(x0), bool)), ("top10", x0.rk.to_numpy() <= 10)):
            x = x0[sel & g2]
            n_ = x.index.get_level_values("date")
            r = {"now": judge(x, x.lo, x.hi)}
            for nm, mp in arms.items():
                mm = pd.Series(mp).reindex(n_).to_numpy()
                r[nm] = judge(x, x.mid - mm * (x.mid - x.lo), x.mid + mm * (x.hi - x.mid))
            # aci on the level: widen both sides by the ratio of the normal quantile at 1-a/2 to the one at 0.9
            from statistics import NormalDist
            zq = NormalDist().inv_cdf
            ra = pd.Series(ma).reindex(n_).to_numpy()
            f_ = np.array([zq(1 - v / 2) / zq(0.9) for v in ra])
            r["aci"] = judge(x, x.mid - f_ * (x.mid - x.lo), x.mid + f_ * (x.hi - x.mid))
            res[f"{part}_{grp}"] = r
    out[str(h)] = res
    last = d.index.get_level_values("date").max()
    out[f"m_now{h}"] = {nm: round(float(mp.get(last, np.nan)), 3) for nm, mp in arms.items()}
    print(h, json.dumps(res), flush=True)
save("aci.json", out)

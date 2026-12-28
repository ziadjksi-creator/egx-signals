"""2.86 study (28 Dec 2026, «اي ممكن تحسنه فالتنبؤ وال نسب واعمله»). Written down before it was run.

The forecast's numbers (the 8-in-10 range, «يطلع X من 10», «+5% في X من 10») are calibrated on the close-to-close move, and the
studies show they are honest for that move (80% range holds ~80%). But nobody can buy at the pick night's close: the program's
referee prices a trade at the average (H+L+C)/3 of the next session and sells at the average h sessions later, after Thndr's
fee and the price gap. Question: are the shown numbers honest for what a person really gets? And does a range and chances
fitted the same way (per place in the night's ranking, on the last 3 judged years, scaled by the stock's own swing) but on the
tradeable after-cost move tell the truth better?
Judged per horizon (1, 5, 20 sessions) on the tradeable after-cost move: how often it lands inside the shown 80% range, the
said chance vs the real share that made money, the said +5% chance vs the real share, and the middle number vs the real middle.
Chosen on 2019-2023; 2024 onward reported apart. Everything also for the night's first 10 (what فيلدي and أقوى 10 show)."""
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
BIG = forecast.BIG / 100
E = forecast.PCT_EDGES
out = {"notes": notes, "fee": fee}


def band(p):
    return np.clip(np.searchsorted(E, p, side="left") - 1, 0, len(E) - 2)


for h in (1, 5, 20):
    te = max(got[h], key=lambda x: x[1])[0]
    T = pd.DataFrame({s: pd.Series(referee.raw(f, h), index=f.index) for s, f in fr.items()}).sort_index()
    d = te[["pct", "sig", "q10", "q50", "q90", "p_up", "p_big"]].copy()
    k = d["sig"].to_numpy() * math.sqrt(h)
    d["lo"], d["mid"], d["hi"] = d.q10 * k, d.q50 * k, d.q90 * k
    d["c"] = K.stack(future_stack=True).reindex(d.index).to_numpy()
    d["t"] = T.stack(future_stack=True).reindex(d.index).to_numpy() - d["c"]
    d["k"] = k
    d["rk"] = d.groupby(level="date")["pct"].rank(ascending=False, method="first")
    d = d.dropna(subset=["t", "lo", "hi", "c"])
    d["b"] = band(d["pct"].to_numpy())
    d["z"] = d["t"] / d["k"]
    yr = d.index.get_level_values("date").year.to_numpy()
    dt = d.index.get_level_values("date")
    # the new numbers: per band, from the 3 years before (rows known 30 days before the year starts)
    for c in ("nlo", "nmid", "nhi", "nwin", "nbig"):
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
            d.loc[m, "nlo"] = z10 * d.loc[m, "k"]
            d.loc[m, "nmid"] = z50 * d.loc[m, "k"]
            d.loc[m, "nhi"] = z90 * d.loc[m, "k"]
            d.loc[m, "nwin"] = float((q.t > 0).mean())
            d.loc[m, "nbig"] = float((q.t >= BIG).mean())
    d = d.dropna(subset=["nlo"])
    yr = d.index.get_level_values("date").year.to_numpy()

    def judge(x):
        t = x.t.to_numpy()
        win, big = (t > 0).astype(float), (t >= BIG).astype(float)
        o = {"n": int(len(x)), "real_win": round(win.mean() * 100, 1), "real_big": round(big.mean() * 100, 1),
             "real_mid": round(float(np.median(t)) * 100, 2)}
        for tag, lo, hi, mid, pw, pb in (("now", x.lo, x.hi, x.mid - x.c, x.p_up, x.p_big), ("new", x.nlo, x.nhi, x.nmid, x.nwin, x.nbig)):
            lo, hi, mid, pw, pb = (np.asarray(v, float) for v in (lo, hi, mid, pw, pb))
            o[tag] = {"cover80": round(float(np.mean((t >= lo) & (t <= hi))) * 100, 1),
                      "below": round(float(np.mean(t < lo)) * 100, 1), "above": round(float(np.mean(t > hi)) * 100, 1),
                      "said_win": round(float(pw.mean()) * 100, 1), "said_big": round(float(pb.mean()) * 100, 1),
                      "said_mid": round(float(np.median(mid)) * 100, 2),
                      "brier_win": round(float(np.mean((pw - win) ** 2)), 4), "brier_big": round(float(np.mean((pb - big) ** 2)), 4),
                      "mae_mid": round(float(np.mean(np.abs(t - mid))) * 100, 3)}
            fq = pd.qcut(pd.Series(pw).rank(method="first"), 5, labels=False).to_numpy()
            o[tag]["win_rel"] = [[round(float(pw[fq == j].mean()) * 100, 1), round(float(win[fq == j].mean()) * 100, 1)] for j in range(5)]
        return o

    res = {}
    for part, sel in (("seen", yr < 2024), ("sealed", yr >= 2024)):
        x = d[sel]
        res[part] = {"all": judge(x), "top10": judge(x[x.rk <= 10]), "top1": judge(x[x.rk <= 1])}
    out[str(h)] = res
    print(h, json.dumps(res), flush=True)
    # the bands fitted on the last 3 years, as tonight's would be
    last = d[yr >= max(yr) - 2]
    out[f"bands{h}"] = [{"b": int(b), "n": int(len(q)), "z": [round(float(v), 4) for v in np.quantile(q.z, [0.1, 0.5, 0.9])],
                         "win": round(float((q.t > 0).mean()), 4), "big": round(float((q.t >= BIG).mean()), 4)}
                        for b, q in last.groupby("b") if len(q) >= 300]
save("calib.json", out)

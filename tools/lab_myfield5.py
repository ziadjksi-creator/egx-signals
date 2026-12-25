"""2.59 study (فيلدي, 25 Dec: «ركز علي تطوير فيلدي»): not which stock, but how to hold it. The pick stays the 2.54.1
switch rule (first place on the 5-session LightGBM ranking; in a falling market the first of those already in the top 10%
the night before). For each daily main pick (and the backup) it compares ways to hold and exit, out of sample 2019-2026:
hold 1 / 3 / 5 / 10 sessions; the app's own stop (1.5 ATR) and target (2.5 ATR, at most 10%) inside 5 or 10 sessions;
stop only; a trailing stop; buying at the next session's open instead of the close; splitting the money between the
main and the backup; and staying in cash on falling-market days. Each trade pays the real round-trip cost. Judged
against the average stock over the same days, per trade and per 5 sessions held."""
import json
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm==4.7.0"], check=True)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lab_common import frames, save  # noqa: E402
from engine import costs, forecast, nextday  # noqa: E402

fr, notes = frames(fresh=False)
fee = round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3) / 100
X0 = nextday.features(fr)
keep = {}
forecast.study(fr, fee_rt_pct=fee * 100, X=X0, keep=keep)
k5 = next(k for k in keep if k[0] == 5 and k[1] == "lgbm")
D = pd.DataFrame({"s5": keep[k5]["score"]}).dropna()
D["r5"] = D.groupby(level="date")["s5"].rank(pct=True)

C = pd.DataFrame({s: f["close"] for s, f in fr.items()}).sort_index()
O = pd.DataFrame({s: f["open"] for s, f in fr.items()}).reindex(C.index)
Hh = pd.DataFrame({s: f["high"] for s, f in fr.items()}).reindex(C.index)
Ll = pd.DataFrame({s: f["low"] for s, f in fr.items()}).reindex(C.index)
pc = C.shift(1)
TR = pd.concat([(Hh - Ll), (Hh - pc).abs(), (Ll - pc).abs()]).groupby(level=0).max()
ATR = TR.rolling(14).mean()
mret = C.pct_change(fill_method=None).clip(-0.25, 0.25).mean(axis=1).fillna(0)
mk = (1 + mret).cumprod()
bull = mk > mk.rolling(50).mean()
idx = {d: i for i, d in enumerate(C.index)}
N = len(C.index)


def mkt(i0, i1):
    return float(mk.iloc[i1] / mk.iloc[i0] - 1)


def trade(s, d, how):
    """(stock return net of cost, market return over the same days, sessions held) or None."""
    i = idx.get(d)
    if i is None or i + 11 >= N:
        return None
    c0 = C[s].iloc[i]
    if not np.isfinite(c0) or c0 <= 0:
        return None
    if how.startswith("hold"):
        h = int(how[4:])
        c1 = C[s].iloc[i + h]
        return (c1 / c0 - 1 - fee, mkt(i, i + h), h) if np.isfinite(c1) else None
    if how == "open5":
        o1, c1 = O[s].iloc[i + 1], C[s].iloc[i + 5]
        return (c1 / o1 - 1 - fee, mkt(i, i + 5), 5) if np.isfinite(o1) and np.isfinite(c1) and o1 > 0 else None
    a = ATR[s].iloc[i]
    if not np.isfinite(a):
        return None
    stop, tgt = c0 - 1.5 * a, c0 + min(2.5 * a, 0.10 * c0)
    H = 10 if how.endswith("10") else 5
    use_t = how.startswith("st") and not how.startswith("stoponly")
    trail = how.startswith("trail")
    hi = c0
    for k in range(1, H + 1):
        lo, hh, cc = Ll[s].iloc[i + k], Hh[s].iloc[i + k], C[s].iloc[i + k]
        if not (np.isfinite(lo) and np.isfinite(hh) and np.isfinite(cc)):
            return None
        if trail:
            stop = max(stop, hi - 1.5 * a)
        if lo <= stop:                                   # stop first when both are touched the same day
            return (stop / c0 - 1 - fee, mkt(i, i + k), k)
        if use_t and hh >= tgt:
            return (tgt / c0 - 1 - fee, mkt(i, i + k), k)
        hi = max(hi, cc)
    return (C[s].iloc[i + H] / c0 - 1 - fee, mkt(i, i + H), H)


dates = sorted(set(D.index.get_level_values("date")))
picks, prev = [], None
for d in dates:
    x = D.xs(d, level="date")
    if len(x) < 20:
        continue
    order = x["r5"].sort_values(ascending=False).index.tolist()
    up = bool(bull.get(d, False))
    if prev is not None:
        o = order
        if not up:
            ok = [s for s in order if prev.get(s, 0) >= 0.9]
            o = ok if len(ok) >= 2 else order
        picks.append((d, o[0], o[1], up))
    prev = x["r5"].to_dict()

HOWS = ["hold1", "hold3", "hold5", "hold10", "open5", "st5", "st10", "stoponly5", "trail10"]


def summ(rows):
    R = pd.DataFrame(rows, columns=["d", "r", "m", "h", "up"])
    if not len(R):
        return {}
    R["x"] = R.r - R.m
    yrs = R.groupby(pd.DatetimeIndex(R.d).year)["x"].mean() * 100
    per5 = R.x.mean() / R.h.mean() * 5 * 100
    return {"n": int(len(R)), "ret": round(float(R.r.mean() * 100), 3), "x": round(float(R.x.mean() * 100), 3),
            "x_per5": round(float(per5), 3), "beat": round(float((R.x > 0).mean() * 100), 1),
            "bad5": round(float((R.r < -0.05).mean() * 100), 1), "days": round(float(R.h.mean()), 2),
            "worst": round(float(R.r.min() * 100), 1), "pos_years": int((yrs > 0).sum()), "of_years": int(len(yrs)),
            "years": {str(y): round(float(v), 2) for y, v in yrs.items()},
            "bear_ret": round(float(R[~R.up].r.mean() * 100), 3) if (~R.up).any() else None,
            "bull_ret": round(float(R[R.up].r.mean() * 100), 3) if R.up.any() else None}


out = {"notes": notes, "fee_rt_pct": round(fee * 100, 3), "picks": len(picks)}
for who, col in (("main", 1), ("backup", 2)):
    for how in HOWS:
        rows = []
        for p in picks:
            t = trade(p[col], p[0], how)
            if t:
                rows.append((p[0], t[0], t[1], t[2], p[3]))
        out[f"{who}_{how}"] = summ(rows)
        print(who, how, json.dumps(out[f"{who}_{how}"]), flush=True)
# split the money between main and backup, 5 sessions
rows = []
for p in picks:
    a, b = trade(p[1], p[0], "hold5"), trade(p[2], p[0], "hold5")
    if a and b:
        rows.append((p[0], (a[0] + b[0]) / 2, a[1], 5, p[3]))
out["split_hold5"] = summ(rows)
print("split", json.dumps(out["split_hold5"]), flush=True)
# cash on falling-market days: the main pick only on rising days (cash = 0 return, market still moves)
rows = []
for p in picks:
    t = trade(p[1], p[0], "hold5")
    if t:
        rows.append((p[0], t[0] if p[3] else 0.0, t[1], 5, p[3]))
out["main_cash_in_bear"] = summ(rows)
print("cash_bear", json.dumps(out["main_cash_in_bear"]), flush=True)
save("myfield5.json", out)

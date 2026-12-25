"""2.62.0 study (25 Dec 2026): what is left of every edge at a price a person can really get, and the paper book built on it.

The feed's "open" equals the previous close on ~80% of liquid EGX stock-days, so every test that bought "at the next open" bought
at yesterday's close. Here a trade is priced at the next session's average, (high + low + close) / 3 (engine/fair.py).
  1. the pattern system chosen as it chooses today, traded at the fair price (engine/fair.pattern_test),
  2. the daily list (engine/forecast.day_by_capital, which now uses the fair price),
  3. the 5-session ranking: production, and a model aimed at fair price -> fair price (engine/book.py's target), walk-forward
     2019-2026 on years never trained on, as a 5,000 EGP account under engine/book.py's rules and their neighbours.
Pre-registered bar for (3): the middle setup beats the fund and the market; still beats the fund at 0.3% a side; up in 6 of 8
years; better than 95% of random books with the same rules; and a setup picked each year from the earlier years beats both.
Result on 25 Dec: all met except the last (beat the fund, not the market), so it runs on paper only. 10 rankings x 8 setups were
tried in the session's own runs; this script repeats the two that matter."""
import itertools
import json
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm==4.7.0", "numba"], check=True)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numba import njit  # noqa: E402

from lab_common import frames, save  # noqa: E402
import research_run as rr  # noqa: E402
from engine import book, corp, costs, fair, forecast, knowledge, nextday, overfit, strategy  # noqa: E402

fr, notes = frames(fresh=False)
fr = {s: corp.adjust(f[~f.index.duplicated()])[0] for s, f in fr.items()}
out = {"notes": notes, "stale_open_pct": fair.stale_open_pct(fr)}

# 1. the pattern system
S = []
for s, f in fr.items():
    try:
        S.append(knowledge.prepare(s, f))
    except Exception:  # noqa: BLE001
        pass
S = [x for x in S if int(knowledge.jump_mask(x["open"], x["close"]).sum()) < knowledge.BAD_JUMPS]
mkt = knowledge.market(S)
kb = knowledge.build_kb(S, mkt)
out["patterns"] = fair.pattern_test(S, mkt, kb, rr.year_kbs(S, mkt, kb), rr._real, rr.wf_summary, 5000, 2, strategy.FEE_PCT_PER_SIDE,
                                    mkt["ew"].index[-1])
print("patterns", json.dumps({k: v for k, v in out["patterns"].items() if k != "walk_forward"}, default=float), flush=True)

# 2 and 3. the rankings
X = nextday.features(fr)
keep = {}
rep = forecast.study(fr, X=X, keep=keep)[1]
out["daily"] = {c: v["all"] for c, v in ((rep.get("day") or {}).get("caps") or {}).items()}
print("daily list", json.dumps(out["daily"]), flush=True)
X = forecast.add_targets(X, fr)
X["y"] = book.target(fr, X.index)
D, ud = X.index.get_level_values("date"), np.sort(X.index.get_level_values("date").unique())
parts = []
forecast._CFG = {**forecast.CFG, **forecast.CFG["by_h"][5]}
for yr in range(2019, int(pd.Timestamp(ud[-1]).year) + 1):
    cut = ud[np.searchsorted(ud, np.datetime64(f"{yr}-01-01")) - forecast.EMBARGO - book.H - 1]
    tr = X[(D < cut) & X["y"].notna() & X["z1"].notna()].iloc[-forecast.MAX_TRAIN:]
    age = (cut - tr.index.get_level_values("date").values).astype("timedelta64[D]").astype(float) / 365.0
    m = forecast.fit_lgbm(tr[forecast.cols()].to_numpy(), tr["y"].to_numpy(), 0.5 ** (age / 2.0))
    te = X[D.year == yr]
    parts.append(pd.Series(forecast.predict(m, te[forecast.cols()].to_numpy()), index=te.index))
    print(yr, len(te), flush=True)
fairs = pd.concat(parts)
prod = keep[(5, "lgbm")]["score"]

P = {k: nextday._panel(fr, k) for k in ("close", "high", "low", "volume")}
C = P["close"]
Hh, Ll, V = (P[k].reindex(C.index) for k in ("high", "low", "volume"))
pc = C.ffill().shift(1)
jump = (C / pc - 1).abs() > book.JUMP
scale = (C / pc).where(jump, 1.0).fillna(1.0)[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
elig = ((C * V).rolling(20, min_periods=10).mean().rank(axis=1, pct=True) >= book.LIQ) & (C >= 1)
move = (C / pc - 1).where(elig.shift(1).fillna(False).astype(bool)).clip(-.25, .25).mean(axis=1).fillna(0)
idx = (1 + move).cumprod()
ON = (idx > idx.rolling(book.MA).mean()).to_numpy()
LIM = nextday._limits(C, Hh)[1].ffill().fillna(0.1).to_numpy()
A = ((Hh + Ll + C) / 3 * scale).to_numpy()
CC = (C * scale).to_numpy()
PC = pd.DataFrame(CC).ffill().shift(1).to_numpy()
VV = V.fillna(0).to_numpy()
cost = njit(lambda v: costs.FIXED_EGP + v * costs.VAR_PCT / 100 + min(max(v * costs.FRA_PCT / 100, costs.FRA_MIN_EGP), costs.FRA_MAX_EGP))


@njit
def sim(A, CC, VV, PC, LIM, R, ON, cap, k, out_r, slip, top, hmin, hmax, gap):
    n, m = CC.shape
    cash, eq = cap, np.full(n, cap)
    sy, sh, ed, lp, paid = np.full(k, -1), np.zeros(k), np.zeros(k, np.int64), np.zeros(k), np.zeros(k)
    rets = []
    for d in range(1, n):
        for i in range(k):
            s = sy[i]
            if s < 0:
                continue
            r, held = R[d - 1, s], d - ed[i]
            go = held >= hmax or (held >= hmin and r == r and r < out_r) or not ON[d - 1]
            if go and VV[d, s] > 0 and A[d, s] > 0 and not A[d, s] <= PC[d, s] * (1 - 0.95 * LIM[d, s]):
                v = A[d, s] * (1 - slip) * sh[i]
                cash += v - cost(v)
                rets.append((v - cost(v)) / paid[i] - 1)
                sy[i] = -1
        val = cash
        for i in range(k):
            if sy[i] >= 0:
                val += lp[i] * sh[i]
        if ON[d - 1]:
            order = np.argsort(-np.where(np.isnan(R[d - 1]), -1.0, R[d - 1]))
            for i in range(k):
                if sy[i] >= 0:
                    continue
                for s in order:
                    if not R[d - 1, s] >= top:
                        break
                    if (sy == s).any() or not (VV[d, s] > 0 and A[d, s] > 0 and PC[d, s] > 0) or A[d, s] / PC[d, s] - 1 >= min(gap, 0.9 * LIM[d, s]):
                        continue
                    p = A[d, s] * (1 + slip)
                    q = np.floor(min(val / k, cash) / p)
                    while q > 0 and q * p + cost(q * p) > cash:
                        q -= 1
                    if q <= 0 or q * p < 300:
                        continue
                    paid[i] = q * p + cost(q * p)
                    cash -= paid[i]
                    sy[i], sh[i], ed[i], lp[i] = s, q, d, p
                    break
        e = cash
        for i in range(k):
            if sy[i] >= 0:
                if VV[d, sy[i]] > 0:
                    lp[i] = CC[d, sy[i]]
                e += lp[i] * sh[i]
        eq[d] = e
    return eq, rets


a = C.index.searchsorted(pd.Timestamp("2019-01-01")) - 1
years = (C.index[-1] - C.index[a]).days / 365.25


def run(R, k=book.K, out_r=book.OUT, slip=0.001):
    e, r = sim(A[a:], CC[a:], VV[a:], PC[a:], LIM[a:], R[a:], ON[a:], book.CAP, k, out_r, slip, book.TOP, book.HMIN, book.HMAX, book.GAP)
    e = pd.Series(e, index=C.index[a:])
    y = e.groupby(e.index.year).last()
    y = ((y / y.shift(1).fillna(book.CAP) - 1) * 100).loc[2019:].round(1)
    return {"cagr": round(((e.iloc[-1] / book.CAP) ** (1 / years) - 1) * 100, 1), "dd": round(float((e / e.cummax() - 1).min() * 100), 1),
            "trades": len(r), "avg": round(float(np.mean(r) * 100), 2) if len(r) else None, "years": {str(i): float(v) for i, v in y.items()}}


def rank(score):
    return score.unstack().reindex(index=C.index, columns=C.columns).where(elig).rank(axis=1, pct=True).to_numpy()


m_ = (1 + move.iloc[a + 1:]).cumprod()
f_ = (1 + pd.Series(overfit.cash_monthly([str(x)[:7] for x in C.index[a + 1:]]).to_numpy())) ** (1 / 21)
out["market_cagr"], out["fund_cagr"] = (round((float(x) ** (1 / years) - 1) * 100, 1) for x in (m_.iloc[-1], f_.prod()))
out["books"] = {}
for name, sc in (("production", prod), ("fair", fairs)):
    R = rank(sc)
    for k, o, sl in itertools.product((2, 3), (0.5, 0.8), (0.001, 0.003)):
        out["books"][f"{name}_k{k}_out{o}_slip{sl}"] = r = run(R, k, o, sl)
        print(name, k, o, sl, json.dumps(r), flush=True)
rng = np.random.default_rng(1)
R, el = rank(fairs), np.where(elig, 1.0, np.nan)
luck = [run(np.where((rng.random(R.shape) < 0.25) & (R >= book.TOP), 0.55, R))["cagr"] for _ in range(80)]
rnd = [run(pd.DataFrame(rng.random(R.shape) * el).rank(axis=1, pct=True).to_numpy())["cagr"] for _ in range(200)]
out["luck"], out["random"] = ([round(float(q), 1) for q in np.quantile(x, (0.1, 0.5, 0.9))] for x in (luck, rnd))
print({k: out[k] for k in ("market_cagr", "fund_cagr", "luck", "random", "stale_open_pct")})
save("book.json", out)

"""2.66.0 study (25 Dec 2026) behind «فلوسك الحقيقية»: the owner puts his whole capital in now. What limits the damage?

The forecast book (engine/book.py) is replayed with its own rules on 2019-2026, years never trained on, as one account split between
the book and a money-market fund. Everything was written down before each step, and every decision is read in WEAK: the ranking is
blurred until it earns about 20% a year (the honest forward test's 21.8%), with 0.3% a side, a quarter of the names unavailable, 40 draws.
  1. share of the account in the book (100/75/50/33/25%) x 2/3/4 places. Rule: the largest share whose 1-in-20 deepest fall within a year
     stays above -15%. 50% gives -12.5%, 75% -21.5%, 100% -29.9%. Chosen: 50% with the book's own 2 places.
  2. a temporary brake at 8/12/16/20% under the peak and a stop at 8/12% per stock, 14 settings at two shares. Bar: 2 points better in that
     fall. The best was 1.3 points; at the full share the middle result fell by up to two thirds. None is used.
  3. a final exit line at 8/10/12/15% under the money put in. BROKEN = noise instead of the ranking. Rule: the tightest line WEAK touches by
     mistake in at most 1 of 10 years. 10% (9.2 of 100); in BROKEN the worst 1 in 20 after a year is -9.5% instead of -18.0%.
  4. starting while the market is under its average, as it was that day: buying anyway against waiting, 50% share, after 63 sessions:
     worst 1 in 20 -12.1% against -4.0%, middle 1.5% against 1.6%. Waiting costs nothing.
  5. (2.67.0) small accounts: at 1,000 / 2,000 / 3,000 / 4,000 EGP the book beats the fund after a year in 4 / 41 / 48 / 52 of 100.
The windows start on every session and overlap, and the stocks that left the exchange are missing, so real life can be worse than this."""
import json
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm==4.7.0", "numba"], check=True)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numba import njit  # noqa: E402

from lab_common import frames, save  # noqa: E402
from engine import book, corp, costs, forecast, nextday, overfit  # noqa: E402

DRAWS, HZ = 40, (21, 63, 126, 252)


def _cost_py(v):
    return costs.FIXED_EGP + v * costs.VAR_PCT / 100 + min(max(v * costs.FRA_PCT / 100, costs.FRA_MIN_EGP), costs.FRA_MAX_EGP)


_cost = njit(_cost_py)


def scores(fr):
    """engine/book.py's own model, trained each year on the years before it (as in tools/lab_book.py)."""
    X = forecast.add_targets(nextday.features(fr), fr)
    X["y"] = book.target(fr, X.index)
    D, ud = X.index.get_level_values("date"), np.sort(X.index.get_level_values("date").unique())
    forecast._CFG, parts = {**forecast.CFG, **forecast.CFG["by_h"][5]}, []
    for yr in range(2019, int(pd.Timestamp(ud[-1]).year) + 1):
        cut = ud[np.searchsorted(ud, np.datetime64(f"{yr}-01-01")) - forecast.EMBARGO - book.H - 1]
        tr = X[(D < cut) & X["y"].notna() & X["z1"].notna()].iloc[-forecast.MAX_TRAIN:]
        age = (cut - tr.index.get_level_values("date").values).astype("timedelta64[D]").astype(float) / 365.0
        m = forecast.fit_lgbm(tr[forecast.cols()].to_numpy(), tr["y"].to_numpy(), 0.5 ** (age / 2.0))
        te = X[D.year == yr]
        parts.append(pd.Series(forecast.predict(m, te[forecast.cols()].to_numpy()), index=te.index))
        print(yr, len(te), flush=True)
    return pd.concat(parts)


@njit(cache=False)
def sim6(P, C, V, PC, T, R, ON, FUND, cap, k, expo, brake, cool, stop, slip, out_rank, top, hmin, hmax, gapmax):
    """account = reserve in the fund + the book's own cash + stocks. P: average price of the session"""
    n, m = C.shape
    cash = cap * expo
    res = cap * (1 - expo)
    sy = np.full(k, -1)
    sh = np.zeros(k)
    ec = np.zeros(k)
    ed = np.zeros(k, np.int64)
    lp = np.zeros(k)
    bp = np.zeros(k)
    eq = np.full(n, cap)
    peak = cap
    off = -1
    nt = 0
    for d in range(1, n):
        t = d - 1
        res *= 1 + FUND[d]
        halt = t < off
        for i in range(k):
            s = sy[i]
            if s < 0:
                continue
            held = d - ed[i]
            r = R[t, s]
            go = (
                held >= hmax
                or (held >= hmin and (not np.isnan(r)) and r < out_rank)
                or ((not ON[t]) and held >= 1)
                or (halt and held >= 1)
                or (stop > 0 and held >= 1 and lp[i] < bp[i] * (1 - stop))
            )
            if go and V[d, s] > 0 and P[d, s] > 0 and not (P[d, s] <= PC[d, s] * (1 - 0.95 * T[d, s])):
                v = P[d, s] * (1 - slip) * sh[i]
                cash += v - _cost(v)
                sy[i] = -1
                nt += 1
        val = cash + res
        flat = True
        for i in range(k):
            if sy[i] >= 0:
                val += lp[i] * sh[i]
                flat = False
        if flat:  # nothing held: the split goes back to the chosen share
            tot = cash + res
            cash = tot * expo
            res = tot * (1 - expo)
        free = 0
        for i in range(k):
            if sy[i] < 0:
                free += 1
        if free > 0 and ON[t] and not halt:
            rr = R[t].copy()
            for j in range(m):
                if np.isnan(rr[j]):
                    rr[j] = -1
            order = np.argsort(-rr)
            for i in range(k):
                if sy[i] >= 0:
                    continue
                for j in range(m):
                    s = order[j]
                    if rr[s] < top:
                        break
                    dup = False
                    for q in range(k):
                        if sy[q] == s:
                            dup = True
                    if dup:
                        continue
                    if not (V[d, s] > 0 and P[d, s] > 0 and PC[d, s] > 0 and not np.isnan(C[d, s])):
                        continue
                    if P[d, s] / PC[d, s] - 1 >= min(gapmax, 0.9 * T[d, s]):
                        continue
                    p = P[d, s] * (1 + slip)
                    w = min(val * expo / k, cash)
                    q = np.floor(w / p)
                    while q > 0 and q * p + _cost(q * p) > cash:
                        q -= 1
                    if q <= 0 or q * p < 300:
                        continue
                    c = q * p + _cost(q * p)
                    cash -= c
                    sy[i] = s
                    sh[i] = q
                    ec[i] = c
                    ed[i] = d
                    lp[i] = p
                    bp[i] = p
                    break
        e = cash + res
        for i in range(k):
            s = sy[i]
            if s < 0:
                continue
            if V[d, s] > 0 and C[d, s] > 0:
                lp[i] = C[d, s]
            e += lp[i] * sh[i]
        eq[d] = e
        if d >= off:
            if e > peak:
                peak = e
            if brake > 0 and e < peak * (1 - brake):
                off = d + cool
                peak = e
    return eq, nt


def panels(fr, sc):
    P = {k: nextday._panel(fr, k) for k in ("close", "high", "low", "volume")}
    C = P["close"]
    Hh, Ll, V = (P[k].reindex(C.index) for k in ("high", "low", "volume"))
    pc = C.ffill().shift(1)
    jump = (C / pc - 1).abs() > book.JUMP
    scale = (C / pc).where(jump, 1.0).fillna(1.0)[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    elig = ((C * V).rolling(20, min_periods=10).mean().rank(axis=1, pct=True) >= book.LIQ) & (C >= 1)
    move = (C / pc - 1).where(elig.shift(1).fillna(False).astype(bool)).clip(-.25, .25).mean(axis=1).fillna(0)
    ix = (1 + move).cumprod()
    z = slice(C.index.searchsorted(pd.Timestamp("2019-01-01")) - 1, None)
    CC = (C * scale).to_numpy()
    fund = (1 + pd.Series(overfit.cash_monthly([str(x)[:7] for x in C.index])).to_numpy()) ** (1 / 21) - 1
    R = sc.unstack().reindex(index=C.index, columns=C.columns).where(elig).rank(axis=1, pct=True).to_numpy()
    return {"P": ((Hh + Ll + C) / 3 * scale).to_numpy()[z], "C": CC[z], "V": V.fillna(0).to_numpy()[z],
            "PC": pd.DataFrame(CC).ffill().shift(1).to_numpy()[z], "T": nextday._limits(C, Hh)[1].ffill().fillna(0.1).to_numpy()[z],
            "R": R[z], "ON": (ix > ix.rolling(book.MA).mean()).to_numpy()[z], "REL": (ix / ix.rolling(book.MA).mean() - 1).to_numpy()[z], "FUND": fund[z], "ix": C.index[z]}


def play(D, R, cap=5000.0, k=book.K, expo=1.0, brake=0.0, stop=0.0, slip=0.003, gate=True):
    on = D["ON"] if gate else np.ones_like(D["ON"])
    return sim6(D["P"], D["C"], D["V"], D["PC"], D["T"], R, on, D["FUND"], cap, k, expo, brake, 20, stop, slip, book.OUT, book.TOP,
                book.HMIN, book.HMAX, book.GAP)[0]


def windows(E, ms, fd):
    """Every start session in ms: chance of a loss, worst 1 in 20, middle, deepest 1-in-20 fall on the way, chance to beat the fund."""
    r = {}
    for h in HZ:
        q, u, b = [], [], []
        for e in E:
            st = np.nonzero(ms[:len(e) - h])[0]
            st = st[st > 0]
            x = e[st + h] / e[st] - 1
            q.append(x)
            b.append(x > fd[st + h] / fd[st] - 1)
            u.append(np.lib.stride_tricks.sliding_window_view(e, h + 1)[st].min(axis=1) / e[st] - 1)
        q, u = np.concatenate(q), np.concatenate(u)
        r[str(h)] = {"loss": round(float((q < 0).mean() * 100)), "bad": round(float(np.percentile(q, 5) * 100), 1),
                     "mid": round(float(np.median(q) * 100), 1), "low": round(float(np.percentile(u, 5) * 100), 1),
                     "fund": round(float(np.concatenate(b).mean() * 100))}
    return r


def exit_line(E, x, fd, h=252):
    """Sold for good at the session after the account is x under the starting money, then the fund. (how often, worst 1 in 20, middle)"""
    F, V = [], []
    for e in E:
        st = np.arange(1, len(e) - h)
        w = np.lib.stride_tricks.sliding_window_view(e, h + 1)[st] / e[st][:, None]
        hit = w < 1 - x
        got = hit.any(axis=1)
        j = np.minimum(np.where(got, hit.argmax(axis=1), h) + 1, h)
        V.append(np.where(got, w[np.arange(len(st)), j] * fd[st + h] / fd[st + j], w[:, -1]))
        F.append(got)
    v = np.concatenate(V) - 1
    return [round(float(np.concatenate(F).mean() * 100), 1), round(float(np.percentile(v, 5) * 100), 1), round(float(np.median(v) * 100), 1)]


def main():
    fr, notes = frames(fresh=False)
    fr = {s: corp.adjust(f[~f.index.duplicated()])[0] for s, f in fr.items()}
    D = panels(fr, scores(fr))
    R, rng, on, every = D["R"], np.random.default_rng(7), D["ON"], np.ones(len(D["ix"]), bool)
    fd, weak, dead = np.cumprod(1 + D["FUND"]), [], []

    def ranked(x):
        return pd.DataFrame(x).rank(axis=1, pct=True).to_numpy(copy=True)
    for _ in range(DRAWS):
        Q = ranked(R + rng.normal(0, .12, R.shape))
        Q[:, rng.random(R.shape[1]) < .25] = np.nan
        weak.append(Q)
        slow = np.repeat(rng.random((R.shape[0] // 8 + 1, R.shape[1])), 8, axis=0)[:R.shape[0]]   # noise that lasts about 8 sessions
        dead.append(ranked(np.where(np.isnan(R), np.nan, slow)))
    yrs = (D["ix"][-1] - D["ix"][0]).days / 365.25
    out = {"notes": notes, "weak_cagr": round(float(np.median([((play(D, Q)[-1] / 5000) ** (1 / yrs) - 1) * 100 for Q in weak])), 1), "share": {}, "brake": {}}
    for cap in (5000.0, 50000.0):
        for k in (2, 3, 4):
            for ex in (1.0, .75, .5, .33, .25):
                out["share"][f"{cap:.0f}|{k}|{ex}"] = r = windows([play(D, Q, cap, k, ex) for Q in weak], every, fd)
                print(cap, k, ex, r["252"], flush=True)
    out["small"] = {f"{c:.0f}": windows([play(D, Q, c, expo=.5) for Q in weak], every, fd) for c in (1000.0, 2000.0, 3000.0, 4000.0)}   # 2.67.0
    for ex in (1.0, .5):
        for br in (0.0, .08, .12, .16, .20):
            for sp in (0.0, .08, .12):
                out["brake"][f"{ex}|{br}|{sp}"] = r = windows([play(D, Q, expo=ex, brake=br, stop=sp) for Q in weak], every, fd)
                print("brake", ex, br, sp, r["252"], flush=True)
    half, broke = [play(D, Q, expo=.5) for Q in weak], [play(D, Q, expo=.5) for Q in dead]
    out["exit"] = {str(x): {"weak": exit_line(half, x, fd), "broken": exit_line(broke, x, fd)} for x in (.08, .10, .12, .15, 9.0)}
    out["down"] = {"wait": windows(half, ~on, fd), "buy": windows([play(D, Q, expo=.5, gate=False) for Q in weak], ~on, fd)}
    out["down"]["buy_all"] = windows([play(D, Q, gate=False) for Q in weak], ~on, fd)
    print(json.dumps({k: out[k] for k in ("weak_cagr", "exit", "down")}))
    save("real.json", out)


if __name__ == "__main__":
    main()

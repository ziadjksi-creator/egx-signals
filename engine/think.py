"""فيلدي بيفكر ألف مرة (2.74.0). Before a pick is shown, the thousand past cases most like it are looked up, and what really
happened to them is told: how many made money after the costs, how many lost 5% or more, the usual and the bad end.

What was tried first (tools/lab_think.py, 28 Dec 2026, chosen on 2019-2023, checked once on 2024-2026), so nobody tries it again:
* choosing by the thousand cases, by a committee of three models, by a second model trained on the best names only, without the
  stocks that ran, or by the lowest risk of the first 2, 3 or 5: none beat the forecast's plain first place;
* only stocks within 10% of their year high: +1.42% a trade before 2024, -0.12% after it. Rejected;
* not buying when the price ran 3% past the pick: worse in both parts. Rejected.
What held in both parts, and is used:
* a 5-session hold hardly pays its own cost. The same picks, looked at again every night and kept while the forecast still has
  them in its better half (after 5 sessions, 15 at most: the paper book's own exit), earned more. `leave` is that rule;
* the thousand cases are honest about risk: where they said more falls, there were more falls. So they are shown, and they
  choose nothing.

The past cases are a small file made by the research run (data/myfield_cases.json.gz); tonight's look-up needs no model."""
import base64
import gzip
import json

import numpy as np
import pandas as pd

from . import referee

N = 1000                  # the cases looked at
H = (5, 10, 15)           # sessions held
HMIN, HMAX, OUT = 5, 15, 0.5
LONG = 40                 # 2.83.0: the limit since 28 Dec 2026, in place of HMAX. See `leave`
LONG_FROM = "2026-12-28"  # the first night whose picks are kept by it; older picks end as they were told, at HMAX
MIN_PCT = 0.7             # a case is one of the forecast's better names of its night
LIB = 60000
EMBARGO = 2
STEADY = 0.10
Q_OUT = 0.5               # outcomes are kept in steps of half a percent
EDGES = np.arange(-20, 20.1, 2.5)      # the page draws every case as a dot over its own result: up to -20%, then steps of 2.5%, then over +20%
F_MAX = np.array([1.5, 1.5, 1.0, 1.0, 0.7, 2.5, 1.0, 0.5])
FULL = 0.5                # a session with under half the usual number of stocks is a hole in the feed, not a day


def panels(frames, index=None):
    """Closes, highs, lows and volumes side by side, on real sessions only."""
    P = {k: pd.DataFrame({s: f[k] for s, f in frames.items()}).sort_index() for k in ("high", "low", "close", "volume")}
    on = (P["volume"] > 0).sum(axis=1)
    usual = on.rolling(60, min_periods=5).median().bfill()
    keep = on.index[(on >= 2) & (on >= FULL * usual)]
    if index is not None:
        keep = keep.intersection(index)
    P = {k: v.loc[keep] for k, v in P.items()}
    P["close"] = P["close"].where(P["volume"] > 0)
    return P


def market(P):
    """The market as فيلدي judges it (myfield.falling): every stock, equal weight, against its own 50-session average."""
    r = P["close"].ffill().pct_change(fill_method=None).where(P["volume"] > 0).clip(-0.3, 0.3)
    m = (1 + r.mean(axis=1).fillna(0)).cumprod()
    return m, m >= m.rolling(50, min_periods=50).mean()


def value(P):
    """What a stock trades in a usual day: the median of 20 sessions, a day without trades counting as nothing."""
    return (P["close"] * P["volume"]).fillna(0).rolling(20, min_periods=10).median()


def feats(P, pct, last=None):
    """What a case is remembered by, all known on the night itself: [date, stock, 8]. pct: the forecast's own percentile."""
    C = P["close"].ffill(limit=5)
    pool = pct.notna()

    def q(x):
        return x.where(pool).rank(axis=1, pct=True)
    m, on = market(P)
    t = [pct * 1.5, q(np.log(C / C.shift(1)).rolling(20, min_periods=15).std()) * 1.5, q(C / C.shift(5) - 1), q(C / C.shift(20) - 1),
         q(value(P)) * 0.7, (C / P["high"].rolling(250, min_periods=100).max()).clip(0.4, 1) * 2.5]
    n = C.shape[1]
    out = [x.to_numpy(float) for x in t]
    for v in (m.pct_change(5).clip(-0.1, 0.1) * 5 + 0.5, on.astype(float) * 0.5):
        out.append(np.repeat(v.to_numpy(float)[:, None], n, 1))
    return np.stack(out if last is None else [x[-last:] for x in out], 2)


def outcomes(P, h):
    """Bought at the next session's average price, sold at the average h sessions later, after the fees and the spread, in %."""
    a = (P["high"] + P["low"] + P["close"]) / 3
    r = a.shift(-1 - h) / a.shift(-1) - 1
    v = value(P)
    return r.where(r.abs() < 0.8) * 100 - pd.DataFrame(referee.cost_pct(v.to_numpy(float)), v.index, v.columns).where(v > 0)


def kept(P, pct, most=LONG):
    """What `leave` made of every ranked stock of every night: (net %, sessions held, index of the sale). NaN and -1 while it is not over."""
    A = ((P["high"] + P["low"] + P["close"]) / 3).to_numpy(float)
    v = value(P).to_numpy(float)
    cost, pc = np.where(v > 0, referee.cost_pct(v), np.nan), pct.to_numpy(float)
    T, n = A.shape
    net, held, sale = np.full((T, n), np.nan), np.full((T, n), np.nan), np.full((T, n), -1)
    for s in range(n):
        q, a = pc[:, s], A[:, s]
        for t in np.where(np.isfinite(q[:T - HMIN - 1]))[0]:
            if not a[t + 1] > 0 or not cost[t, s] > 0:
                continue
            k = next((k for k in range(HMIN, min(most, T - 1 - t) + 1) if k == most or q[t + k] < OUT), None)
            e = None if k is None else next((e for e in range(t + k + 1, T) if a[e] > 0), None)
            if e is None or abs(a[e] / a[t + 1] - 1) > 0.8:
                continue
            net[t, s], held[t, s], sale[t, s] = (a[e] / a[t + 1] - 1) * 100 - cost[t, s], e - t - 1, e
    return net, held, sale


def _pct(score, P):
    S = score.unstack().reindex(index=P["close"].index, columns=P["close"].columns)
    return S.where(P["volume"] > 0).rank(axis=1, pct=True)


def _cases(P, pct, floor=MIN_PCT):
    T, Y = feats(P, pct), np.stack([outcomes(P, h).to_numpy(float) for h in H], 2)
    good = (pct.to_numpy(float) >= floor) & np.isfinite(T).all(2) & np.isfinite(Y).all(2)
    i, j = np.where(good)
    return T, Y, i, T[i, j].astype(np.float32), Y[i, j].astype(np.float32)


def pack(frames, score, seed=7, floor=MIN_PCT, rule=False):
    """The library file: up to LIB cases, a byte a number. floor 0: every stock of every night, for `myfield.ask`.
    rule (2.83.0): also what `leave` made of each case, k sessions held and m net; k 0 = its night is too young to know."""
    P = panels(frames, score.unstack().index)
    pct = _pct(score, P)
    T_, Y_, i, X, Y = _cases(P, pct, floor)
    more = {}
    if rule:
        ok = (pct.to_numpy(float) >= floor) & np.isfinite(T_).all(2) & np.isfinite(Y_).all(2)
        net, held, _ = kept(P, pct)
        young = len(net) - LONG - EMBARGO - 1
        more = {"k": np.where(i < young, np.nan_to_num(held[ok]), 0).clip(0, 250).astype(np.uint8),
                "m": np.clip(np.round(np.nan_to_num(net[ok]) / Q_OUT), -127, 127).astype(np.int8)}
    if len(X) < 5 * N:
        return None
    if len(X) > LIB:
        k = np.sort(np.random.default_rng(seed).choice(len(X), LIB, replace=False))
        i, X, Y = i[k], X[k], Y[k]
        more = {n: v[k] for n, v in more.items()}
    d = P["close"].index
    x = np.clip(np.round(X / F_MAX * 255), 0, 255).astype(np.uint8)
    y = np.clip(np.round(Y / Q_OUT), -127, 127).astype(np.int8)
    return {"v": 1, "n": len(x), "from": str(d[i[0]].date()), "to": str(d[i[-1]].date()), "made": str(d[-1].date()), "h": list(H),
            "x": base64.b64encode(x.tobytes()).decode(), "y": base64.b64encode(y.tobytes()).decode(),
            **{n: base64.b64encode(v.tobytes()).decode() for n, v in more.items()}}


def save(lib, path):
    with open(path, "wb") as f:
        f.write(gzip.compress(json.dumps(lib).encode(), 9, mtime=0))


def load(path):
    try:
        with gzip.open(path) as f:
            d = json.loads(f.read())
        if d.get("v") != 1 or d["h"] != list(H):
            return None
        d["X"] = np.frombuffer(base64.b64decode(d.pop("x")), np.uint8).reshape(d["n"], len(F_MAX)).astype(np.float32) / 255 * F_MAX.astype(np.float32)
        d["Y"] = np.frombuffer(base64.b64decode(d.pop("y")), np.int8).reshape(d["n"], len(H)).astype(np.float32) * Q_OUT
        if "k" in d:
            d["K"] = np.frombuffer(base64.b64decode(d.pop("k")), np.uint8).astype(np.float32)
            d["M"] = np.frombuffer(base64.b64decode(d.pop("m")), np.int8).astype(np.float32) * Q_OUT
        return d
    except (OSError, ValueError, KeyError):
        return None


def stale(path, day, keep=7, rule=False):
    """Is the library missing, unreadable, without what `rule` needs, or more than a week behind `day`?"""
    d = load(path)
    return not d or not d.get("made") or (rule and "K" not in d) or (pd.Timestamp(day) - pd.Timestamp(d["made"])).days >= keep


def near(X, x, n=N):
    d = ((X - x.astype(np.float32)) ** 2).sum(1)
    return np.argpartition(d, n)[:n]


def tell(y):
    """The thousand in plain numbers, per hold."""
    out = {}
    for k, h in enumerate(H):
        v = y[:, k]
        out[str(h)] = {"up": round(100 * float((v > 0).mean())), "bad": round(100 * float((v <= -5).mean())), "good": round(100 * float((v >= 5).mean())),
                       "avg": round(float(v.mean()), 1), "lo": round(float(np.percentile(v, 10)), 1), "hi": round(float(np.percentile(v, 90)), 1)}
    # (a, b] so that a loss of exactly 5% is on the red side and exactly nothing is not a gain, as in `bad` and `up`
    out["10"]["d"] = np.bincount(np.digitize(y[:, H.index(10)], EDGES, right=True), minlength=len(EDGES) + 1).tolist()
    return out


def tell_rule(k, m):
    """The same thousand kept by `leave`: how many made money, the average, and how long they were held."""
    ok = k > 0
    if ok.sum() < N * 0.7:
        return None
    k, m = k[ok], m[ok]
    return {"up": round(100 * float((m > 0).mean())), "bad": round(100 * float((m <= -5).mean())), "avg": round(float(m.mean()), 1),
            "held": round(float(k.mean()), 1), "h25": int(np.percentile(k, 25)), "h75": int(np.percentile(k, 75))}


def tonight(lib, frames, ranks, syms, cuts=None):
    """{sym: {"n": 1000, "h": {...}, "risk": low/mid/high}} for tonight's picks. ranks: {sym: place in the forecast}, 1 the best."""
    if not lib or not ranks or lib["n"] < 5 * N:
        return {}
    P = panels({s: f.iloc[-320:] for s, f in frames.items() if len(f)})
    C = P["close"]
    if len(C) < 60:
        return {}
    n = len(ranks)
    pct = pd.DataFrame(np.nan, C.index, C.columns)
    for s, r in ranks.items():
        if s in pct.columns:
            pct.iat[len(pct) - 1, pct.columns.get_loc(s)] = 1 - (r - 1) / n
    T = feats(P, pct, last=1)[0]
    out = {}
    for s in syms:
        if s not in C.columns or not np.isfinite(T[C.columns.get_loc(s)]).all():
            continue
        i = near(lib["X"], T[C.columns.get_loc(s)])
        t = tell(lib["Y"][i])
        out[s] = {"n": N, "of": lib["n"], "h": t, "risk": level(t["5"]["bad"], cuts)}
        if "K" in lib:
            out[s]["rule"] = tell_rule(lib["K"][i], lib["M"][i])
    return out


def level(bad, cuts):
    if not cuts:
        return None
    return "low" if bad <= cuts[0] else "high" if bad > cuts[1] else "mid"


def leave(pcts, most=HMAX):
    """When a pick is let go, `most` sessions at the latest. 2.83.0: 7 limits were compared for the owner's picks (booked the way a person
    would, tools/lab_duo.py): 40 in place of 15 was better before 2024 and after it (+1.0 -> +2.0% and +2.9 -> +4.1% a trade after costs), in
    every one of the 8 years, for 14 sessions a trade instead of 10 and a few more falls of 10%. The paper book keeps its own 15. pcts: the forecast's percentile of it on the nights after the pick (index 0 = the night after), None when
    not ranked. Returns (night, why) with night counted from 1, or None while it is kept. The sale is in the session after that night."""
    for k in range(HMIN, most + 1):
        if k > len(pcts):
            return None
        if k == most:
            return k, "max"
        p = pcts[k - 1]
        if p is not None and p < OUT:
            return k, "rank"
    return None


# ---------- the study, run again every night by the research run ----------
def picks(P, score):
    """The main and the backup of every past night, by the rule on the page (myfield.pick)."""
    S = score.unstack().reindex(index=P["close"].index, columns=P["close"].columns).where(P["volume"] > 0)
    rk = S.rank(axis=1, ascending=False, method="first")
    lock = P["close"] / P["close"].ffill().shift(1) - 1 >= 0.09
    n = S.notna().sum(axis=1)
    _, on = market(P)
    was = rk.shift(1).le((n.shift(1) * STEADY).round().clip(lower=1), axis=0)
    a = rk.where(~lock).to_numpy(float)
    b = rk.where(~lock & was).to_numpy(float)
    a, b = np.where(np.isnan(a), 1e9, a), np.where(np.isnan(b), 1e9, b)
    main = a.argmin(1)
    st = (~on.to_numpy(bool)) & ((b < 1e9).sum(1) >= 2)
    main = np.where(st, b.argmin(1), main)
    a2 = a.copy()
    a2[np.arange(len(a)), main] = 1e9
    ok = n.to_numpy() >= 20
    return np.where(ok, main, -1), np.where(ok & (a2.min(1) < 1e9), a2.argmin(1), -1)


def _walk(P, J, pct, mode, nights, mkt):
    """Every pick of `nights` held as `mode` says: [night, net %, net over the market %, sessions held]."""
    A = ((P["high"] + P["low"] + P["close"]) / 3).to_numpy(float)
    v = value(P)
    cost = np.where(v > 0, referee.cost_pct(v.to_numpy(float)), np.nan)
    pc, n, out = pct.to_numpy(float), len(A), []
    for t in nights:
        s = J[t]
        if s < 0 or t + 1 >= n or not A[t + 1, s] > 0 or not cost[t, s] > 0:
            continue
        if mode in ("review", "long"):
            most = HMAX if mode == "review" else LONG
            x = leave([None if np.isnan(p) else p for p in pc[t + 1:t + 1 + most, s]], most)
            if not x:
                continue
            e = t + x[0] + 1
        else:
            e = t + 1 + mode
        while e < n and not A[e, s] > 0:
            e += 1
        if e >= n:
            continue
        g = A[e, s] / A[t + 1, s] - 1
        if abs(g) <= 0.8:
            out.append((t, g * 100 - cost[t, s], (g - (mkt[e] / mkt[t + 1] - 1)) * 100 - cost[t, s], e - t - 1))
    return np.array(out).reshape(-1, 4)


def _say(o, days, years):
    if len(o) < 50:
        return None
    t = o[:, 0].astype(int)
    y = pd.Series(o[:, 2], years[t]).groupby(level=0).mean()
    return {"n": len(o), "x": round(float(o[:, 2].mean()), 2), "t": round(referee.block_t(o[:, 2], days[t], HMAX, grid=days)[1], 1),
            "net": round(float(o[:, 1].mean()), 2), "up": round(100 * float((o[:, 1] > 0).mean())), "beat": round(100 * float((o[:, 2] > 0).mean())),
            "bad": round(100 * float((o[:, 1] <= -5).mean())), "bad10": round(100 * float((o[:, 1] <= -10).mean())), "held": round(float(o[:, 3].mean()), 1),
            "yrs": int((y > 0).sum()), "of": len(y)}


def ages(P, picked, nights):
    """2.79.0: what a pick usually shows while it is young. For every session held (0 the day it is bought): the average net % so far at the
    close and how many of 100 are still under water, the costs taken off from the first day, exactly as the tracker shows it."""
    A, C = ((P["high"] + P["low"] + P["close"]) / 3).to_numpy(float), P["close"].ffill().to_numpy(float)
    v = value(P)
    cost, out = np.where(v > 0, referee.cost_pct(v.to_numpy(float)), np.nan), []
    for J in picked:
        for t in nights:
            s = J[t]
            if s < 0 or t + 1 + HMAX >= len(A) or not A[t + 1, s] > 0 or not cost[t, s] > 0:
                continue
            x = (C[t + 1:t + 2 + HMAX, s] / A[t + 1, s] - 1) * 100 - cost[t, s]
            if np.isfinite(x).all() and np.abs(x).max() < 80:
                out.append(x)
    if len(out) < 200:
        return None
    x = np.array(out)
    return {"n": len(x), "net": [round(float(z), 1) for z in x.mean(0)], "red": [round(100 * float(z)) for z in (x < 0).mean(0)]}


def study(frames, score, start="2019-01-01"):
    P = panels(frames, score.unstack().index)
    idx = P["close"].index
    pct = _pct(score, P)
    main, back = picks(P, score)
    days, years = idx.values.astype("datetime64[D]").astype(np.int64), idx.year.to_numpy()
    seen, sealed = referee.parts(days)
    late = np.asarray(idx >= pd.Timestamp(start))
    parts = {"seen": seen & late, "sealed": sealed & late}
    a = (P["high"] + P["low"] + P["close"]) / 3
    r = (a / a.ffill().shift(1) - 1).where((P["volume"] > 0) & (value(P).shift(1) >= referee.MIN_VALUE))
    mkt = (1 + r.where(r.abs() < 0.3).mean(axis=1).fillna(0)).cumprod().to_numpy(float)
    out = {"sealed_from": str(np.datetime64(referee.cut(days), "D")), "from": str(idx[late][0].date()), "to": str(idx[-1].date()), "hold": []}
    ended = np.arange(len(idx)) < len(idx) - LONG - EMBARGO     # only nights whose longest hold is over, the same nights in every row
    for k in ("long", "review", *H):
        row = {"k": k if isinstance(k, str) else f"fix{k}"}
        for p, m in parts.items():
            row[p] = _say(_walk(P, main, pct, k, np.where(m & ended)[0], mkt), days, years)
        out["hold"].append(row)
    row = {"k": "half"}
    for p, m in parts.items():
        x, y = (_walk(P, j, pct, "long", np.where(m & ended)[0], mkt) for j in (main, back))
        both, i, j = np.intersect1d(x[:, 0], y[:, 0], return_indices=True)
        row[p] = _say(np.c_[both, (x[i, 1:] + y[j, 1:]) / 2], days, years)
    out["hold"].append(row)
    out["age"] = {p: ages(P, (main, back), np.where(m)[0]) for p, m in parts.items()}
    # are the thousand honest? each past pick against the cases known on its own night
    T, Y, i, X, L = _cases(P, pct)
    rows = []
    for J in (main, back):
        for t in np.where(late)[0]:
            s = J[t]
            e = np.searchsorted(i, t - max(H) - EMBARGO)
            if s < 0 or e < 3 * N or not np.isfinite(T[t, s]).all() or not np.isfinite(Y[t, s]).all():
                continue
            v = L[near(X[:e], T[t, s])]
            rows.append((t, *[z for k in range(len(H)) for z in ((v[:, k] > 0).mean() * 100, (v[:, k] <= -5).mean() * 100, Y[t, s, k])]))
    if len(rows) >= 300:
        o = np.array(rows)
        cuts = np.percentile(o[:, 2], [33.3, 66.7])
        out["cuts"] = [round(float(c), 1) for c in cuts]
        out["honest"] = {}
        for p, m in parts.items():
            g = o[m[o[:, 0].astype(int)]]
            z = np.digitize(g[:, 2], cuts, right=True)
            out["honest"][p] = {"n": len(g), "said": [round(float(g[z == k, 2].mean())) if (z == k).any() else None for k in range(3)],
                                "was": [round(100 * float((g[z == k, 3] <= -5).mean())) if (z == k).any() else None for k in range(3)],
                                "up_said": round(float(g[:, 4].mean())), "up_was": round(100 * float((g[:, 6] > 0).mean()))}
    return out


# ---------- 2.99.0: how hard is it to break the record? ----------
def _line(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {"n": len(x), "x": round(float(x.mean()), 2), "up": round(100 * float((x > 0).mean()))} if len(x) else None


def _single(net, t, sale):
    """The account that takes a pick only when it holds nothing: its deepest fall trade to trade, profit factor and Sortino a trade."""
    out, free = [], -1
    for v, a, b in zip(net, t, sale):
        if a >= free:
            out.append(v / 100)
            free = b
    q = np.array(out)
    if len(q) < 10 or not (q < 0).any():
        return None
    eq = np.concatenate([[1.0], np.cumprod(1 + q)])
    return {"n": len(q), "pf": round(float(q[q > 0].sum() / -q[q < 0].sum()), 2), "sortino": round(float(q.mean() / np.sqrt((np.minimum(q, 0) ** 2).mean())), 2),
            "worst5": round(float(np.sort(q)[:max(1, len(q) // 20)].mean()) * 100, 1), "dd": round(float((eq / np.maximum.accumulate(eq) - 1).min()) * 100, 1)}


def stress(frames, score, start="2019-01-01", seed=1):
    """The main pick of every past night by the page's rule, over the market after costs, with its luck taken away one piece at a time: without
    the names and the trades that gave the most, at double cost, bought one session late, and against stocks picked by chance on the same night
    among the 20 with the nearest traded value. It measures the rule and changes nothing. None when there is too little history."""
    P = panels(frames, score.unstack().index)
    pct, idx = _pct(score, P), P["close"].index
    A, val = ((P["high"] + P["low"] + P["close"]) / 3), value(P)
    v = val.to_numpy(float)
    cost = np.where(v > 0, referee.cost_pct(v), np.nan)
    r = (A / A.ffill().shift(1) - 1).where((P["volume"] > 0) & (val.shift(1) >= referee.MIN_VALUE))
    mk = (1 + r.where(r.abs() < 0.3).mean(axis=1).fillna(0)).cumprod().to_numpy(float)
    A = A.to_numpy(float)
    net, _, sale = kept(P, pct)
    X = net - (mk[np.clip(sale, 0, None)] / np.append(mk[1:], np.nan)[:, None] - 1) * 100
    main = np.asarray(picks(P, score)[0])
    days = idx.values.astype("datetime64[D]").astype(np.int64)
    seen, sealed = referee.parts(days)
    late = np.asarray(idx >= pd.Timestamp(start))
    ended = np.arange(len(idx)) < len(idx) - LONG - EMBARGO
    rng, out = np.random.default_rng(seed), {}
    for part, m in (("seen", seen), ("sealed", sealed)):
        t = np.where(m & late & ended & (main >= 0))[0]
        s = main[t]
        ok = np.isfinite(X[t, s])
        t, s = t[ok], s[ok]
        if len(t) < 50:
            return None
        x = X[t, s]
        by = pd.Series(x).groupby(s).sum().sort_values(ascending=False).index
        luck, slow = [], []
        for i, j in zip(t, s):
            c = np.where(np.isfinite(X[i]))[0]
            c = c[c != j]
            if len(c):
                c = c[np.argsort(np.abs(np.log(v[i, c] + 1) - np.log(v[i, j] + 1)))[:20]]
                luck.append(X[i, rng.choice(c, 20)].mean())
            e = sale[i, j]
            if i + 2 < e and A[i + 2, j] > 0:
                slow.append((A[e, j] / A[i + 2, j] - mk[e] / mk[i + 2]) * 100 - cost[i, j])
        out[part] = {"base": _line(x), "names": int(len(by)), "less3": _line(x[~np.isin(s, by[:3])]), "less10": _line(x[~np.isin(s, by[:10])]),
                     "less5pct": _line(np.sort(x)[:int(len(x) * 0.95)]), "cost2": _line(x - cost[t, s]), "late": _line(slow), "luck": _line(luck),
                     "single": _single(net[t, s], t, sale[t, s])}
    return out


# ---------- 2.77.0: any stock, not only the picks ----------
ASK_WEAK = 0.3            # the last 30% of the forecast is never called low risk (seen part: said 19 of 100, was 25)


def ask_level(bad, cuts, place):
    """The risk word for any stock. place: 1 the forecast's first, 0 its last."""
    k = level(bad, cuts)
    return "mid" if k == "low" and place < ASK_WEAK else k


def third(place):
    """0 the weak third of tonight's ranking, 1 the middle, 2 the strong one."""
    return 2 if place > 2 / 3 else 1 if place > 1 / 3 else 0


def study_ask(frames, score, start="2019-01-01", step=12, seed=5):
    """Are the two things said about any stock true? All ranked stocks of every `step`th night, each against the past known that night.
    risk: said and real share that lost 5% or more in 5 sessions, per word. third: net % after 10 sessions per third of the ranking."""
    P = panels(frames, score.unstack().index)
    idx, pct = P["close"].index, _pct(score, P)
    days = idx.values.astype("datetime64[D]").astype(np.int64)
    seen, sealed = referee.parts(days)
    late = np.asarray(idx >= pd.Timestamp(start))
    _, _, i, X, L = _cases(P, pct, 0)
    pc, rng, rows = pct.to_numpy(float), np.random.default_rng(seed), []
    Tn, Yn = feats(P, pct), np.stack([outcomes(P, h).to_numpy(float) for h in H], 2)
    for t in np.where(late)[0][::step]:
        e = np.searchsorted(i, t - max(H) - EMBARGO)
        k = np.where(np.isfinite(Tn[t]).all(1) & np.isfinite(Yn[t]).all(1) & np.isfinite(pc[t]))[0]
        if e < 5 * N or len(k) < 30:
            continue
        b = np.sort(rng.choice(e, min(e, LIB), replace=False))
        XX, LL = X[b], L[b]
        rk = pd.Series(pc[t, k]).rank(pct=True).to_numpy()
        rows += [(t, rk[n], 100 * float((LL[near(XX, Tn[t, s])][:, 0] <= -5).mean()), Yn[t, s, 0] <= -5, Yn[t, s, 1]) for n, s in enumerate(k)]
    if len(rows) < 1000:
        return None
    o = np.array(rows, float)
    parts = {"seen": seen[o[:, 0].astype(int)], "sealed": sealed[o[:, 0].astype(int)]}
    if not parts["seen"].any():
        return None
    cuts = [round(float(c), 1) for c in np.percentile(o[parts["seen"], 2], [33.3, 66.7])]
    word = np.array([("low", "mid", "high").index(ask_level(b, cuts, p)) for p, b in o[:, 1:3]])
    tri = np.array([third(p) for p in o[:, 1]])
    out = {"cuts": cuts, "n": len(o)}
    for p, m in parts.items():
        if m.sum() < 500:
            out[p] = None
            continue
        d = pd.DataFrame({"b": (o[m, 0] // HMAX).astype(int), "z": tri[m], "y": o[m, 4]}).groupby(["b", "z"]).y.mean().unstack()
        w = (d[2] - d[0]).dropna()
        out[p] = {"n": int(m.sum()), "said": [round(float(o[m & (word == k), 2].mean())) if (m & (word == k)).any() else None for k in range(3)],
                  "was": [round(100 * float(o[m & (word == k), 3].mean())) if (m & (word == k)).any() else None for k in range(3)],
                  "net": [round(float(o[m & (tri == k), 4].mean()), 1) for k in range(3)],
                  "diff": round(float(w.mean()), 1), "t": round(float(w.mean() / w.std() * len(w) ** 0.5), 1) if len(w) > 2 and w.std() > 0 else None}
    return out

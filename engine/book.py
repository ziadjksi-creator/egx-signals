"""2.62.0 دفتر التوقع: a paper account that trades the 5-session forecast at a price a person can really get.

Why it exists: at a fair price (engine/fair.py) the pattern system has no edge, while the forecast's ranking keeps a good part
of its own. So a second model of the same family learns the return a person could have earned (the next session's average price
to the average price 5 sessions later), and a small paper account follows its ranking every night under fixed rules.

Rules, fixed before the first night and not tuned afterwards:
  * the more traded half of the market only, and only the top tenth of the night's ranking,
  * 2 places with equal money, bought at the next session's average price, skipped when the stock runs 3% above the last close,
  * sold when it drops under the middle of the ranking (after 5 sessions at least), after 15 sessions at most (the user's rule),
    or the session after the market falls under its own 50-session average; no new buys while it is there,
  * Thndr's real fees and 0.1% a side for the fill, whole shares.
It moves no real money and changes no other rule. It may be considered for real use only after GO below is met on real nights.
"""
import gzip
import json

import numpy as np
import pandas as pd

from . import costs, fair, forecast, nextday, overfit

K, TOP, OUT, HMIN, HMAX, GAP, LIQ, MA, H = 2, 0.90, 0.50, 5, 15, 0.03, 0.5, 50, 5
CAP, MIN_ORDER, JUMP, MIN_RANKED = 5000.0, 300.0, 0.45, 40   # fewer than 40 ranked = a data gap, not a market
DIV_TAX = 0.05   # what is withheld from a listed company's cash dividend in Egypt
# to be judged at all: this many closed trades and months. To pass: ahead of the fund and the market, the prices really seen through
# the sessions within `slip` of the booked ones (watch), and never deeper than `dd` (the test's own worst was -31%).
GO = {"trades": 30, "months": 3, "slip": 0.3, "dd": -35}
# tools/lab_book.py, 25 Dec 2026: walk-forward 2019-2026 on years never trained on, 226 stocks, 5,000 EGP, fair prices.
# 10 rankings x 8 setups were tried and are all counted; this ranking was the steadiest (median of its 8 setups +32% a year, up in
# 8 of 8 years in the middle case). `luck`: 80 runs where a quarter of the names could not be bought.
STUDY = {"years": "2019-2026", "cagr_pct": 42.6, "luck": [31.0, 37.2, 48.0], "slip3_cagr": [20.0, 29.6, 38.4], "dd_pct": -31.0,
         "dd_bad": -38, "market_pct": 21.1, "fund_pct": 13.9, "random_pct": -19.4, "trades": 246, "win_pct": 56.5, "avg_pct": 2.6,
         "held": 10.4, "tried": 80, "close_pct": 40.8,   # close_pct: the same book bought and sold at the session's close instead
         "by_year": {"2019": 27.2, "2020": 36.6, "2021": 6.7, "2022": 64.4, "2023": 96.6, "2024": 48.5, "2025": 47.9, "2026": 28.0},
         "market_by_year": {"2019": -10.7, "2020": 26.1, "2021": 3.4, "2022": 17.8, "2023": 64.2, "2024": 32.3, "2025": 41.7, "2026": 8.9},
         "forward_pct": 21.8, "forward_market_pct": 26.6, "forward_fund_pct": 15.2,
         "source": "tools/lab_book.py"}

# 2.66.0 real money (tools/lab_real.py, 25 Dec 2026). The owner puts his own capital in before the paper test is over, so the question was
# not "how to earn more" but "what limits the damage". Read in a deliberately WEAK version of this book: the ranking blurred until it
# earns about 20% a year (the honest forward test above) and 0.3% a side. All shares, places, brakes and stops tried are in that file.
#   share: the largest part of the account whose 1-in-20 deepest fall within a year stays above -15%. The rest sits in a money fund.
#   floor: under the money put in by this much, everything is sold for good. It hardly fires by mistake (false_hit), and with a model
#          that turns out worthless it halves the worst case (broken: with / without).
#   No stop per stock and no temporary brake: 14 settings at two shares, none moved the worst case by more than 1.3 points.
#   down: buying anyway while the market is under its average, at the same share, against waiting. bad/mid at 63 sessions.
# loss = chance to be under the starting money; bad = the worst 1 in 20; low = the deepest fall on the way; fund = chance to beat the fund.
REAL = {"share": 50, "floor_pct": 10, "years": "2019-2026", "tried": 34, "weak_cagr": 19.0, "false_hit": 9,
        "broken": [-9.5, -18.0],
        "down": {"wait": [-4.0, 1.6], "buy": [-12.1, 1.5], "buy_all": [-26.3, 0.9]}, "back": [24, 46],
        # small: under 4,000 EGP of his own money the fixed fees eat the edge and the fund wins more often (chance to beat it after a year)
        "small": {"min": 4000, "fund": {"1000": 4, "2000": 41, "3000": 48, "4000": 52}},
        "caps": {
            "2000": {"100": {"63": {"loss": 46, "bad": -15.5, "mid": 0.0, "low": -17.6, "fund": 39}, "252": {"loss": 34, "bad": -27.7, "mid": 12.4, "low": -33.0, "fund": 49}}, "50": {"63": {"loss": 40, "bad": -7.2, "mid": 1.0, "low": -8.5, "fund": 35}, "252": {"loss": 27, "bad": -12.5, "mid": 9.3, "low": -16.1, "fund": 41}}},
            "5000": {"100": {"63": {"loss": 42, "bad": -14.4, "mid": 0.7, "low": -16.6, "fund": 42}, "252": {"loss": 28, "bad": -23.4, "mid": 17.9, "low": -29.9, "fund": 55}}, "50": {"63": {"loss": 32, "bad": -5.9, "mid": 1.8, "low": -7.5, "fund": 41}, "252": {"loss": 15, "bad": -7.7, "mid": 14.9, "low": -12.5, "fund": 53}}},
            "50000": {"100": {"63": {"loss": 40, "bad": -13.9, "mid": 1.2, "low": -16.2, "fund": 44}, "252": {"loss": 26, "bad": -21.7, "mid": 20.3, "low": -29.0, "fund": 58}}, "50": {"63": {"loss": 28, "bad": -5.3, "mid": 2.3, "low": -7.0, "fund": 44}, "252": {"loss": 12, "bad": -5.5, "mid": 17.6, "low": -11.0, "fund": 59}}}},
        "source": "tools/lab_real.py"}


# ---------- the model ----------
def target(frames, index):
    """The day's ranking of what a person could earn: average price of the next session -> average price H sessions later."""
    C = nextday._panel(frames, "close")
    A = pd.DataFrame({s: fair.price(f).where(f["volume"] > 0) for s, f in frames.items()}).reindex(C.index)
    r = A.shift(-1 - H) / A.shift(-1) - 1
    bad = (C / C.shift(1) - 1).abs() > JUMP              # an unadjusted corporate action or a bad tick: never a label
    near = bad[::-1].rolling(H + 2, min_periods=1).max()[::-1].astype(bool)
    r = r.where(~near).stack(future_stack=True).reindex(index)
    return r.groupby(level="date").rank(pct=True) - 0.5


def train(frames, X=None):
    """Tonight's model: the 5-session forecast's own learner and measures, aimed at the return above."""
    X = forecast.add_targets(nextday.features(frames) if X is None else X, frames)
    y = target(frames, X.index)
    tr = X[y.notna() & X["z1"].notna()].iloc[-forecast.MAX_TRAIN:]
    d = tr.index.get_level_values("date")
    age = (d.max() - d).days.to_numpy(float) / 365.0
    keep, forecast._CFG = forecast._CFG, {**forecast.CFG, **forecast.CFG["by_h"][5]}
    try:
        m = forecast.fit_lgbm(tr[forecast.cols()].to_numpy(), y.reindex(tr.index).to_numpy(), 0.5 ** (age / forecast.CFG["half_life"]))
    finally:
        forecast._CFG = keep
    return {"model": m, "feats": forecast.cols(), "trained_until": str(d.max().date()), "rows": int(len(tr))}


def save_model(path, m):
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(m, f, separators=(",", ":"))


def load_model(path):
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def market(frames, gap=False):
    """The market rule this book was tested with (tools/lab_book.py): the average move of the more traded half (chosen the night
    before, each stock held to 25% a day), above its own MA-session average. 2.69.0: until then the live book asked the daily
    list's rule instead (every stock, any move), which says something else on about 6 nights in 100. One True/False per session (gap: how far from its average, in %)."""
    C = nextday._panel(frames, "close")
    V = nextday._panel(frames, "volume").reindex(C.index)
    ok = ((C * V).rolling(20, min_periods=10).mean().rank(axis=1, pct=True) >= LIQ) & (C >= 1)
    r = (C / C.ffill().shift(1) - 1).where(ok.shift(1).fillna(False).astype(bool)).clip(-0.25, 0.25).mean(axis=1).fillna(0)
    ix = (1 + r).cumprod()
    return ix > ix.rolling(MA).mean() if not gap else (ix / ix.rolling(MA).mean() - 1) * 100


def eligible(frames):
    """The more traded half of the market on the last bar (20-session traded value), price 1 EGP or more."""
    C, V = nextday._panel(frames, "close"), nextday._panel(frames, "volume")
    v = (C * V).rolling(20, min_periods=10).mean().iloc[-1].rank(pct=True)
    c = C.iloc[-1]
    return {s for s in C.columns if v.get(s, 0) >= LIQ and c.get(s, 0) >= 1}


def ranks(model, frames, day, X=None):
    """Tonight's place of every eligible stock, 0..1 (1 = the strongest)."""
    if not model:
        return {}
    X = forecast.add_targets(nextday.features(frames) if X is None else X, frames)
    if X.empty or str(pd.Timestamp(X.index.get_level_values("date").max()).date()) != str(day):
        return {}
    T = X.xs(X.index.get_level_values("date").max(), level="date")
    if any(c not in T.columns for c in model["feats"]):
        return {}
    s = pd.Series(forecast.predict(model["model"], T[model["feats"]].to_numpy()), index=T.index)
    s = s[s.index.isin(eligible(frames))]
    if len(s) < MIN_RANKED:
        return {}
    return {k: round(float(v), 4) for k, v in s.rank(pct=True).items()}


# ---------- the paper account ----------
def new(day, cap=CAP):
    return {"v": 1, "start": day, "cap": cap, "cash": cap, "pos": [], "plan": None, "trades": [], "eq": [], "last": day}


def _bar(frames, s, d):
    """(average price, previous close, close, traded?) of one stock on one session, or None."""
    f = frames.get(s)
    if f is None or d not in f.index:
        return None
    i = f.index.get_loc(d)
    if i == 0:
        return None
    r = f.iloc[i]
    p = float(fair.price(f.iloc[i:i + 1]).iloc[0])
    pc, c = float(f["close"].iloc[i - 1]), float(r["close"])
    if not (p > 0 and pc > 0 and c > 0):
        return None
    return p, pc, c, float(r["volume"] or 0) > 0


def _rescale(st, frames):
    """A split or bonus issue changes the whole price history overnight: keep the position's worth, change its count."""
    for p in st["pos"]:
        d, c0 = p.get("ref") or (None, None)
        f = frames.get(p["s"])
        if not d or f is None or pd.Timestamp(d) not in f.index:
            continue
        c1 = float(f.at[pd.Timestamp(d), "close"])
        if c1 > 0 and abs(c0 / c1 - 1) > 0.01:
            k = c0 / c1
            p.update(n=round(p["n"] * k, 4), buy=p["buy"] / k, px=p["px"] / k, ref=[d, c1])


def _value(st):
    return st["cash"] + sum(p["px"] * p["n"] for p in st["pos"])


def watch(st, quotes):
    """Through the session: the delayed prices really seen for the names in tonight's plan, one per run. Their average is what
    an order spread over the day would have paid, and it is compared with the price the book uses (`slip_seen` in summary)."""
    p = (st or {}).get("plan") or {}
    names = {x["s"] for x in p.get("buy") or []} | set(p.get("sell") or {})
    for s in names:
        q = (quotes or {}).get(s) or {}
        day, px, at = str(q.get("day") or ""), q.get("price"), str(q.get("at") or "")
        if not px or day <= p["date"] or at[:10] != day:
            continue
        w = st.get("seen") or {}
        if w.get("date") != day:
            w = {"date": day, "px": {}}
        r = w["px"].setdefault(s, [0.0, 0, ""])
        if at > r[2]:
            w["px"][s] = [round(r[0] + float(px), 4), r[1] + 1, at]
        st["seen"] = w
    return st


def _seen(st, day, s, booked, side):
    """How much worse (+) the prices seen that day were than the booked one, in %. Needs 4 looks at least."""
    w = st.get("seen") or {}
    r = (w.get("px") or {}).get(s) if w.get("date") == day else None
    return round((r[0] / r[1] / booked - 1) * 100 * side, 2) if r and r[1] >= 4 else None


def _trade_day(st, d, frames, slip):
    """Carry out last night's plan at this session's average price."""
    plan, day = st["plan"], str(d.date())
    if not plan or plan["date"] >= day:
        return
    for p in list(st["pos"]):
        why = (plan.get("sell") or {}).get(p["s"])
        b = _bar(frames, p["s"], d)
        if not why or not b or not b[3] or b[0] <= b[1] * (1 - 0.95 * p["lim"]):   # no trade, or locked at the lower limit
            continue
        v = b[0] * (1 - slip) * p["n"]
        got = v - costs.order_cost(v)
        st["cash"] += got
        got += p.get("div", 0)                       # already in the cash since its ex-date
        st["pos"].remove(p)
        st["trades"].append({"s": p["s"], "in": p["in"], "out": day, "buy": round(p["buy"], 3), "sell": round(b[0] * (1 - slip), 3),
                             "n": p["n"], "paid": round(p["paid"], 2), "div": p.get("div", 0), "slip": [p.get("slip"), _seen(st, day, p["s"], b[0], -1)], "ret": round((got / p["paid"] - 1) * 100, 2), "egp": round(got - p["paid"], 1), "why": why})
    val = _value(st)
    for x in plan.get("buy") or []:
        if len(st["pos"]) >= K:
            break
        b = _bar(frames, x["s"], d)
        if any(p["s"] == x["s"] for p in st["pos"]) or not b or not b[3] or b[0] / b[1] - 1 >= min(GAP, 0.9 * x["lim"]):
            continue
        px = b[0] * (1 + slip)
        n = int(min(val / K, st["cash"]) // px)
        while n > 0 and n * px + costs.order_cost(n * px) > st["cash"]:
            n -= 1
        if n <= 0 or n * px < MIN_ORDER:
            continue
        paid = n * px + costs.order_cost(n * px)
        st["cash"] -= paid
        st["pos"].append({"s": x["s"], "in": day, "buy": px, "n": n, "paid": paid, "px": px, "lim": x["lim"],
                          "slip": _seen(st, day, x["s"], b[0], 1)})
    st["plan"] = None


def sessions(frames, min_stocks=20):
    """Real sessions: days on which enough stocks traded."""
    n = pd.concat([pd.Series(1, index=f.index[f["volume"] > 0][-400:]) for f in frames.values()]).groupby(level=0).sum()
    return n.index[n >= min(min_stocks, max(1, len(frames) // 2))].sort_values()


def _market_move(frames, d, prev, only=None):
    """The average move of the more traded half between two sessions (what was liquid the night before). only: {stock: cash per
    share}: what those dividends add to that average instead."""
    v, r = {}, {}
    for s, f in frames.items():
        g = f.loc[:prev]
        if len(g) < 11 or d not in f.index or g.index[-1] != prev:
            continue
        v[s] = float((g["close"] * g["volume"]).iloc[-20:].mean())
        r[s] = float(f.at[d, "close"] / g["close"].iloc[-1] - 1) if only is None else only.get(s, 0.0) / float(g["close"].iloc[-1])
    if len(v) < 4:
        return 0.0
    q = pd.Series(v).rank(pct=True)
    return float(np.mean([max(-0.25, min(0.25, r[s])) for s in q.index[q >= LIQ]]))


def _dividends(st, S, frames, div, back=20):
    """A share held over the night before its ex-date is paid: the fall of that morning is not a loss. The feed names a dividend up to
    a few days after its ex-date, so every night the last `back` sessions are asked again and each dividend is paid once, back
    from its own ex-date: to what is held, to what was sold since, and to the market it is compared with."""
    S = [x for x in S if x <= pd.Timestamp(st["last"])][-back - 1:]
    if not div or len(S) < 2:
        return
    lo, seen, late = str(S[0].date()), st.setdefault("dvd", []), {}
    for s, v in div.items():
        for x, a in v:
            x, a = str(x)[:10], float(a) * (1 - DIV_TAX)
            if not (lo < x <= st["last"] and x > st["start"] and a > 0):
                continue
            if any(k.split("|")[0] == s and abs((pd.Timestamp(k.split("|")[1]) - pd.Timestamp(x)).days) <= 7 for k in seen):
                continue                                      # paid already (the feed sometimes moves a date by a day or two)
            seen.append(f"{s}|{x}")
            late.setdefault(x, {})[s] = a
            for p in [p for p in st["pos"] if p["s"] == s and p["in"] < x] + [t for t in st["trades"] if t["s"] == s and t["in"] < x <= t["out"]]:
                got = a * p["n"]
                st["cash"] += got
                st["div"], p["div"] = round(st.get("div", 0) + got, 2), round(p.get("div", 0) + got, 2)
                if "ret" in p:                                # sold already: its result is corrected
                    p["egp"] = round(p["egp"] + got, 1)
                    p["ret"] = round(p["egp"] / p["paid"] * 100, 2)
                for e in st["eq"]:
                    if e[0] >= x:
                        e[1] = round(e[1] + got, 2)
    for x, cash in late.items():
        i = next(i for i, d in enumerate(S) if str(d.date()) >= x)
        add = 1 + _market_move(frames, S[i], S[i - 1], only=cash)
        for e in st["eq"]:
            if e[0] >= x:
                e[2] = round(e[2] * add, 6)
    st["dvd"] = seen[-300:]


def advance(st, day, frames, slip=costs.SLIPPAGE_PCT / 100, div=None):
    """Live through every session after the last one booked, up to `day`. div: {stock: [(ex-date, cash per share)]}."""
    S = sessions(frames)
    idx = {str(x.date()): x for x in S}
    prev = idx.get(st["last"])
    _rescale(st, frames)
    for x in S[(S > pd.Timestamp(st["last"])) & (S <= pd.Timestamp(day))]:
        _trade_day(st, x, frames, slip)
        for p in st["pos"]:
            b = _bar(frames, p["s"], x)
            if b and b[3]:
                p["px"], p["ref"] = b[2], [str(x.date()), b[2]]
        ds, last = str(x.date()), (st["eq"][-1] if st["eq"] else [st["start"], st["cap"], 1.0, 1.0])
        fund = last[3] * float(1 + overfit.cash_monthly([ds[:7]]).iloc[0]) ** ((x - pd.Timestamp(last[0])).days / 30.4)
        mk = last[2] * (1 + (_market_move(frames, x, prev) if prev is not None else 0.0))
        st["eq"].append([ds, round(_value(st), 2), round(mk, 6), round(fund, 6)])
        st["last"], prev = ds, x
    _dividends(st, S, frames, div)
    return st


def plan(st, day, rk, on, lims, frames):
    """Tonight's decisions for the next session. Safe to call again on the same night."""
    if not rk or st["last"] != day:
        return st
    S = [str(x.date()) for x in sessions(frames)]
    pos_i = {d: i for i, d in enumerate(S)}
    nxt, sell = pos_i.get(day, len(S) - 1) + 1, {}
    for p in st["pos"]:
        held = nxt - pos_i.get(p["in"], nxt)
        r = rk.get(p["s"])
        if held >= HMAX:
            sell[p["s"]] = f"{HMAX} جلسة"
        elif not on:
            sell[p["s"]] = "السوق نزل تحت متوسطه"
        elif held >= HMIN and r is not None and r < OUT:
            sell[p["s"]] = "ترتيبه نزل"
    held_now = {p["s"] for p in st["pos"]}
    buy = []
    if on:
        for s, r in sorted(rk.items(), key=lambda kv: -kv[1]):
            if r < TOP or len(buy) >= 12:
                break
            if s not in held_now:
                buy.append({"s": s, "r": r, "lim": lims.get(s) or 0.10})
    st["plan"] = {"date": day, "on": bool(on), "sell": sell, "buy": buy}
    return st


def limits(frames, syms):
    C, H_ = nextday._panel(frames, "close"), nextday._panel(frames, "high")
    t = nextday._limits(C, H_.reindex(C.index))[1].ffill().iloc[-1]
    return {s: float(t[s]) if s in t and t[s] == t[s] else 0.10 for s in syms}


def summary(st):
    T, E = st["trades"], st["eq"]
    v = E[-1] if E else [st["start"], st["cap"], 1.0, 1.0]
    eq = [st["cap"]] + [e[1] for e in E]
    peak, dd = eq[0], 0.0
    for e in eq:
        peak = max(peak, e)
        dd = min(dd, e / peak - 1)
    months = (pd.Timestamp(v[0]) - pd.Timestamp(st["start"])).days / 30.4
    me, mk, fu = v[1] / st["cap"] - 1, v[2] - 1, v[3] - 1
    done = len(T) >= GO["trades"] and months >= GO["months"]
    sl = [v for t in T for v in t.get("slip") or [] if v is not None] + [p["slip"] for p in st["pos"] if p.get("slip") is not None]
    slip = round(float(np.mean(sl)), 2) if sl else None
    good = me > max(mk, fu) and (slip is None or slip <= GO["slip"]) and dd * 100 > GO["dd"]
    return {"value": round(v[1], 1), "ret_pct": round(me * 100, 2), "market_pct": round(mk * 100, 2), "fund_pct": round(fu * 100, 2),
            "worst_pct": round(dd * 100, 1), "closed": len(T), "wins": sum(1 for t in T if t["ret"] > 0),
            "avg_ret_pct": round(float(np.mean([t["ret"] for t in T])), 2) if T else None, "months": round(months, 1), "div": st.get("div", 0),
            "slip_seen": slip, "slip_n": len(sl), "state": "paper" if not done else ("passed" if good else "failed")}


def update(st, day, frames, model, on, fresh=None, X=None, div=None):
    """One evening: live through the sessions since the last run, then decide for the next one. fresh: only the stocks whose
    newest bar is tonight's (the ranking never uses a stale one); frames: everything, so a held stock is always followed."""
    fresh = frames if fresh is None else fresh
    if not st or st.get("v") != 1:
        st = new(day)
    advance(st, day, frames, div=div)
    if st["last"] == day:
        rk = ranks(model, fresh, day, X)
        if rk:
            top = [s for s, r in rk.items() if r >= TOP]
            lm = limits(frames, top)
            plan(st, day, rk, on, lm, frames)
            C = nextday._panel(frames, "close").iloc[-1]
            P = st["plan"]
            # with the market rule off nothing is bought; the names at the top are shown as information only
            see = P["buy"] or [{"s": s, "r": rk[s], "lim": None} for s in sorted(top, key=lambda s: -rk[s])[:5]]
            away = float(market(fresh, gap=True).iloc[-1])
            st["tonight"] = {"date": day, "on": bool(on), "ma_pct": round(away, 1) if away == away else None, "of": len(rk), "sell": P["sell"],
                             "free": max(0, K - len(st["pos"]) + len(P["sell"])),
                             # the whole top tenth and everyone's place, for a person whose holdings differ from the paper account's
                             "lead": [{"s": s, "px": round(float(C[s]), 3), "max": round(float(C[s]) * (1 + min(GAP, 0.9 * (lm.get(s) or 0.10))), 3)}
                                      for s in sorted(top, key=lambda s: -rk[s])],
                             "rk": {s: round(r, 2) for s, r in rk.items()},
                             "top": [{"s": x["s"], "r": x["r"], "px": round(float(C[x["s"]]), 3),
                                      "max": round(float(C[x["s"]]) * (1 + min(GAP, 0.9 * (x["lim"] or 0.10))), 3)} for x in see[:5]]}
    st["eq"], st["trades"] = st["eq"][-400:], st["trades"][-200:]
    st["summary"] = summary(st)
    st["study"], st["go"], st["real"] = STUDY, GO, REAL
    st["rules"] = {"k": K, "hmin": HMIN, "hmax": HMAX, "gap_pct": GAP * 100, "ma": MA, "out": OUT}
    return st

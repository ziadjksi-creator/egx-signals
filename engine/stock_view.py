"""A read-out for every stock, like the stock pages of paid research apps:

* technical rating: TradingView's public recipe (moving averages + oscillators, each votes buy / sell / neutral,
  rating = mean of the two group means, -1..+1). Computed for every bar so the research can test it.
* fundamental checks: Simply-Wall-St-style axes (value, growth, profitability, health, dividends), each a few
  pass/fail checks on the numbers TradingView publishes. Missing numbers are skipped, never guessed.
* tips: short facts worth knowing (near the 52-week high, RSI extreme, unusual volume, results date soon...).

Descriptive only: none of this changes a trade decision unless it passed a backtest elsewhere.
"""
import math

import numpy as np
import pandas as pd

from . import indicators as ind
from .knowledge import exits

MA_LEN = (10, 20, 30, 50, 100, 200)


def _hma(c, n=9):
    def wma(s, k):
        w = np.arange(1, k + 1, dtype=float)
        return s.rolling(k).apply(lambda x: float(np.dot(x, w) / w.sum()), raw=True)
    return wma(2 * wma(c, n // 2) - wma(c, n), int(math.sqrt(n)))


def tech_rating(df):
    """DataFrame (index = df.index) with columns ma, osc, all in -1..+1 (NaN until enough history)."""
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
    votes_ma = []
    for n in MA_LEN:
        for m in (ind.sma(c, n), ind.ema(c, n)):
            votes_ma.append(np.sign(c - m).where(m.notna()))
    vwma = (c * v).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)
    votes_ma.append(np.sign(c - vwma).where(vwma.notna()))
    hma = _hma(c, 9)
    votes_ma.append(np.sign(c - hma).where(hma.notna()))
    ten, kij, sa, sb = ind.ichimoku(df)
    ich = pd.Series(0.0, index=df.index)
    ich[(sa > sb) & (kij > sa) & (ten > kij) & (c > ten)] = 1.0
    ich[(sa < sb) & (kij < sa) & (ten < kij) & (c < ten)] = -1.0
    votes_ma.append(ich.where(sb.notna()))

    rs = ind.rsi(c)
    o = []
    o.append(pd.Series(np.select([(rs < 30) & (rs > rs.shift()), (rs > 70) & (rs < rs.shift())], [1.0, -1.0], 0.0), index=df.index).where(rs.notna()))
    k, d = ind.stochastic(df)
    o.append(pd.Series(np.select([(k < 20) & (d < 20) & (k > d), (k > 80) & (d > 80) & (k < d)], [1.0, -1.0], 0.0), index=df.index).where(d.notna()))
    tp = (h + l + c) / 3
    md = tp.rolling(20).apply(lambda x: float(np.mean(np.abs(x - x.mean()))), raw=True)
    cci = (tp - tp.rolling(20).mean()) / (0.015 * md.replace(0, np.nan))
    o.append(pd.Series(np.select([(cci < -100) & (cci > cci.shift()), (cci > 100) & (cci < cci.shift())], [1.0, -1.0], 0.0), index=df.index).where(cci.notna()))
    ax, pdi, ndi = ind.adx(df)
    o.append(pd.Series(np.select([(ax > 20) & (pdi > ndi) & (ax > ax.shift()), (ax > 20) & (pdi < ndi) & (ax > ax.shift())], [1.0, -1.0], 0.0), index=df.index).where(ax.notna()))
    mid = (h + l) / 2
    ao = mid.rolling(5).mean() - mid.rolling(34).mean()
    o.append(pd.Series(np.select([(ao > 0) & (ao > ao.shift()), (ao < 0) & (ao < ao.shift())], [1.0, -1.0], 0.0), index=df.index).where(ao.notna()))
    mom = c - c.shift(10)
    o.append(pd.Series(np.select([mom > mom.shift(), mom < mom.shift()], [1.0, -1.0], 0.0), index=df.index).where(mom.notna()))
    mc, sig, _ = ind.macd(c)
    o.append(np.sign(mc - sig).where(sig.notna()))
    srsi = (rs - rs.rolling(14).min()) / (rs.rolling(14).max() - rs.rolling(14).min()).replace(0, np.nan) * 100
    sk = srsi.rolling(3).mean()
    sd = sk.rolling(3).mean()
    up = c > ind.sma(c, 50)
    o.append(pd.Series(np.select([~up.fillna(False) & (sk < 20) & (sk > sd), up.fillna(False) & (sk > 80) & (sk < sd)], [1.0, -1.0], 0.0), index=df.index).where(sd.notna()))
    hh, ll = h.rolling(14).max(), l.rolling(14).min()
    wr = -100 * (hh - c) / (hh - ll).replace(0, np.nan)
    o.append(pd.Series(np.select([(wr < -80) & (wr > wr.shift()), (wr > -20) & (wr < wr.shift())], [1.0, -1.0], 0.0), index=df.index).where(wr.notna()))
    e13 = ind.ema(c, 13)
    bbp = (h - e13) + (l - e13)
    o.append(pd.Series(np.select([(bbp > 0) & (bbp > bbp.shift()), (bbp < 0) & (bbp < bbp.shift())], [1.0, -1.0], 0.0), index=df.index).where(e13.notna()))
    pc = c.shift()
    bp = c - pd.concat([l, pc], axis=1).min(axis=1)
    tr = pd.concat([h, pc], axis=1).max(axis=1) - pd.concat([l, pc], axis=1).min(axis=1)
    avg = lambda n: bp.rolling(n).sum() / tr.rolling(n).sum().replace(0, np.nan)  # noqa: E731
    uo = 100 * (4 * avg(7) + 2 * avg(14) + avg(28)) / 7
    o.append(pd.Series(np.select([uo > 70, uo < 30], [1.0, -1.0], 0.0), index=df.index).where(uo.notna()))

    ma = pd.concat(votes_ma, axis=1).mean(axis=1, skipna=True).where(pd.concat(votes_ma, axis=1).notna().sum(axis=1) >= 10)
    osc = pd.concat(o, axis=1).mean(axis=1, skipna=True).where(pd.concat(o, axis=1).notna().sum(axis=1) >= 8)
    return pd.DataFrame({"ma": ma, "osc": osc, "all": (ma + osc) / 2})


def label(v):
    if v is None or v != v:
        return None
    return "شراء قوي" if v > 0.5 else "شراء" if v > 0.1 else "بيع قوي" if v < -0.5 else "بيع" if v < -0.1 else "محايد"


def _num(x):
    try:
        x = float(x)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def medians(profiles, syms):
    """Sector and market medians of the valuation numbers (positive P/E only)."""
    rows = [(profiles.get(s) or {}) for s in syms]
    out = {"market": {}, "sector": {}}
    for key in ("price_earnings_ttm", "pb", "dividends_yield"):
        vals = [_num(r.get(key)) for r in rows]
        vals = [x for x in vals if x is not None and x > 0]
        out["market"][key] = float(np.median(vals)) if len(vals) >= 5 else None
        by = {}
        for r in rows:
            x = _num(r.get(key))
            if x is not None and x > 0 and r.get("sector"):
                by.setdefault(r["sector"], []).append(x)
        out["sector"][key] = {k: float(np.median(v)) for k, v in by.items() if len(v) >= 3}
    return out


def fund_checks(p, med):
    """{axis: [passed, available, [ [text, ok], ... ]]} for value / growth / profit / health / dividend."""
    p = p or {}
    g = lambda k: _num(p.get(k))  # noqa: E731
    pe, pb, dy = g("price_earnings_ttm"), g("pb"), g("dividends_yield")
    sec = p.get("sector")
    spe = ((med.get("sector") or {}).get("price_earnings_ttm") or {}).get(sec)
    mpe = (med.get("market") or {}).get("price_earnings_ttm")
    spb = ((med.get("sector") or {}).get("pb") or {}).get(sec)
    mdy = (med.get("market") or {}).get("dividends_yield")
    C = {"value": [], "growth": [], "profit": [], "health": [], "dividend": []}

    def add(ax, ok, text):
        if ok is not None:
            C[ax].append([text, bool(ok)])

    if pe is not None and pe > 0:
        add("value", pe < spe if spe else None, f"مكرر الربحية {pe:.1f} مقابل {spe:.1f} لقطاعه" if spe else "")
        add("value", pe < mpe if mpe else None, f"مكرر الربحية أقل من متوسط السوق ({mpe:.1f})" if mpe else "")
    elif pe is not None:
        add("value", False, "الشركة خسرانة، فمكرر الربحية مش محسوب")
    if pb is not None and pb > 0:
        add("value", pb < (spb or 1.5), f"السعر لقيمته الدفترية {pb:.2f}" + (f" مقابل {spb:.2f} لقطاعه" if spb else ""))
    rg, ng = g("rev_growth"), g("ni_growth")
    add("growth", None if rg is None else rg > 0, f"الإيرادات {'زادت' if (rg or 0) > 0 else 'قلت'} {abs(rg or 0):.0f}% في سنة")
    add("growth", None if rg is None else rg > 20, "نمو الإيرادات فوق 20% (أعلى من التضخم تقريبًا)")
    add("growth", None if ng is None else ng > 0, f"صافي الربح {'زاد' if (ng or 0) > 0 else 'قل'} {abs(ng or 0):.0f}% في سنة")
    roe, roic, ni, fcf = g("return_on_equity"), g("roic"), g("net_income"), g("fcf")
    add("profit", None if ni is None else ni > 0, "الشركة كسبانة" if (ni or 0) > 0 else "الشركة خسرانة")
    add("profit", None if roe is None else roe > 15, f"العائد على حقوق الملكية {roe or 0:.0f}%")
    add("profit", None if roic is None else roic > 10, f"العائد على رأس المال المستثمر {roic or 0:.0f}%")
    de, cr = g("debt_to_equity"), g("current_ratio")
    if sec == "Finance":   # banks: deposits are debt by design, so these ratios say nothing
        de = cr = fcf = None
    add("health", None if de is None else de < 1, f"الديون لحقوق الملكية {de or 0:.2f}")
    add("health", None if cr is None else cr > 1, f"النسبة الجارية {cr or 0:.2f} (الأصول قصيرة الأجل للديون قصيرة الأجل)")
    add("health", None if fcf is None else fcf > 0, "التدفق النقدي الحر موجب" if (fcf or 0) > 0 else "التدفق النقدي الحر سالب")
    if dy is not None:
        add("dividend", dy > 0, f"عائد التوزيعات {dy:.1f}%")
        add("dividend", dy > 5, "التوزيعات فوق 5% من السعر")
        add("dividend", dy > mdy if mdy else None, f"التوزيعات أعلى من متوسط السوق ({mdy:.1f}%)" if mdy else "")
    return {k: [sum(ok for _, ok in v), len(v), v] for k, v in C.items()}


def tips(df, p, rating, lv, today=None):
    """Up to 6 short facts, most useful first."""
    out = []
    c = df["close"]
    px = float(c.iloc[-1])
    hi = float(df["high"].iloc[-250:].max())
    lo = float(df["low"].iloc[-250:].min())
    if hi > 0 and px >= 0.97 * hi:
        out.append(["up", f"قريب من أعلى سعر في سنة ({hi:.2f})"])
    if lo > 0 and px <= 1.05 * lo:
        out.append(["dn", f"قريب من أقل سعر في سنة ({lo:.2f})"])
    rs = ind.rsi(c).iloc[-1]
    if rs == rs and rs >= 75:
        out.append(["warn", f"مؤشر القوة النسبية {rs:.0f}: السهم طالع جامد وممكن يهدى"])
    elif rs == rs and rs <= 25:
        out.append(["warn", f"مؤشر القوة النسبية {rs:.0f}: السهم نازل جامد"])
    vr = df["volume"].iloc[-1] / max(df["volume"].iloc[-21:-1].mean(), 1)
    if vr >= 2.5:
        out.append(["info", f"حجم التداول النهارده {vr:.1f} مرة متوسطه"])
    s200 = ind.sma(c, 200)
    s50 = ind.sma(c, 50)
    if s200.notna().iloc[-1]:
        if s50.iloc[-1] > s200.iloc[-1] and s50.iloc[-6] <= s200.iloc[-6]:
            out.append(["up", "متوسط 50 يوم عدّى فوق متوسط 200 يوم من قريب"])
        elif s50.iloc[-1] < s200.iloc[-1] and s50.iloc[-6] >= s200.iloc[-6]:
            out.append(["dn", "متوسط 50 يوم نزل تحت متوسط 200 يوم من قريب"])
        out.append(["up" if px > s200.iloc[-1] else "dn", f"السعر {'فوق' if px > s200.iloc[-1] else 'تحت'} متوسط 200 يوم"])
    if lv and lv.get("support") and px > 0 and (px - lv["support"]) / px < 0.02:
        out.append(["info", f"قريب من دعم {lv['support']:.2f}"])
    if lv and lv.get("resistance") and px > 0 and (lv["resistance"] - px) / px < 0.02:
        out.append(["info", f"قريب من مقاومة {lv['resistance']:.2f}"])
    nxt = (p or {}).get("earnings_release_next_date")
    if nxt and today:
        try:
            d0 = pd.Timestamp(int(nxt), unit="s").date() if str(nxt).isdigit() else pd.Timestamp(str(nxt)[:10]).date()
            dd = (d0 - today).days
            if 0 <= dd <= 14:
                out.insert(0, ["warn", f"النتايج المالية متوقعة خلال {dd} يوم ({d0})"])
        except (ValueError, OverflowError, TypeError):
            pass
    return out[:6]


def snapshot(sym, df, p, med, idx=None, today=None):
    """Everything the page shows about one stock, compact. None if too little history."""
    if df is None or len(df) < 60:
        return None
    from .market_view import levels, beta_rs
    c = df["close"]
    px = float(c.iloc[-1])
    a = ind.atr(df).iloc[-1]
    tr = tech_rating(df).iloc[-1]
    lv = levels(df)
    risk, gain = exits(px, a) if a == a and a > 0 else (None, None)
    ch = lambda n: round(float(px / c.iloc[-1 - n] - 1) * 100, 2) if len(c) > n and c.iloc[-1 - n] > 0 else None  # noqa: E731
    br = beta_rs(df, idx) if idx is not None else {}
    tv = c * df["volume"]
    val20 = float(tv.iloc[-20:].mean())
    prev20 = float(tv.iloc[-21:-1].mean()) if len(tv) > 21 else 0.0
    vx = round(float(tv.iloc[-1]) / prev20, 2) if prev20 > 0 else None   # today's traded value vs the 20 sessions before
    rsv = ind.rsi(c).iloc[-1]
    r3 = lambda x: round(float(x), 3) if x is not None and x == x else None  # noqa: E731
    return {
        "c": r3(px), "d": str(df.index[-1].date()),
        "ch1": ch(1), "ch5": ch(5), "ch20": ch(20), "ch60": ch(60),
        "hi52": r3(df["high"].iloc[-250:].max()), "lo52": r3(df["low"].iloc[-250:].min()),
        "atr": r3(a), "stop": r3(px * (1 - risk / 100)) if risk else None, "target": r3(px * (1 + gain / 100)) if gain else None,
        "risk_pct": round(float(risk), 2) if risk else None, "gain_pct": round(float(gain), 2) if gain else None,
        "sup": lv.get("support"), "res": lv.get("resistance"), "poc": lv.get("poc"), "pivot": lv.get("pivot"),
        "adv": round(val20), "tv": round(float(tv.iloc[-1])), "vx": vx, "rsi": round(float(rsv), 1) if rsv == rsv else None,
        "tr": round(float(tr["all"]), 2) if tr["all"] == tr["all"] else None,
        "tr_ma": round(float(tr["ma"]), 2) if tr["ma"] == tr["ma"] else None,
        "tr_osc": round(float(tr["osc"]), 2) if tr["osc"] == tr["osc"] else None,
        "beta": br.get("beta"), "rs60": br.get("rs_pct"),
        "fund": fund_checks(p, med),
        "tips": tips(df, p, tr["all"], lv, today),
    }


def rating_backtest(dfs, skip=(), hold=10, since=None):
    """Did the technical rating predict anything on EGX? For every stock-day: enter at the next session's average price, exit at the
    close `hold` sessions later; excess = that return minus the same-day average of all stocks (removes market
    moves). Days near impossible price jumps (unadjusted corporate actions) are left out.
    Returns rows per rating label with n, average excess, % beating the day's average and a date-clustered t."""
    from .knowledge import jump_mask
    recs = []
    for s, df in dfs.items():
        if s in skip or df is None or len(df) < 260:
            continue
        r = tech_rating(df)["all"]
        o, c = df["open"].to_numpy(float), df["close"].to_numpy(float)
        n = len(c)
        fwd = np.full(n, np.nan)
        a = (df["high"].to_numpy(float) + df["low"].to_numpy(float) + c) / 3
        fwd[:n - hold - 1] = c[hold + 1:] / a[1:n - hold] - 1
        bad = jump_mask(o, c)
        badw = np.convolve(bad.astype(float), np.ones(hold + 2), mode="full")[:n] > 0 if bad.any() else np.zeros(n, bool)
        fwd[badw] = np.nan
        recs.append(pd.DataFrame({"d": df.index, "s": s, "r": r.to_numpy(float), "f": fwd * 100}))
    if not recs:
        return None
    a = pd.concat(recs).dropna()
    if since is not None:
        a = a[a["d"] >= since]
    a = a[(a["f"] > -60) & (a["f"] < 150)]
    a["x"] = a["f"] - a.groupby("d")["f"].transform("mean")
    a["lab"] = pd.cut(a["r"], [-1.01, -0.5, -0.1, 0.1, 0.5, 1.01], labels=["بيع قوي", "بيع", "محايد", "شراء", "شراء قوي"])
    rows = []
    for lab, g in a.groupby("lab", observed=True):
        daily = g.groupby("d")["x"].mean()
        t = float(daily.mean() / daily.std() * math.sqrt(len(daily))) if len(daily) > 5 and daily.std() > 0 else None
        rows.append({"label": str(lab), "n": int(len(g)), "days": int(len(daily)), "avg_excess_pct": round(float(g["x"].mean()), 3),
                     "avg_ret_pct": round(float(g["f"].mean()), 3), "beat_pct": round(float((g["x"] > 0).mean() * 100), 1),
                     "t": round(t, 2) if t is not None else None})
    sb = next((r for r in rows if r["label"] == "شراء قوي"), None)
    ss = next((r for r in rows if r["label"] == "بيع قوي"), None)
    useful = bool(sb and ss and (sb["t"] or 0) >= 2 and sb["avg_excess_pct"] > 0 and sb["avg_excess_pct"] > ss["avg_excess_pct"])
    return {"hold": hold, "from": str(a["d"].min().date()), "to": str(a["d"].max().date()), "stocks": int(a["s"].nunique()),
            "rows": rows, "useful": useful}


def ohlc(dfs, n=130):
    """2.64: the last sessions' open, high, low and volume for the candles in the stock sheet, lined up with the last closes
    of history() (same sessions, newest last). Volume keeps 3 significant digits. Display data only."""
    out = {}
    for s, df in (dfs or {}).items():
        try:
            d = df[df["close"].notna()].iloc[-n:]
        except Exception:  # noqa: BLE001
            continue
        if len(d) < 5:
            continue
        num = lambda v: None if v != v else round(float(v), 3 if abs(float(v)) < 10 else 2)  # noqa: E731
        out[s] = {k: [num(v) for v in d[c]] for k, c in (("o", "open"), ("h", "high"), ("l", "low"))}
        out[s]["v"] = [0 if v != v else int(float(f"{float(v):.3g}")) for v in d["volume"]]
        out[s]["d"] = str(pd.to_datetime(d.index[-1]))[:10]   # history() gains today's bar during the session, this file does not
    return out


def history(dfs, n=250):
    """2.44: up to a year of daily closes per stock for the price chart in the stock sheet.

    Compact on purpose (the page loads it only when a stock is opened): the closes, the first date, and each
    session's distance in calendar days from that date. Display data only; nothing here feeds a forecast.
    """
    out = {}
    for s, df in (dfs or {}).items():
        try:
            c = df["close"].dropna().iloc[-n:]
        except Exception:  # noqa: BLE001
            continue
        if len(c) < 5:
            continue
        d = pd.to_datetime(c.index)
        d0 = d[0]
        out[s] = {"d0": str(d0)[:10],
                  "o": [int((x - d0).days) for x in d],
                  "c": [round(float(v), 3 if abs(float(v)) < 10 else 2) for v in c]}
    return out

"""معمل التنفيذ (2.70.0): how an order should be placed, and whether the price our tests assume is the price of a real day.

Two jobs, both Nader's (engine/council.py speaks for him), both about money that is lost without any forecast being wrong:

1. `study` (every night, on ten years): for the forecast's own ten best stocks of each day, ways to buy in the next session and
   to sell in the sixth, each one a thing a person can really do with daily orders:
     * a limit at yesterday's close moved by x%, and whatever is not filled is bought (sold) near the end of the session;
     * waiting for the end of the session.
   A limit counts as filled only when the price went THROUGH it (0.1% past), never when it only touched it. The ways are
   compared with each other, not with an assumed price, so the comparison does not rest on what "the average price" is.
   The history before the seal (engine/referee.py) and the part after it are shown apart: advice is given only when both agree.
2. `track` + `settle` (every session): the delayed price of tonight's ten is looked at in each run. After the close the average
   really seen is compared with (high + low + close) / 3, the price every test in this program buys at. If they part ways for
   weeks, the tests are too kind, and the page says so.
Only percentages are kept from a finished session. Nothing here places an order, changes a rule or touches money.
"""
import math

import numpy as np
import pandas as pd

from . import referee

TOP = 10
HOLD = 5
BUY_X = (-3.0, -2.0, -1.0, 0.0, 1.0)         # % from yesterday's close
SELL_X = (3.0, 2.0, 1.0, 0.0, -1.0)
THROUGH = 0.001
MIN_T = 3.0                                  # advice needs this much on both sides of the seal ... and a gain worth the trouble:
MIN_GAIN = 0.10
KEEP_DAYS = 250
MIN_LOOKS = 6                                # looks at a price in a session before its average means anything
ENOUGH = 20                                  # sessions before the live comparison is read


# ---------- 1. the ways to place an order, on history ----------
def _block(x, days):
    ok = np.isfinite(x)
    if ok.sum() < 20:
        return None
    m, t, _ = referee.block_t(x[ok], days[ok], HOLD, grid=days)
    return {"pct": round(100 * m, 2), "t": round(t, 1)}


def _ways(ref, hi, lo, cl, side):
    """{way: entry (exit) price} for one session. side +1 buying, -1 selling."""
    out = {"close": cl}
    for x in (BUY_X if side > 0 else SELL_X):
        lim = ref * (1 + x / 100)
        hit = lo < lim * (1 - THROUGH) if side > 0 else hi > lim * (1 + THROUGH)
        fill = np.minimum(lim, hi) if side > 0 else np.maximum(lim, lo)     # a session that opened past the limit fills inside its range
        out[x] = np.where(hit, fill, cl)
        out[("hit", x)] = np.where(np.isfinite(lo), hit, np.nan)
    return out


def study(frames, score, top=TOP):
    """frames: {sym: ohlcv}; score: a walk-forward score by (date, sym), higher = better. Each way's price against the
    usual way: a limit left at yesterday's close."""
    S = score.unstack()
    idx, syms = S.index, [s for s in S.columns if s in frames]
    if len(idx) < 300 or len(syms) < top:
        return None
    P = {k: pd.DataFrame({s: frames[s][k] for s in syms}).reindex(idx) for k in ("high", "low", "close", "volume")}
    S = S[syms].where(P["volume"].shift(-1) > 0)
    pick = (S.rank(axis=1, ascending=False, method="first") <= top).to_numpy()
    days = idx.values.astype("datetime64[D]").astype(np.int64)
    seen, sealed = referee.parts(days)
    out = {"top": top, "hold": HOLD, "days": int(pick.any(axis=1).sum()), "sealed_from": str(np.datetime64(referee.cut(days), "D"))}
    for name, side, k in (("buy", 1, 1), ("sell", -1, 1 + HOLD)):
        ref = P["close"].shift(1 - k).to_numpy(float)                       # the close before the session of the order
        hi, lo, cl = (P[c].shift(-k).to_numpy(float) for c in ("high", "low", "close"))
        W = _ways(ref, hi, lo, cl, side)
        usual = W[0.0]
        rows = []
        for w in [x for x in W if not isinstance(x, tuple)]:
            with np.errstate(all="ignore"):
                g = np.where(pick, side * (usual / W[w] - 1), np.nan)       # + = cheaper to buy / dearer to sell than the usual way
                g = np.where(np.abs(g) < 0.3, g, np.nan)
                d = np.nanmean(np.where(np.isfinite(g).any(axis=1)[:, None], g, np.nan), axis=1)
            r = {"x": w, "seen": _block(np.where(seen, d, np.nan), days), "sealed": _block(np.where(sealed, d, np.nan), days)}
            if w != "close":
                h = np.where(pick & np.isfinite(cl), W[("hit", w)], np.nan)
                r["filled"] = round(100 * float(np.nanmean(h))) if np.isfinite(h).any() else None
            if r["seen"] and r["sealed"]:
                r["ok"] = bool(w != 0.0 and min(r["seen"]["t"], r["sealed"]["t"]) >= MIN_T and min(r["seen"]["pct"], r["sealed"]["pct"]) >= MIN_GAIN)
                rows.append(r)
        good = [r for r in rows if r["ok"]]
        out[name] = {"ways": rows, "best": max(good, key=lambda r: min(r["seen"]["pct"], r["sealed"]["pct"]))["x"] if good else None}
    return out


# ---------- 2. is the price we assume the price of a real day? ----------
def track(st, ten, quotes):
    """One look at the delayed price of last night's ten (engine/top10.py `tonight`), kept as a running sum."""
    st = {} if st is None else st
    picked = str((ten or {}).get("date") or "")
    for x in (ten or {}).get("ten") or []:
        s = x["s"]
        q = (quotes or {}).get(s) or {}
        day, at, p = str(q.get("day") or ""), str(q.get("at") or ""), q.get("price")
        if not p or not picked or day <= picked or at[:10] != day:
            continue
        t = st.get("today") or {}
        if t.get("day") != day:
            if t.get("day") and not t.get("done"):
                settle(st)
            t = st["today"] = {"day": day, "s": {}}
        if t.get("done"):
            continue
        r = t["s"].setdefault(s, {"sum": 0.0, "n": 0, "at": "", "first": None, "late": [0.0, 0]})
        if at <= r["at"]:
            continue
        hm = at[11:16]
        r.update(sum=round(r["sum"] + float(p), 4), n=r["n"] + 1, at=at, c=float(p), h=float(q.get("high") or p), l=float(q.get("low") or p),
                 prev=q.get("prev_close"))
        if r["first"] is None:
            r["first"] = float(p)
        if hm >= "13:30":
            r["late"] = [round(r["late"][0] + float(p), 4), r["late"][1] + 1]
    return st


def settle(st):
    """A finished session: percentages against the price the tests assume, then the prices are dropped."""
    t = (st or {}).get("today") or {}
    if not t.get("s") or t.get("done"):
        return st
    rows = []
    for r in t["s"].values():
        if r["n"] < MIN_LOOKS or not r.get("c"):
            continue
        a = (r["h"] + r["l"] + r["c"]) / 3
        row = {"avg": (r["sum"] / r["n"] / a - 1) * 100, "close": (r["c"] / a - 1) * 100, "first": (r["first"] / a - 1) * 100}
        if r["late"][1]:
            row["late"] = (r["late"][0] / r["late"][1] / a - 1) * 100
        if r.get("prev"):
            row["limit"] = ((r["prev"] if r["l"] < r["prev"] * (1 - THROUGH) else r["c"]) / a - 1) * 100
        rows.append(row)
    t["done"] = 1
    t.pop("s", None)
    if rows:
        d = {"d": t["day"], "n": len(rows)}
        for k in ("avg", "close", "first", "late", "limit"):
            v = [x[k] for x in rows if k in x and math.isfinite(x[k])]
            if v:
                d[k] = round(sum(v) / len(v), 3)
        st["days"] = ([x for x in st.get("days") or [] if x["d"] != d["d"]] + [d])[-KEEP_DAYS:]
    st["live"] = live(st)
    return st


def live(st):
    """How far each real price was from the assumed one, over the sessions kept (0 = the tests assume the right price)."""
    D = st.get("days") or []
    out = {"days": len(D), "need": ENOUGH}
    for k in ("avg", "close", "first", "late", "limit"):
        v = np.array([x[k] for x in D if x.get(k) is not None], float)
        if len(v) >= 2:
            sd = float(v.std(ddof=1))
            out[k] = {"pct": round(float(v.mean()), 3), "t": round(float(v.mean() / (sd / math.sqrt(len(v)))), 1) if sd > 1e-9 else 0.0}
    a = out.get("avg")
    if a and len(D) >= ENOUGH:
        # what matters is a buyer who pays more than the tests assume: a steady difference above 0.10% is said out loud
        out["ok"] = not (abs(a["t"]) >= 2 and a["pct"] > 0.10)
    return out


def sentence(st):
    """What Nader says about it, from the numbers only. None when there is nothing steady to say."""
    S = (st or {}).get("study") or {}
    bits = []
    for side, verb in (("buy", "الشرا"), ("sell", "البيع")):
        B = S.get(side) or {}
        w = next((r for r in B.get("ways") or [] if r["x"] == B.get("best") and B.get("best") is not None), None)
        if not w:
            continue
        lo, hi = sorted((w["seen"]["pct"], w["sealed"]["pct"]))
        how = ("استنى آخر الجلسة" if w["x"] == "close" else
               f"حط الأمر {'أقل' if side == 'buy' else 'أعلى'} من إقفال امبارح بـ {abs(w['x']):g}%، ولو ما اتنفذش نفّذ قرب الإقفال")
        bits.append(f"في {verb}: {how}، ده وفّر من {lo:.2f}% لـ {hi:.2f}% عن أمر محدد على سعر إقفال امبارح")
    return "؛ ".join(bits) or None

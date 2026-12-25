"""2.40.0: فيلدي, the owner's field. Every evening one main stock and one backup, booked before the next session and
judged after 1 and 5 sessions against the market (the median stock), so the app shows how the pick really did.

Which rule: tools/lab_myfield.py (walk-forward 2019-2026, 1,871 days never trained on) compared six daily rules for
one stock a day. The plain 5-session forecast's first place beat every filtered version (a liquidity cut, a
next-day confirmation, a calm-stocks cut all made it worse) and was ahead of the market in all 8 years:
+2.28% over the market in 5 sessions on average, ahead in 56.8% of weeks, before commission. The second place
(the backup) +1.55%, ahead in 54.9%. It is still one stock: in 12.4% of weeks the main pick fell more than 5%."""
import numpy as np

STUDY = {
    "rule": "الأول في توقع الخمس جلسات، وفي السوق الهابط الأول من اللي كانوا في أعلى 10% الليلة اللي قبلها كمان",
    "years": "2019-2026", "days": 1877, "pos_years": 8, "of_years": 8,
    # 2.54.1 (tools/lab_myfield2.py and lab_myfield3.py, 24 Dec, on the 5-session forecast's LightGBM trees): in a falling
    # market (the equal-weight market under its 50-session average, 540 of 1,877 days) the main pick is the first place
    # among stocks that were already in the top 10% the night before. In a rising market nothing changes; the backup
    # stays the second place. 2.56.1: the same study run again on the 24 Dec night data (lab_myfield3, branch
    # lab-lab_myfield3, 23:27Z) gave smaller numbers than the first run, so these are the ones shown: falling-market
    # days +1.90% over the market in 5 sessions instead of +1.64% for the plain first place, ahead in 60.0% of weeks,
    # a fall of 5% or more in 13.9% instead of 16.3%, but better in only 3 of 8 years (the first run said 8 of 8).
    # Over all days +2.25% instead of +2.17%. The rule stays (higher average, fewer big falls) and the page says it is
    # not steady year to year. lab_myfield4 (agree with the old trees, calmest of the top 3) beat it in no robust way.
    # x5_fair: the same margin after costs, bought at the next session's average price (2.63.0, see "hold")
    "main": {"x5": 2.25, "x5_fair": 0.1, "beat5": 58.2, "up5": 55.3, "bad5": 11.8, "x1": 1.07, "beat1": 57.7},
    "backup": {"x5": 1.89, "beat5": 56.7, "up5": 56.4, "bad5": 10.8, "x1": 0.79, "beat1": 54.0},
    "bear": {"days": 540, "x5": 1.90, "beat5": 60.0, "bad5": 13.9, "pos_years": 8, "plain_x5": 1.64, "plain_bad5": 16.3,
             "better_years": 3},
    "tried": ["ترتيب الخمس جلسات بس", "مع شرط سيولة عالية", "مع شرط توقع بكرة", "جمع ترتيب بكرة والخمس جلسات",
              "مع استبعاد الأسهم العنيفة", "إنه يفضل على نفس السهم طول ما هو في أعلى 5 (أقل تغيير بس أقل مكسب)",
              "الاختيار الأثبت في كل الأوقات (أحسن في السوق الهابط بس، فاتاخد في السوق الهابط بس)",
              "ترتيب النموذجين مع بعض (زي الحالي تقريبًا)", "الأهدى من أول 3 (نزول كبير أقل بس مكسب أقل كتير)"],
    # 2.62.0 (tools/lab_myfield5.py and lab_myfield6.py, 25 Dec): how to hold the pick, not which. Bought the way the user
    # can, at the open of the session after the evening pick, with the real round-trip cost (0.67%), against the average
    # stock over the same days, 2019-2026. Holding 5 sessions stays the best; stop and target cut the average; buying at
    # the close of that session instead of its open cost 0.4 points; half in the main and half in the backup gave a third
    # fewer big falls for 0.1 point less. Information on the page; the pick itself is unchanged.
    # 2.63.0: that "open" was yesterday's close on ~80% of days (engine/fair.py), so the table is redone with the same code,
    # bought at the next session's average price, (high + low + close) / 3. Most of the margin is gone: +1.06% -> +0.14% over the
    # market in 5 sessions, ahead in 4 of 8 years. Buying at that session's close did better than at its average (+0.75%).
    "hold": {"fee": 0.67, "fair": 1, "ret5": 0.77, "x5": 0.14, "beat5": 42.7, "bad5": 15.7, "close_x5": 0.75, "rows": [
        {"k": "hold5", "t": "تمسكه 5 جلسات (اللي التوقع محسوب عليه)", "x": 0.14, "bad": 15.7, "yrs": 4},
        {"k": "split5", "t": "نص في الأساسي ونص في الاحتياطي، 5 جلسات", "x": 0.12, "bad": 10.4, "yrs": 3},
        {"k": "st5", "t": "5 جلسات بوقف الخسارة والهدف", "x": -0.36, "bad": 20.9, "yrs": 1, "worst": -21.0},
        {"k": "hold3", "t": "تمسكه 3 جلسات بس", "x": -0.32, "bad": 11.1, "yrs": 2},
        {"k": "hold10", "t": "تمسكه 10 جلسات", "x": 0.90, "bad": 21.5, "yrs": 6, "per": 10},
        {"k": "hold1", "t": "تبيعه تاني يوم", "x": -1.06, "bad": 1.6, "yrs": 0}]},
    "source": "tools/lab_myfield.py, tools/lab_myfield2.py, tools/lab_myfield3.py, tools/lab_myfield4.py, "
              "tools/lab_myfield5.py, tools/lab_myfield6.py",
}
STEADY_TOP = 0.10   # "already in the top 10% the night before"
KEEP_DAYS = 160


def _num(x, k=2):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, k) if np.isfinite(v) else None


def _reasons(x, of, beat=None):
    h5, h1 = x.get("h5") or {}, x.get("h1") or {}
    out = [f"الأول في ترتيب توقع الخمس جلسات من {of} سهم" if x.get("rank") == 1 else
           f"رقم {x.get('rank')} في ترتيب توقع الخمس جلسات من {of} سهم"]
    if h5.get("up") is not None:
        out.append(f"فرصة يطلع في 5 جلسات {h5['up']:.0f}% (المتوسط حوالي 48%)")
    if h5.get("mid") is not None and h5.get("lo50") is not None and h5.get("hi50") is not None:
        out.append(f"نصف المرات المشابهة كانت بين {h5['lo50']:+.1f}% و{h5['hi50']:+.1f}%")
    if beat is not None:
        out.append(f"توقع بكرة: فرصة يسبق السوق {beat:.0f}%")
    if h1.get("up") is not None:
        out.append(f"فرصة يطلع بكرة {h1['up']:.0f}%")
    return out


def falling(frames, n=50):
    """The market as the lab judged it: all stocks, equal weight, under its own 50-session average on the last bar."""
    import pandas as pd
    try:
        C = pd.DataFrame({s: f["close"] for s, f in (frames or {}).items()}).sort_index()
        mk = (1 + C.pct_change(fill_method=None).mean(axis=1).fillna(0)).cumprod()
        ma = mk.rolling(n).mean()
        return bool(len(mk) > n and mk.iloc[-1] < ma.iloc[-1])
    except Exception:  # noqa: BLE001
        return False


def prev_top(fdays, day, share=STEADY_TOP):
    """The stocks in the top `share` of the 5-session ranking on the last booked night before `day`."""
    prev = [d for d in fdays or [] if d.get("date") and d["date"] < str(day) and d.get("p")]
    if not prev:
        return set()
    p = prev[-1]["p"]
    rk = {s: v[5] for s, v in p.items() if isinstance(v, list) and len(v) > 5 and v[5]}
    k = max(1, int(round(len(rk) * share)))
    return {s for s, r in rk.items() if r <= k}


def pick(fp, nd_preds=None, steady=None, fall=False):
    """fp: the forecast's list for tonight (each has rank, s, px, h1, h5). Returns {main, backup} or None.
    2.54.1: in a falling market (fall) the main pick is the first place among `steady` (last night's top 10%)."""
    # a stock that closed locked at its upper limit usually has no sellers at that price: skip it, like the home list
    rows = sorted((x for x in fp or [] if x.get("h5") and x.get("px") and x.get("lock") != "up"),
                  key=lambda x: x.get("rank") or 9999)
    if len(rows) < 2:
        return None
    beat = {p["s"]: p.get("beat") for p in nd_preds or []}
    of = len(fp)

    def one(x, role):
        h5 = x["h5"]
        return {"role": role, "s": x["s"], "px": _num(x["px"], 4), "rank": x.get("rank"), "of": of,
                "h5": {k: _num(h5.get(k)) for k in ("mid", "avg", "lo", "hi", "lo50", "hi50", "up", "big", "drop")},
                "h1": {k: _num((x.get("h1") or {}).get(k)) for k in ("mid", "up", "lo50", "hi50")},
                "beat": _num(beat.get(x["s"]), 1), "lim": x.get("lim"),
                "why": _reasons(x, of, beat.get(x["s"]))}
    main, back, why = rows[0], rows[1], None
    if fall and steady:
        ok = [x for x in rows if x["s"] in steady]
        if len(ok) >= 2:
            main = ok[0]
            back = rows[1] if rows[1]["s"] != main["s"] else rows[0]
            why = "السوق هابط، فده الأول من الأسهم اللي كانت في أعلى 10% الليلة اللي قبلها كمان (ده قلّل النزول الكبير في السوق الهابط من 16 لـ 14 من 100 أسبوع)"
    m = one(main, "main")
    if why:
        m["why"] = [why] + m["why"]
        m["rule"] = "steady"
    return {"main": m, "backup": one(back, "backup")}


def book(st, day, picks):
    """Book tonight's two once. A retrain on the same closes before anything is judged may replace them."""
    if not (day and picks):
        return st
    days = st.setdefault("days", [])
    rec = {"date": day, "main": {"s": picks["main"]["s"], "px": picks["main"]["px"]},
           "backup": {"s": picks["backup"]["s"], "px": picks["backup"]["px"]}}
    same = [d for d in days if d["date"] == day]
    if not same:
        days.append(rec)
    elif not any(k in same[0].get(r, {}) for r in ("main", "backup") for k in ("r1", "r5")):
        same[0].update(rec)
    st["days"] = days[-KEEP_DAYS:]
    return st


def _market(frames, day, h, cache):
    key = (day, h)
    if key not in cache:
        rs = []
        for f in frames.values():
            idx = cache.setdefault(("idx", id(f)), [str(t.date()) for t in f.index])
            if day in idx:
                i = idx.index(day)
                if i + h < len(idx):
                    rs.append(float(f["close"].iloc[i + h]) / float(f["close"].iloc[i]) - 1)
        cache[key] = float(np.median(rs)) if len(rs) >= 20 else None
    return cache[key]


def judge(st, frames):
    """Fill each booked pick's return after 1 and 5 sessions, and the market's (median stock) over the same days."""
    cache = {}
    for d in st.get("days", []):
        if d.get("done"):
            continue
        full = True
        for role in ("main", "backup"):
            p = d.get(role) or {}
            f = frames.get(p.get("s"))
            if f is None:
                full = False
                continue
            idx = [str(t.date()) for t in f.index]
            if d["date"] not in idx:
                full = False
                continue
            i = idx.index(d["date"])
            base = float(f["close"].iloc[i])
            for h in (1, 5):
                if f"r{h}" in p:
                    continue
                if i + h < len(idx):
                    m = _market(frames, d["date"], h, cache)
                    if m is None:
                        full = False
                        continue
                    p[f"r{h}"] = round((float(f["close"].iloc[i + h]) / base - 1) * 100, 2)
                    p[f"m{h}"] = round(m * 100, 2)
                    p[f"to{h}"] = str(f.index[i + h].date())
                else:
                    full = False
            last = min(i + 5, len(idx) - 1)
            p["now"] = round((float(f["close"].iloc[last]) / base - 1) * 100, 2)
            p["now_d"] = str(f.index[last].date())
        if full and all("r5" in (d.get(r) or {}) for r in ("main", "backup")):
            d["done"] = True
    return st


def record(st):
    out = {}
    for role in ("main", "backup"):
        for h in (1, 5):
            rows = [(d[role][f"r{h}"], d[role][f"m{h}"]) for d in st.get("days", []) if f"r{h}" in (d.get(role) or {})]
            if rows:
                x = [a - b for a, b in rows]
                out[f"{role}{h}"] = {"n": len(rows), "beat_pct": round(100 * sum(v > 0 for v in x) / len(x)),
                                     "excess_pct": round(float(np.mean(x)), 2), "up_pct": round(100 * sum(a > 0 for a, _ in rows) / len(rows))}
    return out


def backfill(st, fdays):
    """Nights before فيلدي existed: the forecast booked its whole ranking every evening before the next session
    (docs/forecast.json days), so its first and second place are exactly what فيلدي would have shown. Added once,
    marked as taken from that log."""
    if st.get("backfilled") or not fdays:
        return st
    have = {d["date"] for d in st.get("days", [])}
    rows = []
    for d in fdays:
        p = d.get("p") or {}
        if d.get("date") in have or not p:
            continue
        top = sorted(((v[5], s, v[0]) for s, v in p.items() if isinstance(v, list) and len(v) > 5), key=lambda x: x[0])
        if len(top) < 2:
            continue
        rows.append({"date": d["date"], "main": {"s": top[0][1], "px": top[0][2]}, "backup": {"s": top[1][1], "px": top[1][2]},
                     "from_log": True})
    st["days"] = sorted(rows + st.get("days", []), key=lambda d: d["date"])[-KEEP_DAYS:]
    st["backfilled"] = True
    return st


def update(st, day, fp, nd_preds, frames, fresh_ok=True, fdays=None, market=None):
    backfill(st, fdays)
    if fresh_ok and fp:
        fall = falling(market or frames)      # the lab judged the rule on every stock, not only the followed ones
        pk = pick(fp, nd_preds, steady=prev_top(fdays, day) if fall else None, fall=fall)
        if pk:
            st["today"] = dict(pk, date=day)
            book(st, day, pk)
    judge(st, frames)
    st["record"] = record(st)
    st["study"] = STUDY
    return st


MAX_PTS = 80   # one point per run: the signals cron runs every ~15 minutes, a session is 4.5 hours


def track(st, quotes):
    """2.41.0: the session's path for the evening's two picks, so the card can show where each one opened, where
    it is now (or closed) and a small line through the day. Points come from the same 15-minute-delayed
    TradingView quotes the cards use, one per run, first point at the open (10:00 Cairo). Kept for the session
    after the picks were chosen; `for` says which picks, so the page shows it on the right card even after
    tonight's new picks replace them. Changes nothing about the picks or their judging."""
    t = st.get("today") or {}
    picked = str(t.get("date") or "")
    syms = [(t.get(k) or {}).get("s") for k in ("main", "backup")]
    syms = [s for s in syms if s]
    if not syms or not picked:
        return st
    q0 = (quotes or {}).get(syms[0]) or {}
    day = str(q0.get("day") or "")
    if not day or day <= picked:       # no session yet since the picks were made (night, weekend, holiday)
        return st
    it = st.get("intraday") or {}
    if it.get("date") != day or it.get("for") != picked:
        it = {"date": day, "for": picked}
    for s in syms:
        q = (quotes or {}).get(s) or {}
        p, o = q.get("price"), q.get("open")
        if str(q.get("day") or "") != day or not p or not o:
            continue
        hm = str(q.get("at") or "")[11:16] or None
        row = it.get(s) or {"pts": [["10:00", round(float(o), 3)]]}
        row.update(o=round(float(o), 3), c=round(float(p), 3), at=hm,
                   h=round(float(q.get("high") or max(o, p)), 3), l=round(float(q.get("low") or min(o, p)), 3),
                   prev=q.get("prev_close"))
        if hm:
            pts = row["pts"]
            if pts and pts[-1][0] >= hm:
                if pts[-1][0] == hm and len(pts) > 1:
                    pts[-1] = [hm, row["c"]]
            else:
                pts.append([hm, row["c"]])
            row["pts"] = pts[-MAX_PTS:]
        it[s] = row
    st["intraday"] = it
    return st

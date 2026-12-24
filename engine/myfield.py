"""2.40.0: فيلدي, the owner's field. Every evening one main stock and one backup, booked before the next session and
judged after 1 and 5 sessions against the market (the median stock), so the app shows how the pick really did.

Which rule: tools/lab_myfield.py (walk-forward 2019-2026, 1,871 days never trained on) compared six daily rules for
one stock a day. The plain 5-session forecast's first place beat every filtered version (a liquidity cut, a
next-day confirmation, a calm-stocks cut all made it worse) and was ahead of the market in all 8 years:
+2.28% over the market in 5 sessions on average, ahead in 56.8% of weeks, before commission. The second place
(the backup) +1.55%, ahead in 54.9%. It is still one stock: in 12.4% of weeks the main pick fell more than 5%."""
import numpy as np

STUDY = {
    "rule": "الأول والتاني في ترتيب توقع الخمس جلسات",
    "years": "2019-2026", "days": 1877, "pos_years": 8, "of_years": 8,
    # 2.54.0: re-judged on the 5-session forecast's LightGBM trees (tools/lab_myfield2.py, 24 Dec); x1/beat1/up5 are from
    # the 2.39 study (the next-day numbers did not change, the next-day model is the same)
    "main": {"x5": 2.23, "beat5": 58.0, "up5": 55.3, "bad5": 12.1, "x1": 1.07, "beat1": 57.7},
    "backup": {"x5": 1.85, "beat5": 54.9, "up5": 56.4, "bad5": 11.0, "x1": 0.79, "beat1": 54.0},
    # the same pick on days the market (all stocks, equal weight) was under its 50-session average: 540 of 1,877 days
    "bear": {"days": 540, "x5": 1.58, "beat5": 59.6, "bad5": 15.4, "pos_years": 8},
    "tried": ["ترتيب الخمس جلسات بس (اللي اتختار)", "مع شرط سيولة عالية", "مع شرط توقع بكرة", "جمع ترتيب بكرة والخمس جلسات",
              "مع استبعاد الأسهم العنيفة", "إنه يفضل على نفس السهم طول ما هو في أعلى 5 (أقل تغيير بس أقل مكسب)"],
    "source": "tools/lab_myfield.py, tools/lab_myfield2.py",
}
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


def pick(fp, nd_preds=None):
    """fp: the forecast's list for tonight (each has rank, s, px, h1, h5). Returns {main, backup} or None."""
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
    return {"main": one(rows[0], "main"), "backup": one(rows[1], "backup")}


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


def update(st, day, fp, nd_preds, frames, fresh_ok=True, fdays=None):
    backfill(st, fdays)
    if fresh_ok and fp:
        pk = pick(fp, nd_preds)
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

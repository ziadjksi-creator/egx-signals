"""What changed since the last session: a short daily note the team writes from its own records.

Information only (added in 1.6.2 as a team capability). It compares a small snapshot of this session (market
direction, breadth, the entry gate, the watch list, the system's open paper trades, the تنبؤ list that was booked,
and how complete tonight's data is) with the last snapshot of the previous session, and writes plain Egyptian
Arabic lines. It never changes a rule, a book or a trade, and it judges nothing: it only says what moved.
"""

REG_AR = {"bull": "صاعد", "bear": "هابط", "side": "عرضي", "neutral": "محايد", "range": "عرضي"}


def snapshot(sig, jc=None):
    sig, jc = sig or {}, jc or {}
    m = sig.get("market") or {}
    ex = ((sig.get("agents") or {}).get("executive")) or {}
    day = sig.get("bar_date")
    decs = ex.get("decisions") or []
    booked = next((d for d in jc.get("days") or [] if d.get("date") == day and not d.get("void")), None)
    pc = jc.get("pool_check") or {}
    h = sig.get("health") or {}
    return {
        "date": day,
        "regime": m.get("regime") or sig.get("regime"),
        "breadth": m.get("breadth50"),
        "index": m.get("index_change_pct"),
        "gate": bool(ex.get("gate_closed")),
        "watch": sorted({d.get("symbol") for d in decs if d.get("symbol")}),
        "buy": sum(1 for d in decs if "اشتري" in str(d.get("action") or "")),
        "open": (sig.get("account") or {}).get("active"),
        "jc": [x.get("s") for x in (booked or {}).get("picks") or []],
        "pool": [pc.get("n"), pc.get("of")] if pc.get("date") == day and pc.get("of") else None,
        "stale": h.get("stale_days"),
    }


def _tk(s):
    return str(s).replace(".CA", "")


def lines(prev, cur):
    """Plain lines comparing two snapshots. With no previous session yet, describe today only."""
    out = []
    reg = REG_AR.get(cur.get("regime"), cur.get("regime") or "—")
    if not prev:
        out.append(f"أول ملاحظة للفريق: السوق {reg}، وباب الدخول {'مقفول' if cur.get('gate') else 'مفتوح'}.")
        return out
    pr = REG_AR.get(prev.get("regime"), prev.get("regime") or "—")
    out.append(f"اتجاه السوق اتغير من {pr} لـ {reg}." if pr != reg else f"اتجاه السوق زي ما هو: {reg}.")
    b0, b1 = prev.get("breadth"), cur.get("breadth")
    if isinstance(b0, (int, float)) and isinstance(b1, (int, float)):
        d = round(b1 - b0)
        out.append(f"الأسهم اللي فوق متوسط 50 يوم: {round(b0)}% ← {round(b1)}%"
                   + (" (تقريبًا زي ما هي)." if abs(d) < 2 else (" (اتحسنت)." if d > 0 else " (ضعفت).")))
    if prev.get("gate") != cur.get("gate"):
        out.append("باب الدخول اتقفل: النظام مش هيفتح صفقات جديدة لحد ما السوق يتحسن." if cur.get("gate")
                   else "باب الدخول اتفتح: النظام ممكن يفتح صفقات جديدة لو فيه كارت مناسب.")
    else:
        out.append("باب الدخول لسه " + ("مقفول." if cur.get("gate") else "مفتوح."))
    w0, w1 = set(prev.get("watch") or []), set(cur.get("watch") or [])
    new, gone = sorted(w1 - w0), sorted(w0 - w1)
    if new or gone:
        s = []
        if new:
            s.append("دخلوا القايمة: " + "، ".join(_tk(x) for x in new[:6]) + (f" و{len(new) - 6} كمان" if len(new) > 6 else ""))
        if gone:
            s.append("خرجوا منها: " + "، ".join(_tk(x) for x in gone[:6]) + (f" و{len(gone) - 6} كمان" if len(gone) > 6 else ""))
        out.append(" • ".join(s) + ".")
    elif w1:
        out.append(f"قايمة الكروت زي ما هي ({len(w1)} سهم).")
    o0, o1 = prev.get("open"), cur.get("open")
    if isinstance(o0, int) and isinstance(o1, int) and o0 != o1:
        out.append(f"صفقات النظام المفتوحة على الورق: {o0} ← {o1}.")
    j0, j1 = set(prev.get("jc") or []), cur.get("jc") or []
    if j1:
        same = len(j0 & set(j1))
        out.append(f"تنبؤ سجّل {len(j1)} سهم للجلسة الجاية" + (f"، منهم {same} كانوا في قايمة امبارح." if j0 else "."))
    p = cur.get("pool")
    if p and p[1] and p[0] < 0.6 * p[1]:
        out.append(f"⚠️ بيانات الليلة ناقصة: {p[0]} سهم بس من {p[1]} عندهم سعر الإقفال، فالقوايم الجديدة مستنية.")
    return out


def update(state, sig, jc=None):
    """state: the previous result (or None). Keeps the last snapshot of the previous session as `prev`."""
    st = dict(state or {})
    cur = snapshot(sig, jc)
    if not cur.get("date"):
        return st
    old = st.get("cur")
    if old and old.get("date") and old["date"] != cur["date"]:
        if old["date"] < cur["date"]:
            st["prev"] = old
        else:
            return st   # an older bar never replaces a newer one
    st["cur"] = cur
    prev = st.get("prev")
    st["lines"] = lines(prev, cur)
    st["since"] = (prev or {}).get("date")
    st["note_ar"] = "ملاحظة بيكتبها الفريق من سجلاته بس. معلومة، مش توصية، وما بتغيّرش أي قاعدة."
    return st

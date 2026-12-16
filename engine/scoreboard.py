"""The team's scoreboard: every member's forward record side by side, with its honest sample size.

Information only. It reads records the team already keeps (signals.json, employee.json, jumpcast.json, desk.json)
and never changes a rule, a book or a trade. A member whose record is still small is shown as "too early", never
as good or bad: with fewer than NEED judged items a hit rate or an average says almost nothing.
"""
import datetime as dt
import json
import os

NEED = 30            # judged items before any verdict (the same bar the live test and the desk use)
NEED_DAYS = 20       # تنبؤ is judged per day, 8 stocks a day


def _row(key, who, what, n, need, value, base, unit, better="higher", pending=None):
    if not n:
        status, verdict = "none", "لسه مفيش حاجة اتحكم عليها"
    elif n < need:
        status, verdict = "early", f"لسه بدري على أي حكم (محتاج {need} على الأقل)"
    elif value is None or base is None:
        status, verdict = "early", "العدد كفاية بس مفيش رقم مقارنة لسه"
    else:
        ahead = value > base if better == "higher" else value < base
        status = "ahead" if ahead else "behind"
        verdict = "أحسن من المقارنة لحد دلوقتي (لسه مش مثبت إحصائيًا)" if ahead else "مش أحسن من المقارنة لحد دلوقتي"
    r2 = lambda v: round(v, 3 if unit == "" else 2) if isinstance(v, (int, float)) else v  # noqa: E731
    return {"key": key, "who": who, "what": what, "n": n or 0, "need": need, "value": r2(value), "base": r2(base),
            "unit": unit, "better": better, "status": status, "verdict_ar": verdict, "pending": pending or 0}


def build(sig, emp, jc, desk, now=None):
    sig, emp, jc, desk = sig or {}, emp or {}, jc or {}, desk or {}
    J = sig.get("journal") or {}
    rows = []

    # شادي: before he sends an idea he says how likely Shadia is to pass it; Brier score, lower is better,
    # and 0.25 is what always saying 50% gets
    br = (((emp.get("team") or {}).get("calib") or {}).get("brier")) or []
    rows.append(_row("shady", "شادي", "بيتوقع شاديه هتقبل فكرته ولا لأ (Brier، الأقل أحسن)", len(br), NEED,
                     round(sum(br) / len(br), 3) if br else None, 0.25, "", better="lower"))

    # the committee: every good-quality card, followed on paper, against all stocks on the same days
    s = J.get("signals") or {}
    rows.append(_row("committee", "اللجنة", "كروت النظام على الورق: متوسط الصفقة قبل العمولة مقابل أي سهم",
                     s.get("closed"), NEED, s.get("avg_gross_pct"), (s.get("bench") or {}).get("avg_gross_pct"), "%",
                     pending=s.get("open")))

    # Shady's ideas that cleared Shadia, followed on paper
    i = J.get("ideas") or {}
    rows.append(_row("ideas", "أفكار شادي", "الأفكار اللي عدّت شاديه على الورق: متوسط الصفقة مقابل صفر",
                     i.get("closed"), NEED, i.get("avg_ret_pct"), 0.0, "%", pending=i.get("open")))

    # the analyst desk: its picks against the average of its own pool, after the holding period
    p = ((desk.get("summary") or {}).get("picks")) or {}
    rows.append(_row("desk", "مكتب المحللين", "اختيارات المكتب فوق متوسط الأسهم اللي اختار منها",
                     p.get("days"), NEED, p.get("avg_excess_pct"), 0.0, "%",
                     pending=(desk.get("summary") or {}).get("pending")))

    # تنبؤ: how many of its picks really jumped 5%+, against what its own out-of-sample study promised
    lv = jc.get("live") or {}
    rows.append(_row("jumpcast", "تنبؤ", "نسبة الأسهم اللي قفزت 5%+ فعلًا مقابل اللي النموذج وعد بيه",
                     lv.get("days"), NEED_DAYS, lv.get("hit_pct"), lv.get("expected_pct"), "%",
                     pending=sum(1 for d in jc.get("days") or [] if not d.get("done") and not d.get("void"))))

    # 2.0.3: the «don't enter» voice (market gate / committee «راقب» and «رفض»): the setups it kept us out of,
    # followed on paper by Shady with the journal's own rules (employee.json whatif). If they lose on average the
    # block was right, so lower is better. Forward-only information: it never opens or blocks anything itself.
    wi = [w for w in emp.get("whatif") or [] if isinstance(w, dict)]
    shut = [w for w in wi if w.get("status") in ("win", "loss") and isinstance(w.get("ret"), (int, float))]
    live = [w["unrealized_pct"] for w in wi if w.get("status") == "open" and isinstance(w.get("unrealized_pct"), (int, float))]
    g = _row("gate", "صوت «ما تدخلش»", "الفرص اللي اتمنعت (السوق هابط أو اللجنة قالت راقب/رفض) متابعة على الورق: "
             "متوسط الصفقة، ولو بالسالب يبقى المنع كان صح", len(shut), NEED,
             sum(w["ret"] for w in shut) / len(shut) if shut else None, 0.0, "%", better="lower",
             pending=sum(1 for w in wi if w.get("status") in ("open", "pending")))
    if live:
        g["now_ar"] = (f"دلوقتي {len(live)} صفقة ممنوعة مفتوحة على الورق متوسطها \u2066{sum(live) / len(live):+.2f}%\u2069 "
                       "(مش محسوبة لسه، بتتحسب لما تقفل)")
    rows.append(g)

    # the whole system's live test (the account's rules, on paper)
    lt = J.get("live_test") or {}
    rows.append(_row("system", "النظام كله", "الاختبار الحي لقواعد الحساب: متوسط الصفقة بعد العمولة مقابل الاختبار التاريخي",
                     lt.get("n"), lt.get("early_n") or NEED, lt.get("avg_net_pct"), (lt.get("backtest") or {}).get("avg_net_pct"), "%",
                     pending=lt.get("gated_open")))

    judged = [r for r in rows if r["status"] in ("ahead", "behind")]
    if not judged:
        head = "لسه بدري على الحكم على أي حد في الفريق: كل السجلات لسه أصغر من الحد الأدنى."
    else:
        head = f"{len(judged)} من {len(rows)} عندهم سجل كفاية للمقارنة؛ الباقي لسه بدري."
    return {"generated": (now or dt.datetime.now(dt.timezone.utc)).strftime("%Y-%m-%dT%H:%MZ"), "rows": rows,
            "head_ar": head,
            "note_ar": "معلومة بس: اللوحة دي ما بتغيّرش أي قاعدة ولا بتفتح صفقة. أي رقم فوق المقارنة قبل الحد الأدنى ممكن يكون صدفة."}


def _load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write(docs_dir, now=None):
    """Rebuild docs/scoreboard.json from the records in docs_dir. Returns the board."""
    L = lambda n: _load(os.path.join(docs_dir, n))  # noqa: E731
    board = build(L("signals.json"), L("employee.json"), L("jumpcast.json"), L("desk.json"), now=now)
    with open(os.path.join(docs_dir, "scoreboard.json"), "w", encoding="utf-8") as f:
        json.dump(board, f, ensure_ascii=False, indent=1)
    return board


if __name__ == "__main__":
    import sys
    b = write(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs"))
    for r in b["rows"]:
        print(r["who"], r["n"], r["value"], r["base"], r["status"])

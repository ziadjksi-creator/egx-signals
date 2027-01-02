"""The team's scoreboard: every member's forward record side by side, with its honest sample size.

Information only. It reads records the team already keeps (signals.json, employee.json, jumpcast.json, desk.json,
nextday.json)
and never changes a rule, a book or a trade. A member whose record is still small is shown as "too early", never
as good or bad: with fewer than NEED judged items a hit rate or an average says almost nothing.
"""
import datetime as dt
import json
import os

NEED = 30            # judged items before any verdict (the same bar the live test and the desk use)
NEED_DAYS = 20       # تنبؤ is judged per day, 8 stocks a day


AR_MONTHS = ("يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر")
AR_DAYS = ("الاتنين", "التلات", "الأربع", "الخميس", "الجمعة", "السبت", "الأحد")


def _is_td():
    try:
        from engine.calendar_egx import Calendar
        return Calendar().is_trading_day
    except Exception:  # noqa: BLE001 - no calendar: Sun-Thu is close enough for an estimate
        return lambda d: d.weekday() in (6, 0, 1, 2, 3)


def verdict_day(days, need, is_td=None):
    """2.99.8 team capability: when a member judged once per session reaches its bar. `days` are its booked days
    (dicts with "date", "done", "void"). Each day is judged after the session that follows it, and one new day is
    booked per session. Returns (the session after which the need-th day is judged, nights still missing), or None
    when the bar is already reached or nothing is booked. An estimate on today's calendar: a holiday announced later
    moves it. Information only."""
    is_td = is_td or _is_td()
    live = [d for d in days or [] if isinstance(d, dict) and d.get("date") and not d.get("void")]
    done = sum(1 for d in live if d.get("done"))
    left = need - done
    if left <= 0 or not live:
        return None
    pend = sorted(d["date"] for d in live if not d.get("done"))
    nxt = lambda x: next(x + dt.timedelta(days=k) for k in range(1, 40) if is_td(x + dt.timedelta(days=k)))  # noqa: E731
    if left <= len(pend):
        return nxt(dt.date.fromisoformat(pend[left - 1][:10])), left
    d = dt.date.fromisoformat((pend[-1] if pend else max(x["date"] for x in live))[:10])
    for _ in range(left - len(pend) + 1):   # the missing days are booked one per session, the last is judged one later
        d = nxt(d)
    return d, left


def _nights(n):
    return "ليلة واحدة" if n == 1 else "ليلتين" if n == 2 else f"{n} ليالي" if n <= 10 else f"{n} ليلة"


def _eta(row, days, need, is_td=None):
    v = verdict_day(days, need, is_td)
    if v and row["status"] in ("none", "early"):
        d, left = v
        row["eta"] = d.isoformat()
        row["eta_ar"] = (f"📅 أول حكم: بعد جلسة {AR_DAYS[d.weekday()]} {d.day} {AR_MONTHS[d.month - 1]} لو مفيش إجازة جديدة "
                         f"(لسه {_nights(left)}). لحد كده أي رقم ممكن يكون صدفة.")
    return row


WARN_PCT = 5.0       # 2.40.8: an «early warning» shows only when the record so far would happen by luck less than this often


def _tail(k, n, p, low=True):
    """Exact binomial chance (in %) of k or fewer (low) / k or more (high) wins out of n when each wins with chance p."""
    from math import comb
    if not n or p is None or not 0 < p < 1:
        return None
    ks = range(0, k + 1) if low else range(k, n + 1)
    return round(min(sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in ks), 1.0) * 100, 2)


def _warn(row, luck_pct, text):
    """2.40.8 team capability: an early-warning voice. A record still too small for a verdict can already be so far
    from its comparison that luck explains it rarely. It says so plainly, with the sample size and the caveat that
    trades on the same days move together (so the real chance is bigger than the number). Information only: it
    never changes a rule, a book or a trade, and it is unproven like any new idea."""
    if luck_pct is None or row["status"] not in ("early",) or luck_pct >= WARN_PCT:
        return row
    row["luck_pct"] = luck_pct
    row["warn_ar"] = (f"⚠️ إنذار مبكر: {text}؛ فرصة إن ده يحصل بالصدفة حوالي {luck_pct:g}% بس. "
                      "لسه بدري على حكم، واللي في نفس الأيام بيتحركوا سوا فالفرصة الحقيقية أكبر من الرقم ده. "
                      "معلومة للمتابعة، مش بتغيّر أي قاعدة.")
    return row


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


def build(sig, emp, jc, desk, now=None, nd=None, is_td=None):
    sig, emp, jc, desk, nd = sig or {}, emp or {}, jc or {}, desk or {}, nd or {}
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
    bw = ((s.get("bench") or {}).get("win_pct"))
    n_c, wr_c = s.get("closed") or 0, s.get("win_rate_pct")
    if n_c and isinstance(wr_c, (int, float)) and isinstance(bw, (int, float)):
        k = round(wr_c * n_c / 100)
        _warn(rows[-1], _tail(k, n_c, bw / 100), f"{k} بس كسبوا من {n_c} كارت (بعد العمولة)، وأي سهم في نفس الأيام بيكسب {bw:g}% من المرات قبل العمولة")

    # Shady's ideas that cleared Shadia, followed on paper
    i = J.get("ideas") or {}
    rows.append(_row("ideas", "أفكار شادي", "الأفكار اللي عدّت شاديه على الورق: متوسط الصفقة مقابل صفر",
                     i.get("closed"), NEED, i.get("avg_ret_pct"), 0.0, "%", pending=i.get("open")))
    n_i, wr_i = i.get("closed") or 0, i.get("win_rate_pct")
    if n_i and isinstance(wr_i, (int, float)) and isinstance(bw, (int, float)):
        k = round(wr_i * n_i / 100)
        _warn(rows[-1], _tail(k, n_i, bw / 100), f"{k} بس كسبوا من {n_i} فكرة، وأي سهم بيكسب {bw:g}% من المرات قبل العمولة")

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
    _eta(rows[-1], jc.get("days"), NEED_DAYS, is_td)
    if isinstance(lv.get("p_low_pct"), (int, float)) and lv.get("luck_n"):
        _warn(rows[-1], float(lv["p_low_pct"]), f"{lv.get('hits', 0)} بس قفزوا من {lv['luck_n']} سهم، والنموذج كان متوقع حوالي "
              f"{lv.get('exp_hits')} بفرصه هو نفسه")

    # 2.99.7 team capability: توقع بكرة on the board. Every evening its ten most likely to beat the market next session
    # are booked and judged once (nextday.json); the row compares how many really beat the market with what the
    # model itself said for them. Counted in DAYS (the ten of one evening move together), the same bar as تنبؤ.
    # Information only: it changes no list, rule or trade, and a lead before the bar may be luck.
    nl = nd.get("live") or {}
    rows.append(_row("nextday", "توقع بكرة", "أعلى 10 كل ليلة: نسبة اللي غلبوا السوق فعلًا في الجلسة اللي بعدها مقابل اللي النموذج قاله",
                     nl.get("days"), NEED_DAYS, nl.get("top_hit_pct"), nl.get("said_pct"), "%",
                     pending=sum(1 for d in nd.get("days") or [] if isinstance(d, dict) and not d.get("done"))))
    _eta(rows[-1], nd.get("days"), NEED_DAYS, is_td)
    n_t, h_t, said = nl.get("top_picks") or 0, nl.get("top_hits"), nl.get("said_pct")
    if n_t and isinstance(h_t, int) and isinstance(said, (int, float)):
        rows[-1]["picks_ar"] = f"{h_t} من {n_t} سهم غلبوا السوق في {nl.get('days')} ليلة"
        _warn(rows[-1], _tail(h_t, n_t, said / 100), f"{h_t} بس غلبوا السوق من {n_t} سهم، والنموذج كان قايل {said:g}%")

    # 2.0.3: the «don't enter» voice (market gate / committee «راقب» and «رفض»): the setups it kept us out of,
    # followed on paper by Shady with the journal's own rules (employee.json whatif). If they lose on average the
    # block was right, so lower is better. Forward-only information: it never opens or blocks anything itself.
    wi = [w for w in emp.get("whatif") or [] if isinstance(w, dict)]
    shut = [w for w in wi if w.get("status") in ("win", "loss") and isinstance(w.get("ret"), (int, float))]
    live = [w["unrealized_pct"] for w in wi if w.get("status") == "open" and isinstance(w.get("unrealized_pct"), (int, float))]
    # 2.73.0: rows that left the book (oldest closed ones) still count, from the running tally employee_life keeps
    arc = emp.get("whatif_archive") if isinstance(emp.get("whatif_archive"), dict) else {}
    an = int(arc.get("win") or 0) + int(arc.get("loss") or 0)
    n_all = len(shut) + an
    g = _row("gate", "صوت «ما تدخلش»", "الفرص اللي اتمنعت (السوق هابط أو اللجنة قالت راقب/رفض) متابعة على الورق: "
             "متوسط الصفقة، ولو بالسالب يبقى المنع كان صح", n_all, NEED,
             (sum(w["ret"] for w in shut) + float(arc.get("sum_ret") or 0)) / n_all if n_all else None, 0.0, "%", better="lower",
             pending=sum(1 for w in wi if w.get("status") in ("open", "pending")))
    if live:
        g["now_ar"] = (f"دلوقتي {len(live)} صفقة ممنوعة مفتوحة على الورق متوسطها \u2066{sum(live) / len(live):+.2f}%\u2069 "
                       "(مش محسوبة لسه، بتتحسب لما تقفل)")
    rows.append(g)
    if n_all and isinstance(bw, (int, float)):
        k = sum(1 for w in shut if w["ret"] > 0) + int(arc.get("pos") or 0)
        _warn(g, _tail(k, n_all, bw / 100, low=False),
              f"{k} من {n_all} فرصة اتمنعت كانت هتكسب، أكتر من المعتاد ({bw:g}%)، يعني المنع ممكن بيضيّع فرص")

    # the whole system's live test (the account's rules, on paper)
    lt = J.get("live_test") or {}
    rows.append(_row("system", "النظام كله", "الاختبار الحي لقواعد الحساب: متوسط الصفقة بعد العمولة مقابل الاختبار التاريخي",
                     lt.get("n"), lt.get("early_n") or NEED, lt.get("avg_net_pct"), (lt.get("backtest") or {}).get("avg_net_pct"), "%",
                     pending=lt.get("gated_open")))

    warned = [r for r in rows if r.get("warn_ar")]
    judged = [r for r in rows if r["status"] in ("ahead", "behind")]
    if not judged:
        head = "لسه بدري على الحكم على أي حد في الفريق: كل السجلات لسه أصغر من الحد الأدنى."
    else:
        head = f"{len(judged)} من {len(rows)} عندهم سجل كفاية للمقارنة؛ الباقي لسه بدري."
    return {"generated": (now or dt.datetime.now(dt.timezone.utc)).strftime("%Y-%m-%dT%H:%MZ"), "rows": rows,
            "head_ar": head + (f" فيه {len(warned)} إنذار مبكر (مش حكم) تحت." if warned else ""),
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
    board = build(L("signals.json"), L("employee.json"), L("jumpcast.json"), L("desk.json"), now=now, nd=L("nextday.json"))
    # 2.99.7 fix: Shady's half-hourly round rebuilt the board without the «what changed since the last session» note
    # that the evening run adds (run.py), so that card vanished from the page within half an hour. It is kept now.
    old = L("scoreboard.json")
    if isinstance(old, dict) and isinstance(old.get("daychange"), dict):
        board["daychange"] = old["daychange"]
    with open(os.path.join(docs_dir, "scoreboard.json"), "w", encoding="utf-8") as f:
        json.dump(board, f, ensure_ascii=False, indent=1)
    return board


if __name__ == "__main__":
    import sys
    b = write(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs"))
    for r in b["rows"]:
        print(r["who"], r["n"], r["value"], r["base"], r["status"])

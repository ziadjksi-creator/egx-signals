"""The company (0.89.0): every member has a job, a goal measured in real numbers, and a manager who checks it.

Until now each member had a role and a few counts. Counts say how busy someone was, not whether the work moved the
company toward its one goal: an edge on the Egyptian market proven on what really happened. So:

1. The org: the owner (عربي) at the top, Rashid runs the place, and four departments under him.
2. A job card per member: title, department, mission in one sentence, duties, and two or three KPIs. Each KPI is
   computed from the team's real records with a fixed target; with too little data it says "لسه" instead of a
   number. Nothing is estimated or made up.
3. What each one did today (their own messages in the room, Shady's day log) and what comes next for them.
4. A weekly review on the night round: every KPI is snapshotted, the member of the week is the one who met the
   most of their targets, and whoever missed one gets a focus line from Rashid. The history of the last 12 weeks is
   kept so a trend is visible.
5. Rashid screens Shady's own questions before he studies them: a question that cannot lead to an idea testable on
   EGX prices and volumes (cloud computing, accounting fraud from financial statements) leaves the queue, with the
   reason said in the room. The owner's lessons, the curriculum and the weekly radar are never screened.

Hard limits: nothing here changes a trading rule, the account or money, or calls a model.
"""
import datetime as dt
import re

OWNER = "عربي"
NAME = "شركة egx-signals"
GOAL_AR = "ميزة ثابتة في البورصة المصرية، متثبتة على اللي حصل فعلًا مش على الورق بس"
KEEP_WEEKS = 12
SCREEN_FROM = ("فضوله",)          # only his own follow-up questions are screened
SCREEN_PER_ROUND = 30

# words that tie a question to something we can test on EGX prices and volumes
ON_TOPIC = re.compile(
    r"سهم|أسهم|أسواق|اسواق|موسم|اسهم|البورصة|بورصة|السوق|سوق|مؤشر|EGX|EGX30|تداول|سعر|أسعار|اسعار|شمع|حجم|سيول|متوسط|RSI|MACD|"
    r"زخم|تذبذب|اختبار|باك ?تست|backtest|overfit|Overfit|صفق|دعم|مقاوم|اتجاه|ترند|عمول|منح|تجزئ|توزيع|"
    r"vol_ratio|dist_|rsi|ma\d|قمة|قاع|فجوة|جاب|gap|breakout|اختراق|ارتداد|momentum|volatility|walk.?forward|WFA",
    re.I)

ORG = [
    {"ar": "الإدارة", "icon": "🧭", "members": ["رشيد"]},
    {"ar": "البحث والاختراع", "icon": "🔬", "members": ["شادي", "يوسف"]},
    {"ar": "الجودة والمخاطر", "icon": "🛡️", "members": ["شاديه", "نادر"]},
    {"ar": "المنتج", "icon": "🎨", "members": ["سليم"]},
]

CHARTER = {
    "رشيد": {"title": "مدير العمليات", "reports_to": OWNER,
             "mission": "يخلّي كل واحد شغال على أهم حاجة تقرّبنا من الهدف، ويراجع الكل كل أسبوع بالأرقام",
             "duties": ["يكتب خطة كل جولة: مين يفحص إيه ومين يذاكر إيه", "يشيل من طابور شادي أي سؤال مش هيوصلنا لفكرة تتجرب",
                        "يرسم خريطة التوقع كل ليلة: بيسبق السوق في أنهي أنواع وبيقع في أنهي", "يعمل المراجعة الأسبوعية ويختار زميل الأسبوع"]},
    "شادي": {"title": "باحث أول", "reports_to": "رشيد",
             "mission": "يحوّل المذاكرة والأبحاث لأفكار تتجرب على تاريخ البورصة المصرية، ويراجع أفكار شاديه بعين السوق دلوقتي",
             "duties": ["يذاكر أسئلة في صميم الشغل ويطلع منها فكرة قابلة للاختبار", "يجرّب كل فكرة على تاريخ الأسهم قبل ما يبعتها",
                        "يراجع كل فكرة عدّت عند شاديه على آخر سنتين وبعد العمولات"]},
    "يوسف": {"title": "مخترع", "reports_to": "رشيد",
             "mission": "يدوّر على الأماكن اللي محدش جرّبها ويطلّع منها أفكار جديدة تستحق الفحص",
             "duties": ["يرسم خريطة كل اللي الفريق جرّبه", "يخترع كل ليلة في الأماكن الفاضية بالأدوات الجديدة",
                        "يبعت أحسن اختراعاته لتطور شاديه"]},
    "شاديه": {"title": "رئيسة الجودة", "reports_to": "رشيد",
              "mission": "متعدّيش فكرة غير لو صمدت على التاريخ كله وعلى تاريخ ماشافتوش، والواقع يأكد حكمها",
              "duties": ["تفحص كل فكرة جديدة بأشد الفحوصات", "تطوّر أفكار بنفسها بالتطور على التدريب بس",
                         "تتابع أحكامها في الصفقات الحقيقية على الورق"]},
    "نادر": {"title": "مدير المخاطر", "reports_to": "شاديه",
             "mission": "يلاقي الثغرة قبل ما تكلّفنا فلوس، ويقلل اللي بيضيع في التنفيذ",
             "duties": ["يدوّر في كل فكرة عدّت على مكسب متركّز أو أيام السوق كله بيتحرك فيها", "يوقف اقتراح أي فكرة لحد ما ثغرتها تتقفل",
                        "معمل التنفيذ: يقيس أحسن طريقة تحط بيها أمر الشرا والبيع", "يقارن سعر الاختبار بسعر الجلسة الحقيقي كل يوم"]},
    "سليم": {"title": "مصمم المنتج", "reports_to": "رشيد",
             "mission": "يخلّي التطبيق سهل وواضح ومريح بمعايير Apple وSamsung، وكل تغيير يتقاس برقم",
             "duties": ["يفحص التطبيق بالأرقام كل جولة", "يظبط الحاجات الصغيرة في حدود ثابتة وتترجع بزرار",
                        "يعرض عليك أي تغيير أكبر قبل ما يتعمل"]},
}



def _clip(x, n):
    """2.36.3: a long line ends at a whole word with "…", not in the middle of one ("وإيه اللي بيحصل ل")."""
    x = " ".join(str(x).split())
    if len(x) <= n:
        return x
    cut = x[:n].rsplit(" ", 1)[0]
    return (cut if len(cut) >= n * 0.6 else x[:n]).rstrip("،,؛:-–— ") + "…"

def C(st):
    c = st.setdefault("company", {})
    c.setdefault("weeks", [])
    c.setdefault("screen", {"dropped": 0, "kept": 0, "last": []})
    return c


def on_topic(q):
    return bool(ON_TOPIC.search(str(q or "")))


def _team():
    from . import team   # late import: team reads this module
    return team


def _days(a, b):
    try:
        return (dt.date.fromisoformat(str(b)[:10]) - dt.date.fromisoformat(str(a)[:10])).days
    except (ValueError, TypeError):
        return None


def _kpi(ar, v, target, unit="", up=True, basis="", n=None):
    """One measured goal. v None = not enough data yet (said as 'لسه', never guessed)."""
    ok = None if v is None else (v >= target if up else v <= target)
    return {"ar": ar, "v": v, "target": target, "unit": unit, "up": up, "ok": ok, "basis": basis, "n": n}


def _pct(a, b):
    return round(100 * a / b) if b else None


# ---------- the KPIs: every number comes from the team's own records ----------
def kpis(st, who, today):
    tm = _team()
    P = st.get("pipeline", [])
    lib = st.get("library", [])
    if who == "شادي":
        studies = [x for x in lib if x.get("from") != "شاديه"][-30:]
        topics = {x.get("topic") for x in studies}
        ideas = {e.get("source_topic") for e in st.get("experiments", []) if e.get("author") == "شادي"}
        conv = sum(1 for t in topics if t in ideas)
        on = sum(1 for x in studies if on_topic(x.get("topic")) or x.get("from") == "عربي علّمني")
        mine = [p for p in P if tm.by_shady(p) and (_days(p.get("date"), today) or 0) <= 14]
        from . import shadia
        return [_kpi("مذاكرة طلّعت فكرة اتجرّبت", _pct(conv, len(topics)) if len(topics) >= 5 else None, 50, "%",   # 2.35.0 (the owner: more ambition): was 30
                     basis=f"{conv} من آخر {len(topics)} موضوع ذاكره", n=len(topics)),
                _kpi("مذاكرته في صميم الشغل", _pct(on, len(studies)) if len(studies) >= 5 else None, 90, "%",
                     basis=f"{on} من آخر {len(studies)} موضوع ليه علاقة بأسعار وأحجام البورصة", n=len(studies)),
                # 2.70.0: it used to be "10 ideas sent": a goal that pays for the number of tries fills the queue with lucky ones
                _kpi("أفكاره اللي عدّت الحكم كله", sum(1 for p in mine if shadia.cleared(p)) if mine else None, 1, "",
                     basis=f"من {len(mine)} بعتهم في آخر أسبوعين", n=len(mine))]
    if who == "شاديه":
        waiting = [p for p in P if p.get("status") == "جديدة"]
        old = [p for p in waiting if (_days(p.get("date"), today) or 0) > 3]
        pr = tm.T(st).get("precision") or {}
        judged = pr.get("judged", 0)
        return [_kpi("أفكار مستنية فحصها أكتر من 3 أيام", len(old), 0, "", up=False,
                     basis=f"{len(waiting)} فكرة في الطابور كله"),
                _kpi("أحكامها اللي الواقع أكدها", pr.get("pct") if judged >= 5 else None, 60, "%",
                     basis=f"{pr.get('good', 0)} من {judged} فكرة عدّت كسبت في الصفقات الحقيقية على الورق", n=judged)]
    if who == "نادر":
        cleared = [p for p in P if p.get("status") in ("ثابتة", "متابعة", "مختلفين عليها")]
        looked = sum(1 for p in cleared if p.get("devil"))
        L = st.get("labs") or {}
        lv, ex = L.get("live") or {}, L.get("execution") or {}
        a = lv.get("avg") or {}
        return [_kpi("السعر الحقيقي أغلى من سعر الاختبار بكام", a.get("pct") if (lv.get("days") or 0) >= (lv.get("need") or 20) else None, 0.10, "%", up=False,
                     basis=f"{lv.get('days', 0)} جلسة من {lv.get('need', 20)} محتاجينهم للحكم", n=lv.get("days")),
                _kpi("طرق تنفيذ أثبتت توفير قبل 2024 وبعدها", sum(1 for s in ("buy", "sell") if ex.get(s)) if ex else None, 2, "",
                     basis="واحدة للشرا وواحدة للبيع"),
                _kpi("الأفكار اللي عدّت ودوّر فيها", _pct(looked, len(cleared)) if cleared else None, 100, "%",
                     basis=f"{looked} من {len(cleared)} فكرة عدّت عند شاديه", n=len(cleared))]
    if who == "رشيد":
        t = tm.T(st)
        plan = t.get("plan") or {}
        age = _days(plan.get("date"), today)
        age = None if age is None else max(0, age)
        team_from = ("نادر", "رشيد", "شاديه")
        answered = [x for x in lib if x.get("from") in team_from and (_days(x.get("date"), today) or 0) <= 14]
        waiting = [x for x in st.get("curiosity", []) if x.get("from") in team_from]
        done = len(answered)
        asked = answered + waiting
        followed = len(asked)
        weeks = C(st)["weeks"]
        g_now = (t.get("goal") or {}).get("pct")
        g_prev = weeks[-1].get("goal") if weeks else None
        F = (st.get("labs") or {}).get("faults") or {}
        return [_kpi("أنواع الأسهم اللي التوقع سبق فيها السوق", _pct(F["good"], F["of"]) if F.get("of") else None, 80, "%",
                     basis=f"{F.get('good', 0)} من {F.get('of', 0)} نوع، قبل 2024 وبعدها", n=F.get("of")),
                _kpi("خطته متجددة (من كام يوم)", age, 1, " يوم", up=False, basis=f"آخر خطة {plan.get('date') or 'لسه'}"),
                # 1.1.0: answered, not "in the queue" (a question waiting in the queue counted as done and the card read
                # 100% while none of them had an answer)
                _kpi("أسئلته لشادي اتجاوبت", _pct(done, len(asked)) if asked else None, 75, "%",   # 2.35.0: was 60
                     basis=f"{done} اتجاوبت و{followed - done} لسه في الطابور من {len(asked)}", n=len(asked)),
                _kpi("الهدف اتقدم عن الأسبوع اللي فات", None if g_prev is None or g_now is None else g_now - g_prev, 1, " نقطة",
                     basis=f"الهدف دلوقتي {g_now}%" + (f" والأسبوع اللي فات {g_prev}%" if g_prev is not None else ""))]
    if who == "سليم":
        from . import designer, salim_ideas as si
        d = designer.D(st)
        a = d.get("audit") or {}
        ch = [c for c in d.get("changes", []) if not c.get("undo_of")]
        back = sum(1 for c in ch if c.get("reverted"))
        return [_kpi("التطبيق عدّى معايير التصميم", a.get("score") if a.get("n") else None, 90, "%",
                     basis=f"{a.get('ok', 0)} من {a.get('n', 0)} معيار", n=a.get("n")),
                _kpi("تغييراته اللي اترجعت", _pct(back, len(ch)) if ch else None, 10, "%", up=False,
                     basis=f"{back} من {len(ch)} تغيير", n=len(ch)),
                _kpi("أفكاره النهارده (قبل ما يريّح)", si.today_count(d, today), si.DAILY_TARGET, "",
                     basis="أفكار بقياس من كود الصفحة أو بحث بمصادر، من غير تكرار")]
    if who == "يوسف":
        from . import inventor
        inv = inventor.state(st)
        cov = inv.get("coverage") or {}
        led = inv.get("ledger") or []
        recent = [x for x in led if (_days(x.get("date"), today) or 99) <= 14]
        alive = sum(1 for x in recent if str(x.get("fate") or "") in ("في البحث", "عايشة في البحث") or str(x.get("fate") or "").startswith("عند شاديه"))
        return [_kpi("خريطة الأفكار اتغطّت", cov.get("pct") if cov else None, 90, "%",   # 2.35.0: was 60
                     basis=f"{cov.get('tried', 0)} من {cov.get('pairs', 0)} زوج مؤشرات اتجرّب", n=cov.get("pairs")),
                _kpi("اختراعات آخر أسبوعين لسه عايشة في البحث", alive if recent else None, 3, "",   # 2.35.0: was 2
                     basis=f"من {len(recent)} اختراع", n=len(recent)),
                _kpi("اختراعات عدّت كل الفحوصات", inv.get("wins", 0) if inv.get("tried", 0) >= 50 else None, 1, "",
                     basis=f"من {inv.get('tried', 0)} اختراع من الأول (الحكم بعد 50)")]
    return []


def status_of(ks):
    have = [k for k in ks if k["ok"] is not None]
    if not have:
        return {"ar": "لسه بيبني بيانات", "tone": "neutral", "met": 0, "of": 0}
    met = sum(1 for k in have if k["ok"])
    return {"ar": "على الهدف" if met == len(have) else "محتاج يتحسن" if met < len(have) / 2 else "قريب من الهدف",
            "tone": "positive" if met == len(have) else "negative" if met < len(have) / 2 else "attention",
            "met": met, "of": len(have)}


# ---------- what they did, what comes next ----------
def did(st, who, today, k=2):
    room = [m for m in _team().T(st).get("room", []) if m.get("from") == who]
    out = [{"t": m.get("t"), "text": _clip(m.get("text"), 160)} for m in room if str(m.get("t", ""))[:10] == today][-k:]
    if who == "شادي":
        log = [x for x in (st.get("today") or {}).get("log", []) if x.get("kind") in ("study", "experiment", "tour", "promote")]
        out = (out + [{"t": x.get("t"), "text": _clip(x.get("text"), 160)} for x in log[-k:]])[-k:]
    if not out and room:
        m = room[-1]
        out = [{"t": m.get("t"), "text": _clip(m.get("text"), 160), "old": True}]
    return out


def nxt(st, who, today):
    tm = _team()
    t = tm.T(st)
    plan = t.get("plan") or {}
    mine = [x for x in st.get("tasks", []) if x.get("to") == who and x.get("status") in ("queued", "doing")]
    if mine:
        return f"مهمة منك: {_clip(mine[0].get('text'), 110)}"
    P = st.get("pipeline", [])
    if who == "شادي":
        q = next((x for x in st.get("curiosity", []) if on_topic(x.get("q")) or x.get("from") not in SCREEN_FROM), None)
        return f"هيذاكر: {_clip(q['q'], 110)}" if q else "هيكمّل منهجه"
    if who == "شاديه":
        k = (plan.get("queue") or [None])[0]
        p = next((p for p in P if p.get("key") == k), None)
        return f"هتفحص: {_clip(p['title'], 110)}" if p else "هتكمّل تطوير أفكارها بالليل"
    if who == "نادر":
        p = next((p for p in P if p.get("status") in ("ثابتة", "متابعة") and not p.get("devil")), None)
        return f"هيدوّر على ثغرة في: {_clip(p['title'], 100)}" if p else "مستني فكرة جديدة تعدّي"
    if who == "رشيد":
        w = C(st)["weeks"]
        last = w[-1]["date"] if w else None
        return f"المراجعة الأسبوعية الجاية بعد {max(0, 7 - (_days(last, today) or 0))} يوم" if last else "أول مراجعة أسبوعية الليلة دي"
    if who == "سليم":
        from . import designer
        a = designer.D(st).get("audit") or {}
        bad = next((c for c in a.get("checks", []) if not c.get("ok")), None)
        return f"هيشتغل على: {_clip(bad['ar'], 110)}" if bad else "هيكمّل يفحص كل جولة"
    if who == "يوسف":
        from . import inventor
        inv = inventor.state(st)
        cov = inv.get("coverage") or {}
        return (f"هيخترع حوالين: {inv['focus']}" if inv.get("focus") else
                f"هيكمّل الخريطة: {cov.get('pairs', 0) - cov.get('tried', 0)} زوج لسه محدش جرّبه" if cov else "أول ليلة اختراع")
    return ""


# ---------- the round ----------
def screen(st, today, now_iso, act=None):
    """Rashid takes Shady's own off-topic questions out of the queue, and says which and why."""
    q = st.get("curiosity") or []
    c = C(st)["screen"]
    drop = [x for x in q if x.get("from") in SCREEN_FROM and not on_topic(x.get("q"))][:SCREEN_PER_ROUND]
    if not drop:
        return 0
    ids = {id(x) for x in drop}
    q[:] = [x for x in q if id(x) not in ids]
    c["dropped"] += len(drop)
    c["last"] = ([{"date": today, "q": str(x.get("q"))[:140]} for x in drop] + c["last"])[:8]
    if st.get("team"):
        ex = str(drop[0].get("q"))[:80]
        _team().say(st, "رشيد", "screen", f"شلت {len(drop)} سؤال من طابور شادي، زي «{ex}»، لأنهم مش هيوصلونا لفكرة "
                    "تتجرب على أسعار وأحجام البورصة. وقته يروح على اللي يقرّبنا من الهدف.", now_iso, to="شادي")
    if act:
        act("council", f"رشيد شال {len(drop)} سؤال مالهمش علاقة بالشغل من طابور المذاكرة", 1, "desk")
    return len(drop)


def review(st, today, now_iso, act=None, force=False):
    """Once a week, on the night round: snapshot every KPI, name the member of the week, a focus line for the rest."""
    c = C(st)
    w = c["weeks"]
    if w and not force and (_days(w[-1]["date"], today) or 0) < 7:
        return None
    tm = _team()
    cards = {k: kpis(st, k, today) for k in CHARTER}
    stat = {k: status_of(v) for k, v in cards.items()}
    ranked = sorted((k for k in CHARTER if stat[k]["of"]), key=lambda k: (-stat[k]["met"] / stat[k]["of"], -stat[k]["of"]))
    star = ranked[0] if ranked and stat[ranked[0]]["met"] else None
    focus = _focus(cards)
    goal = (tm.T(st).get("goal") or {}).get("pct")
    snap = {"date": today, "goal": goal, "star": star, "focus": focus,
            "kpi": {k: [[x["ar"], x["v"], x["ok"]] for x in ks] for k, ks in cards.items()}}
    w.append(snap)
    c["weeks"] = w[-KEEP_WEEKS:]
    if st.get("team"):
        bits = [f"مراجعة الأسبوع: الهدف {goal}%."]
        bits.append(f"زميل الأسبوع {star}: حقق {stat[star]['met']} من {stat[star]['of']} من أهدافه." if star else
                    "مفيش حد حقق أهدافه الأسبوع ده لسه، والأرقام لسه بتتبني.")
        if focus:
            bits.append("الأسبوع الجاي: " + " • ".join(f"{k} يركّز على {v}" for k, v in list(focus.items())[:4]) + ".")
        tm.say(st, "رشيد", "company_review", " ".join(bits), now_iso, to=tm.TEAM)
    if act:
        act("council", "رشيد عمل المراجعة الأسبوعية للفريق بالأرقام", 3, "board")
    return snap


def _focus(cards):
    focus = {}
    for k, ks in cards.items():
        miss = next((x for x in ks if x["ok"] is False), None)
        if miss:
            focus[k] = f"{miss['ar']}: {_fmt(miss['v'], miss['unit'])} والمطلوب {'≥' if miss['up'] else '≤'} {_fmt(miss['target'], miss['unit'])}"
    return focus


def _fmt(v, unit):
    if v is None:
        return "لسه"
    return f"{v:g}{unit}" if isinstance(v, (int, float)) else f"{v}{unit}"


def round_(st, today, now_iso, act=None, night=False):
    screen(st, today, now_iso, act)
    if night:
        review(st, today, now_iso, act)


def view(st, today=None):
    """Everything the app's company section shows, computed now from the records."""
    if not today:   # the newest day the records know: a night round's plan can be dated after the last work shift
        from zoneinfo import ZoneInfo
        days = [(st.get("shift") or {}).get("date"), ((st.get("team") or {}).get("plan") or {}).get("date"),
                dt.datetime.now(ZoneInfo("Africa/Cairo")).date().isoformat()]
        today = max(d for d in days if d)
    c = C(st)
    last = c["weeks"][-1] if c["weeks"] else None
    prev = c["weeks"][-2] if len(c["weeks"]) > 1 else None
    people, cards = {}, {}
    for k, ch in CHARTER.items():
        ks = cards[k] = kpis(st, k, today)
        trend = None
        if last and prev:
            a = sum(1 for x in last["kpi"].get(k, []) if x[2])
            b = sum(1 for x in prev["kpi"].get(k, []) if x[2])
            trend = a - b
        people[k] = dict(ch, dept=next(d["ar"] for d in ORG if k in d["members"]), kpis=ks, status=status_of(ks),
                         did=did(st, k, today), next=nxt(st, k, today), star=bool(last and last.get("star") == k), trend=trend)
    if last:   # 1.1.0: the weekly snapshot keeps its star and date, but its focus lines are today's numbers (the snapshot's
        # own numbers went stale within hours: "سليم 56%" while his audit said 89%)
        last = dict(last, focus=_focus(cards), focus_at=today)
    return {"name": NAME, "owner": OWNER, "goal_ar": GOAL_AR, "org": ORG, "people": people, "today": today,
            "review": last, "weeks": len(c["weeks"]), "screen": c["screen"]}

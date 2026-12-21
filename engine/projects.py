"""Projects (0.87.0): a big question from the owner, worked by the whole team in steps. No model writes anything here
(Shady's study in step 1 is his usual web research, with sources).

The owner sends "[مشروع] <question>" from the app (the same inbox as his lessons). Rashid opens a project and runs it:

1. بحث (study): the question goes to the front of Shady's study list. The step ends when he studied it (his summary
   and sources are kept) or after STUDY_DAYS without a key. If his study produced a testable idea, it is the
   project's first hypothesis.
2. اختراع (invent, a night round on five years of prices): Youssef turns the question into at most MAX_HYP
   hypotheses: Shady's idea, and pairs of the features the question is about (a small keyword map, plus the features
   of Shady's idea), each at the bottom or top fifth of its range, alone and in each market context. Each is scored
   on the TRAINING history only and counted in the team's tests. One that clears Shadia's bar for that number of
   tests is judged on the history the search never saw (evolution.holdout_check); one that passes goes to Shadia's
   pipeline (origin "project"), and from there her strict check and Nader decide, as for every idea.
3. حكم (verdict): waits (at most VERDICT_DAYS) for Shadia's verdict on what was sent, and Nader's when it passed.
4. خلاصة (conclusion): Rashid writes what the project found from those facts only, a lesson for the team, and the
   next question it raised, which goes to Shady's study list.

A question is a topic, never an instruction. Hard limits: nothing here changes a trading rule, the account or money.
"""
import datetime as dt
import itertools
import re

from . import evolution
from . import shady_mind as sm

TAG, OWNER = "مشروع", "رشيد"
STAGES = ("بحث", "اختراع", "حكم", "خلاصة")
STUDY_DAYS, VERDICT_DAYS = 2, 7
MAX_ACTIVE, MAX_HYP, KEEP = 3, 6, 20
CTX = ("mkt_breadth", "mkt_ret5", "rel5", "rank_ret20")
KEYWORDS = [
    (r"سوق|market|ماركت|المؤشر|اتساع|breadth", ("mkt_breadth", "mkt_ret5")),
    (r"أقوى|اقوى|أضعف|اضعف|ترتيب|زخم|momentum|قيادة|بيقود|rank", ("rank_ret20", "rel5", "ret20")),
    (r"سيولة|حجم|فوليوم|volume|تداول", ("rank_vol", "vol_ratio")),
    (r"تذبذب|تقلب|volatil|هدوء|هادي", ("vol20", "range_pct")),
    (r"شمع|candle|فتيل|ذيل|جسم", ("body_pct", "lower_wick", "upper_wick", "close_pos")),
    (r"rsi|تشبع|ار اس اي", ("rsi",)),
    (r"متوسط|ma50|ma200|moving", ("dist_ma50", "dist_ma200")),
    (r"قمة|أعلى سعر|اعلى سعر|high|قاع", ("dist_high",)),
    (r"فجوة|gap|جاب", ("gap_pct",)),
    (r"ورا بعض|متتالي|سلسلة|streak|كام يوم", ("streak", "ret5")),
    (r"هبوط|نزول|نزل|انهيار|drop|crash|ارتداد|bounce", ("ret5", "ret20", "streak")),
    (r"صعود|طلوع|اختراق|breakout", ("ret5", "dist_high", "streak")),
]


def _pl(n, one, few):
    """Arabic counting: 3 to 10 take the plural, 1 and 11+ the singular."""
    return few if 2 < n <= 10 else one


def P(st):
    pr = st.setdefault("projects", {})
    pr.setdefault("n", 0)
    pr.setdefault("list", [])
    return pr


def _days(a, b):
    try:
        return (dt.date.fromisoformat(b) - dt.date.fromisoformat(a)).days
    except (ValueError, TypeError):
        return 0


def feats_for(text):
    out = []
    for rx, fs in KEYWORDS:
        if re.search(rx, str(text or ""), re.I):
            out += [f for f in fs if f in sm.FEATURES and f not in out]
    return out


def _step(p, stage, text, today):
    p["stage"] = stage
    p["steps"] = (p.get("steps", []) + [{"stage": stage, "date": today, "text": str(text)[:300]}])[-12:]


def open_(st, question, today, now_iso, act=None, why=None, seed=None):
    """Rashid opens a project: the plan, and the question at the front of Shady's study list. why is set when he opens
    it himself (1.1.3), seed when it starts from an idea the team already has (its conditions become Youssef's first
    hypothesis, and its features the project's)."""
    from . import team
    pr = P(st)
    q = str(question or "").strip()[:300]
    if not q:
        return None
    pr["n"] += 1
    feats = feats_for(q)
    if seed:
        feats = list(dict.fromkeys([w["f"] for w in seed["when"] if w["f"] in sm.FEATURES] + feats))
    p = {"id": f"p{pr['n']}", "q": q, "opened": today, "feats": feats, "hyps": [], "sent": [], "stage": STAGES[0], "steps": []}
    if seed:
        p["seed"] = {"when": [dict(w) for w in seed["when"]], "horizon": seed.get("horizon", 5), "title": seed.get("title")}
    if why:
        p["by"], p["why"] = OWNER, str(why)[:200]
    plan = ("هقسمه 4 خطوات: شادي يذاكره من مصادر، يوسف يحوّله فرضيات، شاديه ونادر يحكموا على تاريخ ما اتشافش، وأنا أكتب الخلاصة."
            + (f" المؤشرات اللي السؤال بيتكلم عنها: {'، '.join(sm.FEATURES[f] for f in feats[:4])}." if feats else ""))
    _step(p, STAGES[0], plan, today)
    cur = st.setdefault("curiosity", [])
    if q not in {x.get("q") for x in cur}:
        at = 1 + max((i for i, x in enumerate(cur) if x.get("from") == sm.TASK_FROM), default=-1)
        if why:   # his own: after the owner's lessons and his questions, not ahead of them
            cur.append({"q": q, "why": f"مشروع {p['id']} فتحه رشيد", "from": OWNER, "project": p["id"]})
        else:
            cur.insert(at, {"q": q, "why": f"مشروع {p['id']} من صاحب البرنامج", "from": sm.TASK_FROM, "project": p["id"]})
    pr["list"] = (pr["list"] + [p])[-KEEP:]
    team.say(st, OWNER, "project", f"فتحت مشروع {p['id']}: «{q[:120]}». " + (f"ليه: {why}. " if why else "") + plan,
             now_iso, to=team.TEAM)
    if act:
        act("project", (f"رشيد: فتح مشروع من نفسه: {q[:70]}" if why else f"رشيد: فتح مشروع جديد منك: {q[:70]}"), 4, "board")
    return p


def _study(st, p, today, now_iso):
    from . import team
    lib = next((x for x in reversed(st.get("library", [])) if x.get("topic") == p["q"]), None)
    if lib is None and _days(p["opened"], today) < STUDY_DAYS:
        return False
    if lib:
        p["study"] = {"summary": str(lib.get("summary") or "")[:500], "sources": len(lib.get("sources") or []), "date": lib.get("date")}
        exp = next((e for e in reversed(st.get("experiments", [])) if e.get("source_topic") == p["q"] and e.get("when")), None)
        if exp and not p.get("seed"):
            p["seed"] = {"when": exp["when"], "horizon": exp.get("horizon", 5), "title": exp.get("title")}
            p["feats"] = list(dict.fromkeys([w["f"] for w in exp["when"] if w["f"] in sm.FEATURES] + p["feats"]))
        txt = f"شادي ذاكره من {p['study']['sources']} مصدر" + (f" وطلع منه فكرة: {str(exp.get('title'))[:80]}" if exp and p["seed"].get("title") == exp.get("title")
                                                              else "، والمشروع شغال على الفكرة اللي بدأ منها" if p.get("seed") else "، من غير فكرة تتختبر مباشرة")
    else:
        txt = "شادي ماقدرش يذاكره (مفتاح Gemini مش متاح)، فيوسف هيشتغل من كلام السؤال نفسه"
    _step(p, STAGES[1], txt, today)
    team.say(st, "شادي", "project", f"مشروع {p['id']}: {txt}.", now_iso, to=team.TEAM)
    return True


def hypotheses(p, pool):
    """At most MAX_HYP: Shady's idea, then pairs of the project's features at the edges, alone and in context."""
    out = []
    if p.get("seed") and all(w["f"] in pool.q for w in p["seed"]["when"]):
        out.append({"when": [dict(w) for w in p["seed"]["when"]], "horizon": p["seed"]["horizon"], "why": "فكرة شادي من المذاكرة"})
    fs = [f for f in p.get("feats", []) if f in pool.q] or [f for f in ("ret5", "rel5", "rank_ret20") if f in pool.q]
    pairs = list(itertools.combinations(fs[:4], 2)) or ([(fs[0], None)] if fs else [])
    for a, b in pairs:
        for sa in (0, 1):
            w = [{"f": a, "op": "<" if sa == 0 else ">", "v": pool.at(a, 0.2 if sa == 0 else 0.8)}]
            if b:
                w.append({"f": b, "op": "<" if sa == 0 else ">", "v": pool.at(b, 0.2 if sa == 0 else 0.8)})
            out.append({"when": w, "horizon": 5, "why": "من كلام السؤال"})
    for h in list(out):
        have = {w["f"] for w in h["when"]}
        for f in CTX:
            if f in pool.q and f not in have and len(h["when"]) < evolution.MAX_COND:
                out.append({"when": h["when"] + [{"f": f, "op": ">", "v": pool.at(f, 0.6)}], "horizon": h["horizon"],
                            "why": f"نفس الفكرة لما {sm.FEATURES[f]} فوق المتوسط"})
                break
    seen, uniq = set(), []
    for h in out:
        s = evolution.sig(h, pool)
        if s not in seen:
            seen.add(s)
            uniq.append(dict(h, sig=s))
    return uniq[:MAX_HYP]


def _invent(st, p, dfs, today, now_iso):
    from . import shadia, team
    evo = st.setdefault("evo", evolution.new_state())
    pool = evolution.pool_for(dfs or {}, evo)
    if pool is None:
        return False
    hyps = [evolution._evaluate(h, pool) for h in hypotheses(p, pool)]
    evo["tests"] = int(evo.get("tests", 0)) + len(hyps)
    bar = shadia.t_required(int(evo["tests"]) + int((st.get("shadia") or {}).get("tests_total", 0)))
    sent = []
    for h in sorted(hyps, key=lambda g: -g["t"]):
        h["title"] = f"{sm.describe_idea(h)} ويمسك {h['horizon']} يوم"
        if h["t"] < bar or h["n"] < shadia.MIN_N or h["diff"] <= 0 or len(sent) >= 2:
            h["verdict"] = f"t={h['t']:.1f} على التدريب، أقل من العتبة {bar:.1f}" if h["t"] < bar else "ماتبعتتش"
            continue
        ho = evolution.holdout_check(h, dfs, evo)
        h["holdout"] = ho["ar"][:220]
        if not ho["ok"]:
            h["verdict"] = "عدّت التدريب ووقعت على التاريخ اللي ما اتشافش"
            continue
        rec = {"title": h["title"], "when": h["when"], "horizon": h["horizon"], "n": h["n"], "t": h["t"], "diff_pct": h["diff"]}
        q = shadia.enqueue(st, rec, today, by="يوسف (مشروع)", extra={"origin": "project", "project": p["id"], "sig": h["sig"]})
        if q:
            sent.append(q["key"])
            h["verdict"] = "عدّت التدريب والتاريخ اللي ما اتشافش، ورايحة لشاديه"
        else:
            h["verdict"] = "موجودة عند شاديه أصلًا"
    p["hyps"] = [{k: h.get(k) for k in ("title", "why", "n", "t", "diff", "verdict", "holdout")} for h in hyps]
    p["sent"] = sent
    p["bar"] = round(bar, 2)
    txt = (f"يوسف عمل {len(hyps)} {_pl(len(hyps), 'فرضية', 'فرضيات')} وجرّبهم على التدريب (العتبة t≥{bar:.1f} لأن الفريق جرّب كتير). " +
           (f"{len(sent)} عدّوا التاريخ اللي ما اتشافش وراحوا لشاديه" if sent else "مفيش واحدة عدّت كل الشروط"))
    _step(p, STAGES[2] if sent else STAGES[3], txt, today)
    team.say(st, "يوسف", "project", f"مشروع {p['id']}: {txt}.", now_iso, to=team.TEAM)
    return True


def _verdict(st, p, today):
    from . import shadia
    items = [x for x in st.get("pipeline", []) if x.get("project") == p["id"]]
    pending = [x for x in items if x.get("status") == "جديدة" or (shadia.cleared(x) and not x.get("devil"))]
    if pending and _days(p["steps"][-1]["date"], today) < VERDICT_DAYS:
        return False
    p["verdicts"] = [{"title": x["title"][:120], "status": x.get("status"),
                      "devil": None if not x.get("devil") else bool(x["devil"].get("ok"))} for x in items]
    good = [x for x in items if x.get("status") in ("ثابتة", "متابعة") and (x.get("devil") or {}).get("ok") is not False]
    _step(p, STAGES[3], f"شاديه حكمت على {len(items)}، وعدّى منهم {len(good)}" + (" ونادر ملقاش فيهم ثغرة" if good else ""), today)
    return True


def _conclude(st, p, today, now_iso):
    from . import team
    v = p.get("verdicts") or []
    good = [x for x in v if x["status"] in ("ثابتة", "متابعة") and x["devil"] is not False]
    best = max(p.get("hyps") or [{}], key=lambda h: h.get("t") or 0)
    if good:
        concl = f"لقينا حاجة: «{good[0]['title'][:100]}» عدّت التدريب والتاريخ اللي ما اتشافش وفحص شاديه. هتتابع على الورق قبل أي قرار."
        nxt = f"هل «{good[0]['title'][:80]}» شغالة في كل حالات السوق ولا في حالة معينة بس؟"
    elif best.get("t") is not None:
        concl = (f"السؤال اتجاوب بـ لأ لحد دلوقتي: أحسن فرضية t={best['t']:.1f} على التدريب"
                 + (f" والعتبة {p.get('bar')}" if p.get("bar") else "") + ". ده مش فشل، ده دليل إن الفكرة دي مش بتكسب لوحدها في البورصة المصرية.")
        nxt = f"إيه اللي ناقص عشان «{p['q'][:80]}» تشتغل: توقيت دخول مختلف ولا مدة إمساك أطول؟"
    else:
        concl = "مقدرناش نحكم: التاريخ مش كفاية للفرضيات دي."
        nxt = None
    p.update(conclusion=concl, next_q=nxt, closed=today)
    _step(p, "اتقفل", concl, today)
    team.lesson(st, OWNER, f"مشروع {p['id']} ({p['q'][:60]}): {concl[:160]}", today, "project")
    team.say(st, OWNER, "project", f"خلاصة مشروع {p['id']}: {concl}" + (f" السؤال الجاي: {nxt}" if nxt else ""), now_iso, to=team.TEAM)
    if nxt:
        cur = st.setdefault("curiosity", [])
        if nxt not in {x.get("q") for x in cur}:
            cur.append({"q": nxt, "why": f"رشيد: طلع من مشروع {p['id']}", "from": OWNER})


SELF_EVERY_DAYS = 1   # 1.1.3: Rashid opens a project himself at most once a day
SELF_RUNNING = 2      # 2.34.1 (the owner: more ambition, no limits): he may run two of his own at once (was one)


def _asked(st, q):
    return q in {p.get("q") for p in P(st)["list"]}


def self_question(st, dfs=None):
    """What the team itself most needs answered, from facts it already has, most useful first:
    1. a documented effect the lab found in our market (Shady's anomaly ledger), not yet a project;
    2. a followed idea with an open hole from Nader: is there a version of it that closes the hole?
    3. the question the last closed project left.
    Returns (question, why, seed) or None. Nothing here is the owner's: it is labelled as Rashid's own."""
    from . import council
    cat = None
    for key, v in sorted((st.get("anomalies") or {}).items(), key=lambda kv: -(kv[1].get("t") or 0)):
        if str(v.get("verdict", "")).startswith("موجودة في بورصتنا") and not v.get("when") and dfs:
            if cat is None:   # tested before 1.1.3 kept only the rule's text: rebuild its conditions the same way
                from . import anomalies
                cat = {i["anomaly"]: i for i in anomalies.ideas(dfs, side=None)}
            if key in cat:
                v["when"] = cat[key]["when"]
        if str(v.get("verdict", "")).startswith("موجودة في بورصتنا") and v.get("when"):
            q = f"الظاهرة «{v['title'][:90]}» طلعت موجودة في بورصتنا: في أنهي أسهم وأنهي حالة سوق بتشتغل أحسن؟"
            if not _asked(st, q):
                return q, f"معمل شادي لقاها بفرق {v.get('diff_pct')}% (t={v.get('t')}) على {v.get('n')} حالة", \
                    {"when": v["when"], "horizon": v.get("horizon", 5), "title": v["title"]}
    for p in st.get("pipeline", []):
        if p.get("status") == "متابعة" and council.blocks_proposal(p) and p.get("when"):
            hole = next((c for c in (p.get("devil") or {}).get("checks", []) if c.get("ok") is False), None)
            q = f"فكرة «{str(p['title'])[:80]}» بتتتابع وفيها ثغرة لنادر: هل فيه نسخة منها بشرط حالة سوق تقفل الثغرة؟"
            if hole and not _asked(st, q):
                return q, f"ثغرة نادر فيها: {hole['ar'][:110]}", {"when": p["when"], "horizon": p.get("horizon", 5), "title": p["title"]}
    last = next((p for p in reversed(P(st)["list"]) if p.get("stage") == "اتقفل" and p.get("next_q")), None)
    if last and not _asked(st, last["next_q"]):
        return last["next_q"], f"السؤال اللي طلع من مشروع {last['id']}", None
    return None


def self_open(st, today, now_iso, act=None, dfs=None):
    """Rashid opens one himself when fewer than SELF_RUNNING projects are running and the owner has none waiting."""
    pr = P(st)
    if sum(1 for p in pr["list"] if p.get("stage") != "اتقفل") >= SELF_RUNNING:
        return None
    if any(x.get("to") == TAG and x.get("status") == "queued" for x in st.get("tasks", [])):
        return None
    if pr.get("self_last") and _days(pr["self_last"], today) < SELF_EVERY_DAYS:
        return None
    got = self_question(st, dfs)
    if not got:
        return None
    q, why, seed = got
    pr["self_last"] = today
    pr["self_n"] = int(pr.get("self_n", 0)) + 1
    return open_(st, q, today, now_iso, act, why=why, seed=seed)


def do_tasks(st, today, now_iso, act=None):
    """Open a project for each "[مشروع] ..." the owner sent (at most MAX_ACTIVE running at once)."""
    from . import council
    n = 0
    for t in [x for x in st.get("tasks", []) if x.get("to") == TAG and x.get("status") == "queued"]:
        if sum(1 for p in P(st)["list"] if p.get("stage") != "اتقفل") >= MAX_ACTIVE:
            sm.task_set(st, t["text"], "queued", today, note="فيه 3 مشاريع شغالة، هيبدأ لما واحد يخلص")
            break
        _w, _r, text = council.parse_task(t["text"])
        p = open_(st, text, today, now_iso, act)
        sm.task_set(st, t["text"], "done", today, result=(f"رشيد فتح مشروع {p['id']}، والخطوات بتبان في لوحة الفريق" if p else "السؤال فاضي"))
        n += 1
    return n


def round_(st, dfs, today, now_iso, act=None, night=False):
    """One step for each running project that can move. Study and conclusions any round; inventing needs the night's
    five years of prices."""
    do_tasks(st, today, now_iso, act)
    self_open(st, today, now_iso, act, dfs)
    moved = 0
    for p in P(st)["list"]:
        st_ = p.get("stage")
        if st_ == "بحث":
            ok = _study(st, p, today, now_iso)
        elif st_ == "اختراع" and night:
            ok = _invent(st, p, dfs, today, now_iso)
        elif st_ == "حكم":
            ok = _verdict(st, p, today)
        elif st_ == "خلاصة":
            _conclude(st, p, today, now_iso)
            ok = True
        else:
            ok = False
        if ok:
            moved += 1
            if act:
                act("project", f"رشيد: مشروع {p['id']} اتحرك: {p['steps'][-1]['text'][:80]}", 3, "board")
    return moved

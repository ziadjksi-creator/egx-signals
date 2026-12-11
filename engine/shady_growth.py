"""Shady's growth: how his mind changes from what actually happened to him.

Everything here is computed from his own records (what he studied, which ideas came out of it, which of those
ideas Shadia's strict check kept). No language model, no randomness that is not seeded by the date. It cannot
touch the trading rules; it only changes WHAT HE STUDIES NEXT and writes down what he noticed about himself.

* Interests that learn: every topic belongs to a tag (candles, risk, research...). A tag whose studies produced
  ideas that survived the strict check gets more of his attention; one that produced only dead ideas gets less.
  A novelty bonus and a seeded exploration slot keep him from locking into one corner.
* Memory that fades: what he studied is re-read on a schedule (3, 7, 21, 60 days). A topic comes back as a
  review, and the new reading replaces the old summary (the old one is kept in its history).
* Mood from facts: curious / confident / discouraged, from the last ideas' outcomes and how his searches went.
  A discouraged Shady explores more; a confident one digs deeper into what works.
* A daily reflection: one honest diary line about what he is good at and what he does not know yet.
"""
import datetime as dt
import hashlib

REVIEW_DAYS = [3, 7, 21, 60]
GOOD = ("ثابتة", "متابعة")
BAD = ("مش ثابتة", "سقطت")
OWNER = "عربي علّمني"
KEEP_DIARY = 40


def tag_of(item):
    """The kind of thing a topic is: its curriculum tag, else where the question came from."""
    if (item.get("from") or "") in ("منهج البداية", "منهج متقدم"):
        return str(item.get("why") or "منهج")
    return str(item.get("from") or "فضوله")


def new_state():
    return {"tags": {}, "mood": "فضولي", "diary": [], "reviews_done": 0, "last_reflect": None}


def _g(st):
    g = st.setdefault("growth", new_state())
    for k, v in new_state().items():
        g.setdefault(k, v)
    return g


def settle(st):
    """Recompute, from his records, how each tag has done. Idempotent: it counts from scratch every time."""
    g = _g(st)
    by_topic = {x["topic"]: x for x in st.get("library", [])}
    status = {p.get("title"): p.get("status") for p in st.get("pipeline", [])}
    tags = {}
    for x in st.get("library", []):
        t = x.get("tag") or tag_of(x)
        tags.setdefault(t, {"n": 0, "ideas": 0, "kept": 0, "dead": 0})["n"] += 1
    for e in st.get("experiments", []):
        src = by_topic.get(e.get("source_topic"))
        if not src:
            continue
        t = src.get("tag") or tag_of(src)
        c = tags.setdefault(t, {"n": 0, "ideas": 0, "kept": 0, "dead": 0})
        c["ideas"] += 1
        s = status.get(e.get("title"))
        c["kept"] += s in GOOD
        c["dead"] += s in BAD
    g["tags"] = tags
    from . import shady_mind   # late import: shady_mind imports this module
    for x in st.get("library", []):   # older entries get a review date counted from the day he studied them
        if not x.get("rev") and x.get("date") and not shady_mind.wants_tour(x["topic"]):
            schedule(x, x["date"])
    return tags


def score(c):
    """Share of this tag's judged ideas that held up, smoothed so one lucky idea is not a talent."""
    return (c.get("kept", 0) + 1) / (c.get("kept", 0) + c.get("dead", 0) + 3)


def mood(st):
    """(name, why) from facts: the last judged ideas and how searches went."""
    g = _g(st)
    judged = [p.get("status") for p in st.get("pipeline", []) if p.get("status") in GOOD + BAD][-6:]
    fails = sum(1 for x in (st.get("today") or {}).get("log", []) if x.get("kind") in ("search_fail", "idle"))
    if len(judged) >= 3 and sum(s in BAD for s in judged) / len(judged) >= 0.8:
        m = ("محبط", f"{sum(s in BAD for s in judged)} من آخر {len(judged)} أفكار وقعت في الفحص، فهيجرّب مجالات جديدة")
    elif len(judged) >= 3 and sum(s in GOOD for s in judged) / len(judged) >= 0.34:
        m = ("واثق", f"{sum(s in GOOD for s in judged)} من آخر {len(judged)} أفكار ثبتت، فهيعمّق في اللي نجح")
    elif fails >= 3:
        m = ("مرهق", "البحث وقف كذا مرة النهارده، فهيكمّل على اللي عنده")
    else:
        m = ("فضولي", "لسه بيستكشف ومفيش حكم كفاية يوجّهه")
    g["mood"] = m[0]
    g["mood_why"] = m[1]
    return m


def _seed(today, salt):
    return int(hashlib.sha256(f"{today}|{salt}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def due_reviews(st, today, limit=1):
    """Library entries whose next review date has come. Studied topics are never reviewed the same day."""
    out = []
    for x in st.get("library", []):
        r = x.get("rev") or {}
        nxt = r.get("next")
        if nxt and nxt <= today and x.get("date") != today:
            out.append(x)
    out.sort(key=lambda x: (x.get("rev") or {}).get("next", ""))
    return out[:limit]


def schedule(entry, today, n=0):
    days = REVIEW_DAYS[min(n, len(REVIEW_DAYS) - 1)]
    entry["rev"] = {"n": n, "next": (dt.date.fromisoformat(today) + dt.timedelta(days=days)).isoformat()}


def pick(st, q, done_q, k, today, salt=0):
    """Choose this round's topics: the owner's requests, then a due review, then the ones his experience favours."""
    g = _g(st)
    settle(st)
    name, _ = mood(st)
    todo = [x for x in q if x["q"] not in done_q]
    out = [x for x in todo if x.get("from") == OWNER][:k]
    if len(out) < k:
        for r in due_reviews(st, today, 1):
            out.append({"q": "راجع من جديد: " + r["topic"], "why": "مراجعة", "from": "مراجعة", "review_of": r["topic"]})
            break
    rest = [x for x in todo if x not in out]
    if len(out) < k and rest:
        def val(x):
            c = g["tags"].get(tag_of(x), {})
            novelty = 1 / (1 + c.get("n", 0))
            return 0.65 * score(c) + 0.35 * novelty
        eps = {"محبط": 0.6, "فضولي": 0.35, "مرهق": 0.2, "واثق": 0.15}.get(name, 0.3)
        ranked = sorted(rest, key=lambda x: -val(x))   # stable: the queue order breaks ties
        if _seed(today, salt) < eps and len(ranked) > 1:   # an exploration slot: someone from the unfavoured half
            tail = ranked[len(ranked) // 2:]
            out.append(tail[int(_seed(today, f"{salt}x") * len(tail)) % len(tail)])
        for x in ranked:
            if len(out) >= k:
                break
            if x not in out:
                out.append(x)
    return out[:k]


def merge_review(st, item, entry, today):
    """A review replaces the old reading of the same topic and keeps the old summary in its history."""
    old = next((x for x in st.get("library", []) if x["topic"] == item.get("review_of")), None)
    if not old:
        return False
    n = (old.get("rev") or {}).get("n", 0) + 1
    hist = (old.get("history") or []) + [{"date": old.get("date"), "summary": old.get("summary")}]
    old.update(summary=entry["summary"], points=entry["points"], sources=entry["sources"] or old.get("sources"),
               model=entry.get("model"), checked=entry.get("checked"), date=today, history=hist[-3:])
    schedule(old, today, n)
    _g(st)["reviews_done"] += 1
    return True


def evo_hint(st):
    """What Shadia's survivors had in common, as a nudge for his next idea (facts from her hall, not advice)."""
    hall = ((st.get("evo") or {}).get("hall") or [])[-2:]
    return ("أفكار شاديه اللي ثبتت اتبنت على: " + " و".join(h["title"][:60] for h in hall)) if hall else ""


def reflect(st, today, act=None):
    """One diary line a day, written from his numbers."""
    g = _g(st)
    if g.get("last_reflect") == today:
        return None
    tags = settle(st)
    name, why = mood(st)
    judged = {t: c for t, c in tags.items() if c["kept"] + c["dead"] >= 2}
    bits = [f"النهارده حاسس إني {name}: {why}."]
    if judged:
        best = max(judged, key=lambda t: score(judged[t]))
        worst = min(judged, key=lambda t: score(judged[t]))
        bits.append(f"أحسن حاجة طلعت منها أفكار ثابتة: {best}.")
        if worst != best:
            bits.append(f"وأضعف حاجة: {worst}.")
    else:
        bits.append("لسه ما فيش أفكار كفاية اتحكم عليها عشان أعرف أنا قوي في إيه.")
    unknown = [t for t, c in tags.items() if c["n"] <= 1]
    if unknown:
        bits.append(f"مجالات لسه ما دخلتهاش كفاية: {'، '.join(unknown[:3])}.")
    if g["reviews_done"]:
        bits.append(f"راجعت {g['reviews_done']} موضوع كنت ذاكرته عشان ما أنساهوش.")
    line = " ".join(bits)
    g["diary"] = (g["diary"] + [{"date": today, "text": line, "mood": name}])[-KEEP_DIARY:]
    g["last_reflect"] = today
    if act:
        act("reflect", "كتب في يومياته: " + line[:110], 5, "desk")
    return line


def summary(st, today=None):
    g = _g(st)
    tags = g.get("tags") or {}
    rows = sorted(({"tag": t, "n": c["n"], "ideas": c["ideas"], "kept": c["kept"], "dead": c["dead"], "score": round(100 * score(c))}
                   for t, c in tags.items()), key=lambda r: -r["n"])[:6]
    lib = st.get("library", [])
    due = sum(1 for x in lib if (x.get("rev") or {}).get("next", "9999") <= (today or dt.date.today().isoformat()))
    return {"mood": g.get("mood"), "why": g.get("mood_why"), "tags": rows, "reviews_done": g.get("reviews_done", 0),
            "due": due, "remembered": sum(1 for x in lib if x.get("rev")), "diary": g.get("diary", [])[-3:]}

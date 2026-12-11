"""Shady's growth: interests that learn from outcomes, reviews on a schedule, mood and diary from facts."""
from engine import shady_growth as g


def _st():
    lib = [{"topic": f"t{i}", "from": "منهج متقدم", "why": "شموع", "date": "2026-01-01", "summary": "s"} for i in range(3)]
    lib += [{"topic": "r1", "from": "منهج متقدم", "why": "أبحاث", "date": "2026-01-01", "summary": "s"}]
    ex = [{"title": f"i{i}", "source_topic": "t0"} for i in range(3)] + [{"title": "j0", "source_topic": "r1"}]
    pipe = [{"title": "i0", "status": "ثابتة"}, {"title": "i1", "status": "مش ثابتة"}, {"title": "i2", "status": "ثابتة"},
            {"title": "j0", "status": "مش ثابتة"}]
    return {"library": lib, "experiments": ex, "pipeline": pipe, "curiosity": []}


def test_tags_learn_from_outcomes_and_are_idempotent():
    st = _st()
    a = g.settle(st)
    b = g.settle(st)
    assert a == b
    assert a["شموع"]["kept"] == 2 and a["شموع"]["dead"] == 1 and a["أبحاث"]["dead"] == 1
    assert g.score(a["شموع"]) > g.score(a["أبحاث"])


def test_pick_prefers_the_tag_that_worked_and_owner_first():
    st = _st()
    q = [{"q": "ب", "why": "أبحاث", "from": "منهج متقدم"}, {"q": "ش", "why": "شموع", "from": "منهج متقدم"},
         {"q": "طلبك", "why": "x", "from": g.OWNER}]
    out = g.pick(st, q, set(), 2, "2026-06-01")
    assert out[0]["q"] == "طلبك"
    # the exploration slot may swap in the other one, but never drops the owner's request
    assert len(out) == 2
    st2 = _st()
    st2["library"] = [dict(x, date="2027-01-01") for x in st2["library"]]   # nothing is due for review
    q2 = [{"q": "ب", "why": "أبحاث", "from": "منهج متقدم"}, {"q": "ش", "why": "شموع", "from": "منهج متقدم"}]
    firsts = {g.pick(st2, q2, set(), 1, f"2026-06-{d:02d}")[0]["q"] for d in range(1, 29)}
    assert "ش" in firsts
    assert sum(g.pick(st2, q2, set(), 1, f"2026-06-{d:02d}")[0]["q"] == "ش" for d in range(1, 29)) > 14


def test_reviews_come_back_on_schedule_and_replace_the_old_reading():
    st = _st()
    g.settle(st)
    assert g.due_reviews(st, "2026-01-02") == []          # not yet
    due = g.due_reviews(st, "2026-01-05", limit=5)
    assert {x["topic"] for x in due} == {"t0", "t1", "t2", "r1"}
    item = g.pick(st, [], set(), 1, "2026-01-05")[0]
    assert item["from"] == "مراجعة" and item["q"].startswith("راجع")
    ok = g.merge_review(st, item, {"summary": "new", "points": ["p"], "sources": [], "model": "m", "checked": None}, "2026-01-05")
    assert ok
    x = next(y for y in st["library"] if y["topic"] == item["review_of"])
    assert x["summary"] == "new" and x["history"][0]["summary"] == "s"
    assert x["rev"]["n"] == 1 and x["rev"]["next"] == "2026-01-12"   # the gap grows
    assert st["growth"]["reviews_done"] == 1
    assert g.merge_review(st, {"review_of": "nope"}, {}, "2026-01-05") is False


def test_tour_topics_are_not_reviewed():
    st = {"library": [{"topic": "ذاكر كل الأسهم النهارده", "date": "2026-01-01", "from": "x"}]}
    g.settle(st)
    assert g.due_reviews(st, "2026-03-01") == [] or "rev" not in st["library"][0]


def test_mood_follows_the_facts():
    st = {"pipeline": [{"status": "مش ثابتة"}] * 4}
    assert g.mood(st)[0] == "محبط"
    st = {"pipeline": [{"status": "ثابتة"}, {"status": "مش ثابتة"}, {"status": "متابعة"}]}
    assert g.mood(st)[0] == "واثق"
    assert g.mood({})[0] == "فضولي"
    st = {"today": {"log": [{"kind": "search_fail"}] * 3}}
    assert g.mood(st)[0] == "مرهق"


def test_reflection_once_a_day_and_honest_without_data():
    st = {}
    said = []
    line = g.reflect(st, "2026-02-01", lambda *a: said.append(a))
    assert "لسه ما فيش" in line and said
    assert g.reflect(st, "2026-02-01") is None             # once a day
    st2 = _st()
    line2 = g.reflect(st2, "2026-02-02")
    assert "شموع" in line2 and len(st2["growth"]["diary"]) == 1
    s = g.summary(st2, "2026-02-02")
    assert s["tags"][0]["tag"] and s["diary"][0]["mood"]


def test_hint_comes_from_her_survivors_only():
    assert g.evo_hint({}) == ""
    assert "ret5" in g.evo_hint({"evo": {"hall": [{"title": "ret5<-5 و vol_ratio>2"}]}})


def test_study_tags_schedules_and_runs_a_review_end_to_end(monkeypatch):
    from engine import shady_mind as sm
    from engine import news
    calls = []

    def fake_research(key, q, lesson=None):
        calls.append((q, lesson))
        return '{"summary": "ملخص جديد", "points": ["نقطة"], "questions": [], "idea": null}', [{"title": "t", "uri": "u"}], "m"

    monkeypatch.setattr(sm, "research", fake_research)
    monkeypatch.setattr(news, "second", lambda *a, **k: ('{"ok": true}', "gemini-x"))
    monkeypatch.setattr(sm, "inbox", lambda *a, **k: [])
    st = {"curiosity": [{"q": "موضوع أول", "why": "شموع", "from": "منهج متقدم"}], "evo": {"hall": [{"title": "فكرة ثابتة"}]}}
    log = []
    sm.study(st, "k", None, lambda *a: log.append(a), "2026-03-01", max_topics=1)
    e = st["library"][0]
    assert e["tag"] == "شموع" and e["rev"]["next"] == "2026-03-04"
    assert "فكرة ثابتة" in calls[0][1]                       # her survivors reach his next study as a nudge
    # three days later the topic comes back as a review and replaces the old reading
    sm.study(st, "k", None, lambda *a: log.append(a), "2026-03-04", max_topics=1)
    assert len(st["library"]) == 1 and st["library"][0]["rev"]["n"] == 1 and st["growth"]["reviews_done"] == 1
    assert calls[1][0].startswith("راجع من جديد")

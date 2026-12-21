"""1.1.3: what the team still lacked.

* Rashid opens a project himself when none is running (projects were only ever opened by the owner, so there were 0).
* Rashid's plan counts the same conditions held 5 or 10 days as one bet.
* A study with no idea still tests the condition it was about.
* Shadia's count of tests never drops when the experiments list is trimmed.
"""
from engine import context, council, projects, shadia, shady_mind as sm
from tests.test_council import _two_month_market

TODAY, NOW = "2026-12-12", "2026-12-12T09:00:00+00:00"
FOUND = {"date": TODAY, "title": "قريب من أعلى سعر في سنة (George & Hwang 2004)", "verdict": "موجودة في بورصتنا", "t": 4.7,
         "diff_pct": 1.8, "n": 6958, "horizon": 10, "when": [{"f": "dist_high", "op": ">", "v": -0.56}]}


def _st(**kw):
    st = {"team": {}, "curiosity": [], "pipeline": [], "anomalies": {"high_52w": dict(FOUND)}, "tasks": []}
    st.update(kw)
    return st


def test_rashid_opens_a_project_from_an_effect_the_lab_found():
    st = _st()
    p = projects.self_open(st, TODAY, NOW)
    assert p and p["by"] == "رشيد" and p["seed"]["when"] == FOUND["when"] and "dist_high" in p["feats"]
    assert "George" in p["q"] and "6958" in p["why"]
    assert any(x.get("project") == p["id"] and x["from"] == "رشيد" for x in st["curiosity"])   # behind the owner's lessons
    assert projects.self_open(st, TODAY, NOW) is None          # once a day (2.34.1: up to two of his own may run)
    p["stage"] = "اتقفل"
    assert projects.self_open(st, "2026-12-13", NOW) is None   # at most every two days
    assert projects.self_open(st, "2026-12-14", NOW) is None   # and never the same question twice
    assert projects.P(st)["self_n"] == 1


def test_the_owner_comes_first():
    st = _st(tasks=[{"to": "مشروع", "status": "queued", "text": "[مشروع] سؤالي"}])
    assert projects.self_open(st, TODAY, NOW) is None


def test_a_followed_idea_with_a_hole_is_the_next_project():
    hole = {"ok": False, "checks": [{"key": "regime", "ok": False, "ar": "بتكسب في السوق الضعيف بس"}]}
    idea = {"key": "rsi<24|5", "title": "RSI واطي", "status": "متابعة", "when": [{"f": "rsi", "op": "<", "v": 24}], "horizon": 5, "devil": hole}
    st = _st(anomalies={}, pipeline=[idea])
    q, why, seed = projects.self_question(st)
    assert "ثغرة لنادر" in q and "السوق الضعيف" in why and seed["when"] == idea["when"]


def test_nothing_to_ask_opens_nothing():
    assert projects.self_open(_st(anomalies={}), TODAY, NOW) is None


def test_a_project_keeps_the_idea_it_started_from():
    st = _st()
    p = projects.self_open(st, TODAY, NOW)
    st["library"] = [{"topic": p["q"], "summary": "x", "sources": [{"title": "a"}]}]
    st["experiments"] = [{"source_topic": p["q"], "when": [{"f": "rsi", "op": "<", "v": 30}], "title": "غيرها"}]
    assert projects._study(st, p, TODAY, NOW)
    assert p["seed"]["when"] == FOUND["when"] and p["stage"] == "اختراع"


def test_same_conditions_held_longer_are_one_bet_in_the_plan():
    a = {"key": "body_pct>1.524|10", "title": "جسم كبير 10", "status": "متابعة", "when": [{"f": "body_pct", "op": ">", "v": 1.524}], "horizon": 10}
    b = {"key": "body_pct>1.522|5", "title": "جسم كبير 5", "status": "متابعة", "when": [{"f": "body_pct", "op": ">", "v": 1.522}], "horizon": 5}
    c = {"key": "rsi<24|5", "title": "RSI", "status": "متابعة", "when": [{"f": "rsi", "op": "<", "v": 24}], "horizon": 5}
    st = {"team": {}, "pipeline": [a, b, c], "curiosity": []}
    plan = council.make_plan(st, TODAY, NOW)
    keys = plan["rank_keys"]
    assert len(keys) == 2 and "rsi<24|5" in keys and sum(1 for k in keys if k.startswith("body_pct")) == 1
    assert next(r for r in plan["rank"] if r["key"].startswith("body_pct"))["copies"] == 1


def test_a_study_without_an_idea_tests_its_subject_once_per_condition():
    dfs = _two_month_market()
    context.use(dfs)
    st = {"experiments": []}
    i = sm.topic_idea(st, "هل الـ RSI الواطي بيرتد؟", dfs)
    assert i and i["when"][0]["f"] == "rsi" and i["when"][0]["op"] == "<" and i["title"].startswith("من موضوع المذاكرة")
    st["experiments"].append({"when": i["when"]})
    j = sm.topic_idea(st, "هل الـ RSI الواطي بيرتد؟", dfs)
    assert j["when"][0]["op"] == ">"
    st["experiments"].append({"when": j["when"]})
    assert sm.topic_idea(st, "هل الـ RSI الواطي بيرتد؟", dfs) is None
    assert sm.topic_idea({"experiments": []}, "سؤال عن الإدارة", dfs) is None


def test_the_count_of_tests_survives_a_trimmed_list():
    st = {"experiments": [{}] * 40, "counts": {"experiment": 95}}
    assert shadia.experiments_run(st) == 95
    assert shadia.experiments_run({"experiments": [{}] * 3}) == 3

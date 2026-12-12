"""The company (0.89.0): a job card per member, KPIs from real records only, a weekly review, and Rashid screening
Shady's own off-topic questions. No model, no trading rule, no money."""
import ast
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from engine import company, team  # noqa: E402

NOW = "2026-12-11T20:00:00+00:00"


def _st():
    st = {"team": {}, "curiosity": [], "library": [], "pipeline": []}
    team.T(st)
    return st


def test_on_topic_keeps_market_questions_and_drops_the_rest():
    assert company.on_topic("هل RSI تحت 30 بيكسب في البورصة المصرية؟")
    assert company.on_topic("إزاي حجم التداول بيتغير بعد أسهم المنحة؟")
    assert not company.on_topic("إزاي نقدر نقلل استهلاك ساعات المعالجات في التجارب الحاسوبية")
    assert not company.on_topic("إيه هي أفضل حزم البرمجيات اللي ممكن تحل مشاكل الحوسبة السحابية؟")
    assert not company.on_topic("إيه هي النسب المالية في القوائم اللي بتكشف التلاعب المحاسبي؟")


def test_rashid_screens_only_shadys_own_questions_and_says_why():
    st = _st()
    st["curiosity"] = [{"q": "إزاي الحوسبة السحابية بتشتغل؟", "from": "فضوله"},
                       {"q": "إزاي الحوسبة السحابية بتشتغل للمرة التانية؟", "from": "عربي علّمني"},
                       {"q": "التعلم الطموح", "from": "منهج البداية"},
                       {"q": "هل الشمعة الطويلة بتكمل في الأسهم السايلة؟", "from": "فضوله"}]
    assert company.screen(st, "2026-12-11", NOW) == 1
    assert [x["from"] for x in st["curiosity"]] == ["عربي علّمني", "منهج البداية", "فضوله"]
    m = team.T(st)["room"][-1]
    assert m["from"] == "رشيد" and m["to"] == "شادي" and "شلت 1 سؤال" in m["text"]
    assert company.C(st)["screen"]["dropped"] == 1
    assert company.screen(st, "2026-12-11", NOW) == 0


def test_kpis_say_lissa_without_data_and_never_guess():
    st = _st()
    v = company.view(st, "2026-12-11")
    assert set(v["people"]) == set(company.CHARTER)
    for k, p in v["people"].items():
        assert p["title"] and p["mission"] and p["dept"] and p["kpis"], k
        for x in p["kpis"]:
            assert x["v"] is None or isinstance(x["v"], (int, float)), (k, x)
            assert x["ok"] is None if x["v"] is None else isinstance(x["ok"], bool)
    assert v["people"]["شادي"]["kpis"][0]["v"] is None       # fewer than 5 studies: no rate yet


def test_shadys_kpis_come_from_his_own_record():
    st = _st()
    st["library"] = [{"topic": f"هل RSI {i} بيكسب في البورصة؟", "from": "فضوله"} for i in range(10)]
    st["experiments"] = [{"author": "شادي", "source_topic": "هل RSI 3 بيكسب في البورصة؟"},
                         {"author": "شادي", "source_topic": "هل RSI 7 بيكسب في البورصة؟"}]
    st["pipeline"] = [{"key": "a", "found_by": "شاديه", "date": "2026-12-10", "status": "ثابتة"},
                      {"key": "b", "found_by": "شادي", "date": "2026-12-10", "status": "جديدة"}]
    k = {x["ar"]: x for x in company.kpis(st, "شادي", "2026-12-11")}
    assert k["مذاكرة طلّعت فكرة اتجرّبت"]["v"] == 20 and k["مذاكرة طلّعت فكرة اتجرّبت"]["ok"] is False
    assert k["مذاكرته في صميم الشغل"]["v"] == 100
    assert k["أفكار بعتها لشاديه آخر أسبوعين"]["v"] == 1      # hers ("شاديه") is not his


def test_by_shady_does_not_take_shadias_ideas():
    assert team.by_shady({"found_by": "شادي"}) and team.by_shady({"found_by": "شادي (مراجعة)"})
    assert not team.by_shady({"found_by": "شاديه"}) and not team.by_shady({"found_by": "شاديه (تطوّر)"})


def test_weekly_review_once_a_week_with_a_star_and_focus_lines():
    st = _st()
    st["library"] = [{"topic": f"هل RSI {i} بيكسب في البورصة؟", "from": "فضوله"} for i in range(10)]
    st["pipeline"] = [{"key": "a", "found_by": "شاديه", "date": "2026-12-01", "status": "جديدة"}]
    team.T(st)["plan"] = {"date": "2026-12-11", "study": []}
    r = company.review(st, "2026-12-11", NOW)
    assert r and r["star"] == "رشيد"                        # his plan is fresh; nobody else met every target
    assert "شاديه" in r["focus"] and "شادي" in r["focus"]   # an old idea waits for her, his studies made no idea
    assert "مراجعة الأسبوع" in team.T(st)["room"][-1]["text"]
    assert company.review(st, "2026-12-14", NOW) is None     # not a week yet
    assert company.review(st, "2026-12-18", NOW)
    assert len(company.C(st)["weeks"]) == 2
    v = company.view(st, "2026-12-18")
    assert v["people"]["رشيد"]["star"] in (True, False) and v["weeks"] == 2


def test_no_model_no_journal_no_rules():
    tree = ast.parse(open(os.path.join(ROOT, "engine/company.py"), encoding="utf-8").read())
    mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {f"{n.module or ''}:{a.name}" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert mods <= {"datetime", "re", "zoneinfo:ZoneInfo", ":team", ":shadia", ":designer", ":inventor", ":salim_ideas"}, mods


def test_a_plan_written_by_the_night_round_never_shows_a_negative_age():
    st = {"shift": {"date": "2026-12-11"}, "team": {"plan": {"date": "2026-12-12", "study": []}}}
    k = company.kpis(st, "رشيد", "2026-12-11")[0]
    assert k["v"] == 0 and k["ok"] is True
    v = company.view(st)
    assert v["people"]["رشيد"]["kpis"][0]["v"] >= 0

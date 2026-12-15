"""1.1.0: the team audit's fixes and upgrades.

* Shady: team questions answered on the prices (engine/quant.py), a catalog of documented effects
  (engine/anomalies.py), and Nader's questions never answered with a tour of today's prices.
* Shadia and Rashid: near-copies of one idea are one idea.
* Nader: two more questions (market regimes, liquid stocks) that are reported but do not change his verdict.
* Rashid and Salim: a round with nothing new is not a new plan or a new audit post.
* Salim: at least 10 measured or researched ideas a day, then 5 hours of rest.
* Youssef: up to 4 sessions a night.
* The day's log: a repeated line is counted, not added again.
"""
import json

from engine import anomalies, context, council, designer, employee_life, quant, salim_ideas as si, shadia, shady_mind as sm
from tests.test_council import _common_day_market, _two_month_market

TODAY, NOW = "2026-12-12", "2026-12-12T09:00:00+00:00"
WICK = {"key": "lower_wick>60|5", "title": "فتيلة سفلية طويلة", "when": [{"f": "lower_wick", "op": ">", "v": 60}], "horizon": 5,
        "status": "متابعة"}


def _act(log):
    return lambda kind, text, xp=0, place="desk": log.append((kind, text))


# ---------- Shady and Nader ----------
def test_nader_questions_are_not_tours():
    for k in ("months", "days", "entry"):
        assert not sm.wants_tour(council.DEVIL_Q[k].format(t="س"), "نادر")
        assert not sm.wants_tour(council.DEVIL_Q[k].format(t="س"))
    assert sm.wants_tour("ذاكر كل الاسهم بحالتهم انهارده") and sm.wants_tour("ادرس السوق النهارده")


def test_lab_answers_months_days_and_entry_from_the_prices():
    dfs = _two_month_market()
    context.use(dfs)
    st = {"pipeline": [dict(WICK)]}
    for k in ("months", "days", "entry"):
        item = {"q": council.DEVIL_Q[k].format(t=council._short(WICK["title"])), "from": "نادر"}
        res = quant.answer(st, item, dfs)
        assert res and res["kind"] == k and res["ref"] == WICK["key"] and res["points"]
    m = quant.months(WICK, dfs)
    assert m["numbers"]["share_top"] >= 50          # the lift lived in two months: the lab sees it
    assert len(quant.entry(WICK, dfs)["points"]) == 4


def test_lab_sees_a_common_day_edge():
    dfs = _common_day_market()
    context.use(dfs)
    r = quant.days(WICK, dfs)
    assert r and r["numbers"]["days"] <= 40


def test_resolve_by_ref_then_by_title():
    st = {"pipeline": [dict(WICK), {"key": "x", "title": "حاجة تانية", "when": [], "status": "جديدة"}]}
    assert quant.resolve(st, {"ref": "lower_wick>60|5", "q": "?"})["key"] == WICK["key"]
    assert quant.resolve(st, {"q": "ليه مكسب فكرة «فتيلة سفلية طويلة» متركّز"})["key"] == WICK["key"]
    assert quant.resolve(st, {"q": "سؤال من غير فكرة"}) is None


def test_lab_round_answers_without_a_model_and_feeds_the_library(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("no model in the lab")
    monkeypatch.setattr(sm, "second_opinion", boom)
    monkeypatch.setattr(sm, "grounded", boom)
    dfs = _two_month_market()
    context.use(dfs)
    q = council.DEVIL_Q["months"].format(t=council._short(WICK["title"]))
    st = {"pipeline": [dict(WICK)], "curiosity": [{"q": q, "from": "نادر", "ref": WICK["key"], "hole": "months"}]}
    log = []
    out = sm.lab_round(st, dfs, _act(log), TODAY)
    assert out["answered"] == 1 and out["anomalies"] == anomalies.PER_ROUND
    e = st["library"][-1]
    assert e["lab"] == "months" and e["from"] == "نادر" and "من غير نموذج" in e["model"] and e["topic"] == q
    assert not st["curiosity"]
    assert len(st["anomalies"]) == anomalies.PER_ROUND and len(st["experiments"]) >= anomalies.PER_ROUND   # each test counts
    st["curiosity"] = [{"q": q, "from": "نادر"}]          # the same question this week: answered already, not again
    assert sm.lab_round(st, dfs, _act(log), TODAY)["answered"] == 0 and not st["curiosity"]


def test_anomaly_thresholds_come_from_the_first_60_percent_only():
    dfs = _two_month_market()
    context.use(dfs)
    A = {a["anomaly"]: a for a in anomalies.ideas(dfs, side=None)}
    assert len(A) == len(anomalies.CATALOG)
    import numpy as np
    v = anomalies._fit_values(dfs, "ret5")
    assert A["reversal_week"]["when"][0]["v"] == round(float(np.quantile(v, 0.10)), 3)
    late = dict(dfs)
    for k, d in late.items():                       # change only the last 40%: the thresholds must not move
        d = d.copy()
        cut = int(len(d) * 0.6) + 5
        d.iloc[cut:, d.columns.get_loc("close")] *= 3
        late[k] = d
    shadia._CACHE.clear()
    context.use(late)
    assert anomalies.ideas(late, side=None)[0]["when"] == A["reversal_week"]["when"]
    assert all(a["source"] for a in A.values()) and A["max_lottery"]["side"] == "avoid"


def test_avoid_entries_are_never_sent():
    assert anomalies.verdict({"avg_pct": 1, "t": -3, "diff_pct": -1}, "avoid").startswith("موجودة")
    assert anomalies.verdict({"avg_pct": 1, "t": 3, "diff_pct": 1}, "avoid") == "مش موجودة في بورصتنا"


def test_nader_new_checks_count_in_his_verdict():
    dfs = _two_month_market()
    context.use(dfs)
    res = council.devil(WICK, dfs)
    keys = {c["key"] for c in res["checks"]}
    assert {"regime", "liquidity"} <= keys and not any(c.get("soft") for c in res["checks"])
    judged = [c for c in res["checks"] if c["ok"] is not None]
    assert res["ok"] == all(c["ok"] for c in judged)
    st = {"team": {}, "pipeline": [dict(WICK)], "curiosity": []}
    council.attack(st, st["pipeline"][0], dfs, TODAY, NOW)
    assert all(x.get("ref") == WICK["key"] and x.get("hole") for x in st["curiosity"])


def test_failing_the_regime_check_blocks_the_proposal():
    p = {"devil": {"ok": False, "checks": [{"key": "months", "ok": True, "ar": "a"}, {"key": "regime", "ok": False, "ar": "b"}]}}
    assert council.blocks_proposal(p) and [h["key"] for h in council.holes(p)] == ["devil_regime"]
    assert not council.blocks_proposal({"devil": {"ok": True, "checks": [{"key": "liquidity", "ok": None, "ar": "c"}]}})


# ---------- near-copies ----------
def test_near_copies_are_one_idea():
    a = {"when": [{"f": "body_pct", "op": ">", "v": 1.522}], "horizon": 5}
    assert shadia.near_copy(a, {"when": [{"f": "body_pct", "op": ">", "v": 1.589}], "horizon": 5})
    assert not shadia.near_copy(a, {"when": [{"f": "body_pct", "op": ">", "v": 1.522}], "horizon": 10})
    assert not shadia.near_copy(a, {"when": [{"f": "body_pct", "op": ">", "v": 2.5}], "horizon": 5})
    st = {"pipeline": []}
    rec = {"when": a["when"], "horizon": 5, "n": 100, "t": 3, "diff_pct": 0.5, "title": "x"}
    assert shadia.enqueue(st, rec, TODAY)
    assert shadia.enqueue(st, dict(rec, when=[{"f": "body_pct", "op": ">", "v": 1.524}]), TODAY) is None
    assert st["shadia"]["near_copies"] == 1


def test_rashid_ranks_one_of_each_family():
    P = [{"key": f"body_pct>{v}|5", "title": f"شمعة {v}", "when": [{"f": "body_pct", "op": ">", "v": v}], "horizon": 5, "status": "متابعة"}
         for v in (1.522, 1.524, 1.589)]
    P.append({"key": "rsi<25|5", "title": "rsi", "when": [{"f": "rsi", "op": "<", "v": 25}], "horizon": 5, "status": "متابعة"})
    st = {"pipeline": P, "team": {}, "curiosity": []}
    plan = council.make_plan(st, TODAY, NOW)
    keys = [r["key"] for r in plan["rank"]]
    assert len(keys) == 2 and sum(r["copies"] for r in plan["rank"]) == 2


def test_a_plan_with_nothing_new_is_not_a_new_version():
    P = [dict(WICK)]
    st = {"pipeline": P, "team": {}, "curiosity": []}
    council.make_plan(st, TODAY, NOW)
    st = json.loads(json.dumps(st, ensure_ascii=False))     # what the next round reads back from employee.json
    v = st["team"]["plan"].get("v")
    council.make_plan(st, TODAY, "2026-12-12T09:30:00+00:00")
    assert st["team"]["plan"].get("v") == v


# ---------- Salim ----------
PAGE = "<html><head><style>" + "".join(f".c{k}{{border-radius:{k + 1}px;padding:{k * 3 + 1}px;color:#{k:06x}}}" for k in range(50)) \
       + "</style></head><body>" + "".join("<h2>🎨 عنوان</h2><button>✕</button>" for _ in range(30)) \
       + '<input type="number"><script>setTimeout(1);setTimeout(2);setTimeout(3);setTimeout(4);setTimeout(5);setTimeout(6)</script></body></html>'


def test_measured_ideas_have_numbers_and_a_standard():
    ideas = si.measure(PAGE)
    assert len(ideas) >= 6
    for x in ideas:
        assert x["sig"] and x["src"] and any(ch.isdigit() for ch in x["evidence"]) or "مفيش" in x["evidence"]
    good = '<html><style>.a{border-radius:4px;padding:8px}</style><body><button aria-label="x">✕</button></body></html>'
    assert not [x for x in si.measure(good) if x["sig"] in ("radius", "grid8", "btn_names")]


def test_salim_makes_ten_ideas_then_rests_five_hours(tmp_path):
    (tmp_path / "index.html").write_text(PAGE, encoding="utf-8")
    st = {"tasks": [], "team": {"room": []}, "anomalies": {"a": 1}, "lab": {"x": 1}}
    import datetime as dt
    t0 = dt.datetime(2026, 12, 12, 7, 0, tzinfo=dt.timezone.utc)
    rested_at = None
    for k in range(12):
        now = (t0 + dt.timedelta(minutes=25 * k)).isoformat(timespec="seconds")
        designer.round_(st, str(tmp_path), TODAY, now, None, None)
        if (st["design"].get("day") or {}).get("rest_until") and rested_at is None:
            rested_at = now
    d = st["design"]
    assert si.today_count(d, TODAY) >= si.DAILY_TARGET and rested_at
    assert len({x["title"] for x in d["ideas"]}) == len(d["ideas"])            # no repeats
    assert any(x["kind"] == "بيانات" for x in d["ideas"])
    n = len(d["ideas"])
    during = (dt.datetime.fromisoformat(rested_at) + dt.timedelta(hours=2)).isoformat()
    assert si.resting(d, during) and not si.resting(d, (dt.datetime.fromisoformat(rested_at) + dt.timedelta(hours=5, minutes=1)).isoformat())
    designer.round_(st, str(tmp_path), TODAY, during, None, None)
    assert len(d["ideas"]) == n                                                    # resting: nothing new
    assert any(m["kind"] == "design_rest" for m in st["team"]["room"])
    i = d["ideas"][0]["id"]                                                        # the owner answers an idea from the app
    assert "اتوافق" in designer.answer(st, i, "موافق", TODAY, during)


def test_repeats_and_refused_ideas_are_skipped():
    d = {"ideas": [], "proposals": [{"check": "type_scale", "status": "معروض عليك", "title": "نوحّد أحجام الخطوط"}]}
    x = {"sig": "radius", "title": "نوحّد استدارة الكروت", "kind": "قياس"}
    assert si.fresh(d, x, TODAY)
    si.add(d, x, TODAY, NOW)
    assert not si.fresh(d, x, TODAY) and not si.fresh(d, x, "2026-12-20") and si.fresh(d, x, "2026-12-30")
    d["ideas"][0]["status"] = "اترفض"
    assert not si.fresh(d, x, "2027-03-01")
    assert not si.fresh(d, {"sig": None, "title": "سلم خطوط جديد للعناوين", "kind": "بحث"}, TODAY)   # an open proposal's theme


def test_design_study_rejects_open_sources(monkeypatch):
    monkeypatch.setattr(sm, "grounded", lambda k, p, q: (json.dumps({"summary": "s", "apply": "a", "ideas": [{"title": "t", "fits": True}]}),
                                                         [{"title": "iOS - Wikipedia", "uri": "https://en.wikipedia.org/wiki/IOS"}],
                                                         "gemini (مصادر مفتوحة)"))

    def offline(*a, **k):   # 1.2.0 then tries the official pages: no network in tests
        raise OSError("offline")
    monkeypatch.setattr(sm, "_get", offline)
    st = {"tasks": [], "team": {"room": []}}
    assert designer.study(st, "k", TODAY, NOW) is None and not designer.D(st)["library"] and not designer.D(st)["ideas"]


def test_design_study_keeps_only_fitting_ideas(monkeypatch):
    monkeypatch.setattr(sm, "grounded", lambda k, p, q: (json.dumps({"summary": "s", "apply": "a", "ideas": [
        {"title": "نعمل هزاز خفيف لما الصفقة توصل الهدف", "why": "Apple", "fits": True},
        {"title": "نستخدم Liquid Glass في كل حاجة", "why": "iOS 26", "fits": False}]}),
        [{"title": "Apple HIG", "uri": "https://developer.apple.com/design/"}], "gemini-x"))
    st = {"tasks": [], "team": {"room": []}}
    e = designer.study(st, "k", TODAY, NOW)
    assert e["ideas"] == 1 and designer.D(st)["ideas"][0]["kind"] == "بحث"


# ---------- the log ----------
def test_a_repeated_line_is_counted_not_added():
    log = []
    for _ in range(5):
        employee_life.log_push(log, {"t": "x", "kind": "design_audit", "text": "فحص", "xp": 1})
    employee_life.log_push(log, {"t": "y", "kind": "study", "text": "ذاكر", "xp": 1})
    assert len(log) == 2 and log[0]["x"] == 5


def test_a_verdict_without_the_new_questions_is_judged_again():
    old = {"date": TODAY, "ok": True, "checks": [{"key": "months", "ok": True, "ar": "a"}]}
    assert council._stale(old, TODAY)
    assert not council._stale(dict(old, checks=old["checks"] + [{"key": "regime", "ok": True, "ar": "b"}]), TODAY)

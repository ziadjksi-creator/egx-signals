"""The council (engine/council.py): Nader, the devil's advocate, finds the hole in an idea Shadia cleared; Rashid,
the strategist, turns the debate into a plan the team follows; the owner can give any of them a task."""
import ast
import json

import numpy as np
import pandas as pd

from engine import council, shadia, shady_mind, team
from tests.test_team import NOW, D, _act, _market, _p


def _walks(n_stocks=12, n=900, seed=7):
    r = np.random.default_rng(seed)
    out = []
    for _k in range(n_stocks):
        o, c = np.full(n, 100.0), np.full(n, 100.0)
        for i in range(1, n):
            o[i] = c[i - 1] * (1 + r.normal(0, 0.003))
            c[i] = o[i] * (1 + r.normal(0, 0.015))
        out.append((o, c))
    return out, pd.bdate_range("2021-01-01", periods=n)


def _frame(o, c, idx, wick):
    h = np.maximum(o, c) * 1.002
    lo = np.minimum(o, c) * 0.998
    lo[wick] = np.minimum(o, c)[wick] * 0.96
    return pd.DataFrame({"open": o, "high": h, "low": np.minimum(lo, np.minimum(o, c)), "close": c, "volume": 1e6}, index=idx)


def _two_month_market(seed=7):
    """Long lower wicks everywhere, but the lift after them only happened in two months of the whole history."""
    W, idx = _walks(seed=seed)
    r = np.random.default_rng(seed + 1)
    lucky = (idx.year * 12 + idx.month).isin({2022 * 12 + 3, 2023 * 12 + 7})
    out = {}
    for k, (o, c) in enumerate(W):
        wick = r.random(len(c)) < 0.08
        for i in np.where(wick & lucky)[0]:
            if i + 6 < len(c):
                k5 = np.r_[1 + 0.08 * np.arange(1, 6) / 5, np.full(len(c) - i - 7, 1.08)]
                o[i + 2:] *= k5
                c[i + 2:] *= k5
        out[f"S{k}.CA"] = _frame(o, c, idx, wick)
    return out


def _common_day_market(seed=11):
    """Every stock signals on the same few days, and what follows is one common shock per day: many cases, few days."""
    W, idx = _walks(seed=seed)
    r = np.random.default_rng(seed + 1)
    days = r.choice(np.arange(10, len(idx) - 10), 40, replace=False)
    shock = r.normal(0.012, 0.05, len(days))
    out = {}
    for k, (o, c) in enumerate(W):
        wick = np.zeros(len(c), bool)
        wick[days] = True
        for d, s in zip(days, shock):
            o[d + 2:] *= 1 + s
            c[d + 2:] *= 1 + s
        out[f"S{k}.CA"] = _frame(o, c, idx, wick)
    return out


def _overnight_market(seed=13):
    """The gain after the signal is there for one session only: who buys the next session gets 3%, a day later nothing."""
    W, idx = _walks(seed=seed)
    r = np.random.default_rng(seed + 1)
    out = {}
    for k, (o, c) in enumerate(W):
        wick = r.random(len(c)) < 0.08
        for i in np.where(wick)[0]:
            if i + 6 < len(c):
                o[i + 2:] *= 1.03
                c[i + 2:] *= 1.03
        out[f"S{k}.CA"] = _frame(o, c, idx, wick)
    return out


def _check(res, key):
    return next(c for c in res["checks"] if c["key"] == key)


# ---------- Nader ----------
def test_tasks_are_parsed_by_member_and_idea():
    assert council.parse_task("[نادر @rsi<23.8|5] دوّر فيها") == ("نادر", "rsi<23.8|5", "دوّر فيها")
    assert council.parse_task("[شادية] سؤال") == ("شاديه", None, "سؤال")
    assert council.parse_task(" [رشيد]خطة؟") == ("رشيد", None, "خطة؟")
    assert council.parse_task("إزاي أقرا الميزانية؟") == (None, None, "إزاي أقرا الميزانية؟")
    assert council.parse_task("[حد تاني] x")[0] is None


def test_nader_finds_no_hole_in_a_broad_edge():
    res = council.devil(_p(), _market(edge=0.5, seed=4, n=1300))
    assert res["ok"] is True and {c["key"] for c in res["checks"]} >= {"months", "days", "entry", "regime", "liquidity"}
    assert all(c["ok"] for c in res["checks"] if c["ok"] is not None)


def test_nader_catches_an_edge_made_in_two_months():
    dfs = _two_month_market()
    o = shadia._obs(_p(), dfs)
    assert shadia._diff(o[0], o[1], None, o[4], 5)["diff"] > 0.1   # on all history it looks like an edge
    res = council.devil(_p(), dfs)
    m = _check(res, "months")
    assert res["ok"] is False and m["ok"] is False and "2022-03" in m["ar"] and "2023-07" in m["ar"]


def test_nader_counts_each_day_once_when_the_stocks_move_together():
    dfs = _common_day_market()
    o = shadia._obs(_p(), dfs)
    raw = np.concatenate([d["close"].shift(-6).to_numpy() / d["close"].to_numpy() - 1 for d in dfs.values()])
    hit = np.concatenate([shadia._feat(d)["lower_wick"] > 60 for d in dfs.values()])
    ok = np.isfinite(raw)
    assert shadia._diff(raw[ok], hit[ok])["t"] >= 2                        # case by case, against any day, it looks significant
    full = shadia._diff(o[0], o[1], None, o[4], 5)
    assert abs(full["t"]) < 2                                              # against the same days' market there is nothing in it
    d = _check(council.devil(_p(), dfs), "days")
    assert d["ok"] is False and "حالة وقعت في" in d["ar"]


def test_nader_catches_a_gain_that_does_not_wait_a_day():
    dfs = _overnight_market()
    p = _p()
    r, hit, _y, _o, day, cost = shadia._obs(p, dfs)
    assert shadia._diff(r, hit, None, day, 5)["avg"] - cost.mean() > 0        # bought the next session it pays
    e = _check(council.devil(p, dfs), "entry")
    assert e["ok"] is False and "لو اتأخرت جلسة" in e["ar"]


def test_nader_cannot_judge_without_cases():
    res = council.devil(dict(_p(), when=[{"f": "lower_wick", "op": ">", "v": 1e9}]), _market(n=600))
    assert res["ok"] is None


def test_his_hole_stops_an_idea_in_shadys_challenge_and_she_accepts():
    dfs = _market(edge=0.5, seed=4, n=1300)
    hole = {"ok": False, "date": D, "checks": [{"key": "months", "ok": False, "ar": "المكسب كله في شهرين"}]}
    st = {"pipeline": [_p(status="ثابتة", check={"ok": True, "t": 9, "need": 3, "checks": []}, checked_at=D, devil=hole)]}
    team.shady_reviews(st, dfs, 3, D, NOW, _act())
    p = st["pipeline"][0]
    assert p["status"] == "مختلفين عليها" and any(c["key"] == "devil_months" for c in p["challenge"]["checks"])
    assert "نادر" in team.last_msg(st, "challenge", "k1")["text"]
    team.shadia_replies(st, 3, D, NOW)
    assert p["status"] == "مش ثابتة" and p["killed_by"] == team.SHADY


def test_shady_waits_for_nader_before_following_and_then_follows():
    dfs = _market(edge=0.5, seed=4, n=1300)
    st = {"pipeline": [_p()]}
    shadia.round_(st, dfs, _act(), D, level_n=3, now_iso=NOW)
    p = st["pipeline"][0]
    team.shady_reviews(st, dfs, 3, D, NOW, _act())
    assert p["status"] == "ثابتة" and "challenge" not in p            # Nader looks first
    log = []
    council.night(st, dfs, D, NOW, _act(log))
    assert p["devil"]["ok"] is True and team.last_msg(st, "devil", "k1")["from"] == council.NADER
    team.shady_reviews(st, dfs, 3, D, NOW, _act())
    assert p["status"] == "متابعة"
    st2 = {"pipeline": [_p(status="ثابتة", check={"ok": True, "checks": []}, checked_at="2026-12-08")]}
    team.shady_reviews(st2, dfs, 3, D, NOW, _act())
    assert st2["pipeline"][0]["status"] == "متابعة"                     # he waits two days at most


def test_a_followed_idea_with_his_hole_is_not_proposed_for_the_rules():
    hole = {"ok": False, "date": D, "checks": [{"key": "entry", "ok": False, "ar": "x"}]}
    st = {"pipeline": [_p(status="متابعة", check={"ok": True, "checks": []}, devil=hole)]}
    rng = np.random.default_rng(0)
    pos = [{"idea_key": "k1", "status": "win", "ret": float(x)} for x in rng.normal(1.2, 1.0, team.PROPOSE_N)]
    team.learn_live(st, pos, D, NOW)
    assert st["team"]["proposals"] == [] and st["pipeline"][0]["status"] == "متابعة"
    plan = council.make_plan(st, D, NOW)
    assert any("نادر" in r for r in plan["risks"])
    st["pipeline"][0]["devil"] = {"ok": True, "date": D, "checks": []}
    team.learn_live(st, pos, D, NOW)
    assert len(st["team"]["proposals"]) == 1


def test_a_hole_becomes_his_study_question_after_the_owners_lessons():
    dfs = _two_month_market()
    st = {"pipeline": [_p(status="متابعة", check={"ok": True, "checks": []})],
          "curiosity": [{"q": "درس منك", "from": shady_mind.TASK_FROM}, {"q": "منهج", "from": "منهج البداية"}]}
    council.attack(st, st["pipeline"][0], dfs, D, NOW, _act())
    q = [x["from"] for x in st["curiosity"]]
    assert q[0] == shady_mind.TASK_FROM and q[1] == council.NADER and "شهور قليلة" in st["curiosity"][1]["q"]
    assert team.last_msg(st, "devil_reply", "k1")["from"] == team.SHADIA


# ---------- Rashid ----------
def test_rashid_orders_her_queue_and_she_follows_it():
    dfs = _market(edge=0.5, seed=4, n=1300)
    st = {"pipeline": [_p("k1", first={"n": 300, "t": 2.5}), _p("k2", first={"n": 300, "t": 3.0}),
                       _p("k3", first={"n": 300, "t": 2.1}, pred=0.9)]}
    plan = council.make_plan(st, D, NOW)
    assert plan["queue"] == ["k3", "k2", "k1"]
    shadia.round_(st, dfs, _act(), D, level_n=3, now_iso=NOW)          # two checks a round
    done = [p["key"] for p in st["pipeline"] if p.get("check")]
    assert done == ["k2", "k3"] or set(done) == {"k2", "k3"}


def test_rashid_moves_the_teams_questions_forward_and_speaks_only_on_change():
    st = {"pipeline": [_p(status="ثابتة", check={"ok": True, "checks": []})],
          "curiosity": [{"q": "منهج", "from": "منهج البداية"}, {"q": "سؤال شاديه", "from": team.SHADIA},
                        {"q": "درس منك", "from": shady_mind.TASK_FROM}]}
    council.make_plan(st, D, NOW)
    assert [x["q"] for x in st["curiosity"]] == ["درس منك", "سؤال شاديه", "منهج"]
    council.make_plan(st, D, NOW)
    assert sum(1 for m in st["team"]["room"] if m["kind"] == "plan") == 1
    assert st["team"]["plan"]["study"] == ["سؤال شاديه"] and st["team"]["plan"]["rank"][0]["key"] == "k1"


def test_rashid_asks_for_down_market_ideas_when_all_need_a_rising_market():
    st = {"pipeline": [_p(status="متابعة", understanding={"only": "up"})], "team": {"market": {"up": False, "breadth": 30.0, "ar": "نازل"}}}
    council.make_plan(st, D, NOW)
    assert st["curiosity"][0]["from"] == council.RASHID and "نازل" in st["curiosity"][0]["q"]


# ---------- tasks from the owner ----------
def test_tasks_reach_each_member_and_are_carried_out(monkeypatch):
    dfs = _market(edge=0.5, seed=4, n=1300)
    msgs = [{"id": "a", "text": "[نادر @k1] دوّر فيها"}, {"id": "b", "text": "[رشيد] إيه الخطة؟"},
            {"id": "c", "text": "[شاديه] إزاي أقرا الميزانية؟"}, {"id": "d", "text": "[شاديه @k1] افحصيها تاني"},
            {"id": "e", "text": "علّمني الشموع"}, {"id": "f", "text": "[نادر @مش-موجودة] x"}]
    monkeypatch.setattr(shady_mind, "inbox", lambda topic, since="26h": msgs)
    st = {"pipeline": [_p(status="متابعة", check={"ok": True, "checks": []})], "curiosity": []}
    assert shady_mind.take_inbox(st, D, _act()) == 6 and shady_mind.take_inbox(st, D, _act()) == 0   # each message once
    led = {t["text"]: t for t in st["tasks"]}
    assert led["[نادر @k1] دوّر فيها"]["to"] == council.NADER and led["[نادر @k1] دوّر فيها"]["ref"] == "k1"
    assert st["curiosity"][0]["q"] == "علّمني الشموع" and "to" not in led["علّمني الشموع"]
    council.day(st, D, NOW, _act())
    assert led["[رشيد] إيه الخطة؟"]["status"] == "done" and "طلبك" in team.last_msg(st, "plan")["text"]
    assert led["[نادر @k1] دوّر فيها"]["status"] == "queued"           # his work needs the night's five years
    for _ in range(3):
        council.night(st, dfs, D, NOW, _act())
    assert all(t["status"] == "done" for t in st["tasks"] if t.get("to")), st["tasks"]
    assert "ملقاش ثغرة" in led["[نادر @k1] دوّر فيها"]["result"]
    assert "مش موجودة" in led["[نادر @مش-موجودة] x"]["result"]
    assert st["pipeline"][0]["recheck"]["ok"] is True and team.last_msg(st, "recheck", "k1")["from"] == team.SHADIA
    assert "إزاي أقرا الميزانية؟" in [x["q"] for x in st["curiosity"]]       # a web question goes to Shady
    assert {t["text"]: t for t in st["tasks"]}["إزاي أقرا الميزانية؟"]["status"] == "queued"
    json.dumps(st, ensure_ascii=False)


def test_rashid_can_put_one_idea_in_focus():
    st = {"pipeline": [_p("k1", first={"n": 300, "t": 3.0}), _p("k2", first={"n": 300, "t": 2.0})]}
    shady_mind.task_set(st, "[رشيد @k2] ركّزوا عليها", "queued", D, to=council.RASHID, ref="k2")
    council.day(st, D, NOW)
    plan = st["team"]["plan"]
    assert plan["queue"][0] == "k2" and plan["rank"][0]["key"] == "k2" and plan["focus"]["key"] == "k2"
    assert any("الفريق مركّز عليها" in x["q"] for x in st["curiosity"])


def test_council_members_measured_and_in_the_people_panel():
    st = {"pipeline": [_p(status="متابعة", devil={"ok": False, "checks": []})]}
    council.make_plan(st, D, NOW)
    t = team.refresh(st)
    assert {council.NADER, council.RASHID, team.SHADY, team.SHADIA} <= set(t["people"])
    assert t["people"][council.NADER]["role"].startswith("محامي الشيطان") and t["people"][council.RASHID]["role"].startswith("الاستراتيجي")


def test_council_calls_no_model_and_touches_no_rules_or_money():
    tree = ast.parse(open("engine/council.py", encoding="utf-8").read())
    mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {f"{n.module or ''}:{a.name}" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert mods <= {"math", "re", "json", "os", "numpy", "datetime", ":shadia", ":team", ":shady_mind", ":quant", ":alpha_lab", ":referee", ":execution", ":faults"}, mods

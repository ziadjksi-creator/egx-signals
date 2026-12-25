"""The team (engine/team.py): Shady and Shadia talk, argue with evidence, learn from the forward record and tune
only their own whitelisted research settings."""
import datetime as dt
import json

import numpy as np
import pandas as pd

from engine import council, journal, shadia, team

D, NOW = "2026-12-11", "2026-12-11T20:00:00+00:00"


def _act(log=None):
    log = [] if log is None else log
    return lambda kind, text, xp=0, place="desk": log.append((kind, text, xp))


def _market(n_stocks=10, n=520, seed=1, edge=0.0, edge_stocks=None, turnover=None):
    """Random walks; `edge` plants a lift over the 5 sessions after a long lower wick in the stocks listed."""
    r = np.random.default_rng(seed)
    out = {}
    for k in range(n_stocks):
        ret = r.normal(0, 0.015, n)
        o, c = np.full(n, 0.0), np.full(n, 100.0)
        for i in range(1, n):
            o[i] = c[i - 1] * (1 + r.normal(0, 0.004))
            c[i] = o[i] * (1 + ret[i])
        h = np.maximum(o, c) * (1 + abs(r.normal(0, 0.004, n)))
        lo = np.minimum(o, c) * (1 - abs(r.normal(0, 0.004, n)))
        wick = r.random(n) < 0.08
        lo[wick] = np.minimum(o, c)[wick] * 0.96
        if edge and (edge_stocks is None or k in edge_stocks):
            for i in np.where(wick)[0]:          # it climbs over sessions 2 to 6 and stays: one who buys the next session still gets it
                if i + 6 < n:
                    k5 = np.r_[1 + edge * np.arange(1, 6) / 5 * 0.2, np.full(n - i - 7, 1 + edge * 0.2)]
                    for x in (o, c, h, lo):
                        x[i + 2:] *= k5
        vol = (turnover or {}).get(k, 1e6)
        out[f"S{k}.CA"] = pd.DataFrame({"open": o, "high": np.maximum(h, np.maximum(o, c)), "low": np.minimum(lo, np.minimum(o, c)),
                                       "close": c, "volume": vol}, index=pd.bdate_range("2021-01-01", periods=n))
    return out


WICK = {"title": "ذيل سفلي طويل", "when": [{"f": "lower_wick", "op": ">", "v": 60}], "horizon": 5}


def _p(key="k1", status="جديدة", by="شادي", **kw):
    return dict({"key": key, "title": f"فكرة {key}", "when": WICK["when"], "horizon": 5, "found_by": by, "date": D,
                 "status": status, "first": {"n": 300, "t": 3.2, "diff_pct": 0.8}}, **kw)


# ---------- the room ----------
def test_messages_thread_and_stay_bounded():
    st = {}
    a = team.say(st, team.SHADY, "send", "بعتلك فكرة", NOW, to=team.SHADIA, ref="k1")
    b = team.say(st, team.SHADIA, "verdict", "فحصتها", NOW, to=team.SHADY, ref="k1", reply_to=a)
    room = st["team"]["room"]
    assert room[-1]["reply_to"] == a and room[-1]["id"] == b and team.last_msg(st, "send", "k1")["id"] == a
    for k in range(team.ROOM_MAX + 20):
        team.say(st, team.TEAM, "x", str(k), NOW)
    assert len(st["team"]["room"]) == team.ROOM_MAX and st["team"]["room"][-1]["text"] == str(team.ROOM_MAX + 19)
    json.dumps(st, ensure_ascii=False)


# ---------- the settings they may change ----------
def test_settings_are_whitelisted_bounded_logged_throttled_and_revertible():
    st = {}
    assert team.cfg(st, "bar_bonus") == 0.0 and team.cfg(st, "checks_per_round") == 2
    assert team.set_cfg(st, "commission", 0.5, team.SHADIA, "x", D, NOW) is None              # not on the list: refused
    assert "commission" not in st["team"]["config"]["values"]
    ch = team.set_cfg(st, "bar_bonus", 9, team.SHADIA, "دقتها وحشة", D, NOW)
    assert ch["to"] == 1.5 and ch["from"] == 0.0 and ch["v"] == 1 and team.cfg(st, "bar_bonus") == 1.5   # clamped to its bound
    assert team.set_cfg(st, "bar_bonus", 0.5, team.SHADIA, "تاني", "2026-12-13", NOW) is None             # once a week per setting
    assert team.last_msg(st, "setting")["text"].count("1.5")
    r = team.revert(st, 1, "2026-12-12", NOW)
    assert r and r["to"] == 0.0 and team.cfg(st, "bar_bonus") == 0.0 and st["team"]["config"]["v"] == 2
    assert set(st["team"]["config"]["values"]) == set(team.SETTINGS)


def test_bar_bonus_reaches_her_strict_check():
    dfs = _market(edge=0.5, seed=4)
    base = shadia.check(WICK, dfs, n_tested=20)
    up = shadia.check(WICK, dfs, n_tested=20, bar_bonus=1.5)
    assert up["need"] == round(base["need"] + 1.5, 2) and "من الفريق" in up["checks"][0]["ar"]


# ---------- Shady's lens ----------
def test_his_challenge_kills_noise_and_passes_a_broad_edge():
    noise = team.challenge(WICK, _market(seed=2))
    assert noise["ok"] in (False, None)
    real = team.challenge(WICK, _market(edge=0.5, seed=4))
    assert real["ok"] is True and {c["key"] for c in real["checks"]} == {"recent", "net", "liquid", "spread"}


def test_his_challenge_catches_an_edge_carried_by_two_stocks():
    res = team.challenge(WICK, _market(edge=1.5, seed=4, edge_stocks={0, 1}))
    sp = next(c for c in res["checks"] if c["key"] == "spread")
    assert sp["ok"] is False and res["ok"] is False


def test_his_challenge_cannot_judge_without_cases():
    res = team.challenge(dict(WICK, when=[{"f": "lower_wick", "op": ">", "v": 1e9}]), _market())
    assert res["ok"] is None and res["checks"][0]["ok"] is None


# ---------- the argument ----------
def test_she_clears_he_approves_and_it_is_followed_only_from_level_3():
    dfs = _market(edge=0.5, seed=4, n=1300)
    for lv, want in ((2, "ثابتة"), (3, "متابعة")):
        st = {"pipeline": [_p()]}
        team.on_sent(st, st["pipeline"][0], D, NOW)
        shadia.round_(st, dfs, _act(), D, level_n=lv, now_iso=NOW)
        p = st["pipeline"][0]
        assert p["status"] == "ثابتة" and p["check"]["ok"] and p["check"]["need"] >= 3     # she no longer promotes by herself
        if lv >= 3:
            council.night(st, dfs, D, NOW, _act())     # Nader looks first (engine/council.py)
        team.shady_reviews(st, dfs, lv, D, NOW, _act())
        assert p["status"] == want and p["challenge"]["ok"] is True
        v = team.last_msg(st, "verdict", "k1")
        assert v["reply_to"] == team.last_msg(st, "send", "k1")["id"]
        if lv == 3:
            assert team.last_msg(st, "approve", "k1")["reply_to"] == v["id"]


def test_dispute_settled_by_the_forward_record_and_scored():
    st = {"pipeline": [_p(status="مختلفين عليها", check={"ok": True, "t": 6.0, "need": 3.0, "checks": []},
                          challenge={"ok": False, "checks": [{"key": "spread", "ok": False, "ar": "في 5 أسهم بس"}]})]}
    team.say(st, team.SHADY, "challenge", "مش مقتنع", NOW, to=team.SHADIA, ref="k1")
    team.shadia_replies(st, 3, D, NOW)
    p = st["pipeline"][0]
    assert p["status"] == "متابعة" and p["disputed"] and team.last_msg(st, "dispute", "k1")["reply_to"]
    pos = [{"idea_key": "k1", "status": "win", "ret": 1.0} for _ in range(team.RETIRE_N)]
    team.learn_live(st, pos, D, NOW)
    assert p["dispute_winner"] == team.SHADIA and st["team"]["score"][team.SHADIA] == 1
    assert st["team"]["disputes"][0]["winner"] == team.SHADIA and team.last_msg(st, "settled", "k1")
    team.learn_live(st, pos, D, NOW)
    assert st["team"]["score"][team.SHADIA] == 1                                       # scored once


def test_she_accepts_a_challenge_she_cannot_answer():
    st = {"pipeline": [_p(status="مختلفين عليها", check={"ok": True, "t": 3.4, "need": 3.0, "checks": []},
                          challenge={"ok": False, "checks": [{"key": "net", "ok": False, "ar": "بعد العمولات بالسالب"}]})]}
    team.shadia_replies(st, 3, D, NOW)
    p = st["pipeline"][0]
    assert p["status"] == "مش ثابتة" and p["killed_by"] == team.SHADY and team.last_msg(st, "accept", "k1")
    assert any(x["src"] == "challenge" for x in st["team"]["lessons"])
    team.shady_reviews(st, {}, 3, D, NOW, _act())                                     # he doesn't "answer" his own kill
    assert not p.get("answered")


def test_he_appeals_once_on_the_failed_check_and_the_bar_counts_it():
    st = {"shadia": {"tests_total": 10}, "pipeline": [_p(status="مش ثابتة", check={"ok": False, "checks": [
        {"key": "t", "ok": True, "ar": "x"}, {"key": "costs", "ok": False, "ar": "بعد العمولات -0.2%"}]})]}
    team.say(st, team.SHADIA, "verdict", "ماثبتتش", NOW, to=team.SHADY, ref="k1")
    team.shady_reviews(st, {}, 3, D, NOW, _act())
    ap = st["pipeline"][-1]
    assert ap["found_by"] == "شادي (طعن)" and ap["horizon"] == 10 and ap["appeal_of"] == "k1" and ap["status"] == "جديدة"
    assert st["shadia"]["tests_total"] == 11 and team.last_msg(st, "appeal")["reply_to"]
    ap.update(status="مش ثابتة", check={"ok": False, "checks": [{"key": "halves", "ok": False, "ar": "x"}]})
    team.say(st, team.SHADIA, "verdict", "تاني لأ", NOW, to=team.SHADY, ref=ap["key"])
    n = len(st["pipeline"])
    team.shady_reviews(st, {}, 3, D, NOW, _act())
    assert len(st["pipeline"]) == n and team.last_msg(st, "accept", ap["key"])     # no appeal of an appeal


def test_old_kills_from_before_the_team_get_no_reply():
    st = {"pipeline": [_p(status="مش ثابتة", check={"ok": False, "checks": [{"key": "costs", "ok": False, "ar": "x"}]})]}
    team.shady_reviews(st, {}, 3, D, NOW, _act())
    assert len(st["pipeline"]) == 1 and not st["team"]["room"]


# ---------- learning from what really happened ----------
def test_a_followed_idea_that_loses_forward_is_retired_and_questioned():
    st = {"pipeline": [_p(status="متابعة", check={"ok": True, "checks": []})], "curiosity": []}
    pos = [{"idea_key": "k1", "status": "loss", "ret": -1.0 - 0.1 * k} for k in range(team.RETIRE_N)]
    pos += [{"idea_key": "other", "status": "win", "ret": 5}, {"idea_key": "k1", "status": "pending"}]
    team.learn_live(st, pos, D, NOW)
    p = st["pipeline"][0]
    assert p["status"] == "اتسحبت" and p["live"]["n"] == team.RETIRE_N and p["live"]["avg"] < 0
    assert st["curiosity"][0]["from"] == team.SHADIA and team.last_msg(st, "retire", "k1")
    assert shadia.idea_signals(st["pipeline"], _market()) == []                      # no longer followed
    b = {x["f"]: x for x in team.beliefs(st)}
    assert "lower_wick" in b and "خسرت" in b["lower_wick"]["text"]


def test_a_proven_idea_becomes_a_proposal_never_a_rule():
    st = {"pipeline": [_p(status="متابعة", check={"ok": True, "checks": []})]}
    rng = np.random.default_rng(0)
    pos = [{"idea_key": "k1", "status": "win", "ret": float(x)} for x in rng.normal(1.2, 1.0, team.PROPOSE_N)]
    team.learn_live(st, pos, D, NOW)
    pr = st["team"]["proposals"]
    assert len(pr) == 1 and pr[0]["status"] == "مستنية مراجعة" and "champion" in pr[0]["next"]
    assert st["pipeline"][0]["status"] == "متابعة"                                    # nothing applied by itself
    team.learn_live(st, pos, D, NOW)
    assert len(st["team"]["proposals"]) == 1


def test_her_poor_forward_precision_raises_her_own_bar():
    pipe = [_p(key=f"k{i}", status="متابعة", check={"ok": True, "checks": []}) for i in range(3)]
    st = {"pipeline": pipe}
    pos = [{"idea_key": f"k{i}", "status": "loss" if i else "win", "ret": (-0.5 if i else 1.0) + 0.01 * j}
           for i in range(3) for j in range(team.RETIRE_N)]
    team.learn_live(st, pos, D, NOW)
    assert st["team"]["precision"] == {"judged": 3, "good": 1, "pct": 33}
    assert team.cfg(st, "bar_bonus") == 0.25 and st["team"]["config"]["changes"][0]["by"] == team.SHADIA


def test_his_calibration_learns_and_holds_back_ideas_that_keep_dying():
    st = {}
    p0 = team.predict(st, 2.5)
    for k in range(8):
        p = _p(key=f"k{k}", first={"n": 300, "t": 2.5, "diff_pct": 0.5})
        team.on_sent(st, p, D, NOW)
        team.on_verdict(st, p, {"ok": False, "checks": [{"key": "t", "ok": False, "ar": "ضعيفة"}]}, D, NOW)
    assert team.predict(st, 2.5) < p0 and team.brier(st) is not None
    team.self_tune(st, D, NOW)
    assert team.cfg(st, "send_min_t") == 3.0
    sent = [team.should_send(st, {"t": 2.5, "when": WICK["when"]})[0] for _ in range(team.EXPLORE_EVERY)]
    assert sent.count(True) == 1                                                       # one in five still goes, to keep learning
    assert team.should_send(st, {"t": 4.0, "when": [{"f": "rsi", "op": "<", "v": 30}]}) == (True, None)


def test_reviews_become_lessons_and_reach_his_next_drafts():
    from engine import employee_life
    st = {"drafts": [{"id": "2026-12-10-1", "idea": "زيادة رأس المال", "status": "pending"}]}
    rv = {"reviews": {"2026-12-10-1": {"status": "rejected", "note": "مش مبنية على دليل", "date": D}}}
    team.read_reviews(st, rv, D, NOW, _act())
    assert st["drafts"][0]["status"] == "rejected" and team.last_msg(st, "review")["from"] == team.REVIEWER
    assert team.last_msg(st, "ack")["reply_to"] == team.last_msg(st, "review")["id"]
    assert "مش مبنية على دليل" in employee_life._review_notes(st)
    n = len(st["team"]["room"])
    team.read_reviews(st, rv, D, NOW, _act())
    assert len(st["team"]["room"]) == n                                               # read once


def test_ideas_book_keeps_which_idea_each_trade_belongs_to():
    pipe = [{"key": "range_pct>0|5", "status": "متابعة", "title": "a", "when": [{"f": "range_pct", "op": ">", "v": 0}], "horizon": 5}]
    rows = shadia.idea_signals(pipe, _market(n=300))
    assert rows and rows[0]["idea_key"] == "range_pct>0|5"
    j = {}
    journal.record_shadow(j, rows, D, book_name="ideas")
    assert j["ideas"]["positions"][0]["idea_key"] == "range_pct>0|5" and j["ideas"]["positions"][0]["idea"] == "a"


# ---------- the rhythm and the whole day ----------
def test_goal_people_and_rituals_from_numbers():
    st = {"pipeline": [_p(status="متابعة", check={"ok": True, "checks": [{"key": "t", "ok": True, "ar": ""}]})],
          "handoff": {"date": D, "did": ["a"], "stable": ["a"], "killed": []}, "curiosity": [{"q": "سؤال"}]}
    sig = {"journal": {"live_test": {"n": 25, "target_n": 100}}}
    assert team.standup(st, sig, D, NOW) and team.standup(st, sig, D, NOW) is None      # once a day
    assert "25" in team.last_msg(st, "standup")["text"] and team.last_msg(st, "standup")["text"].startswith("أهلًا")   # 22:00 in Cairo
    st2 = {}
    team.standup(st2, sig, D, "2026-12-11T07:30:00+00:00")
    assert team.last_msg(st2, "standup")["text"].startswith("صباح الخير")
    g = team.goal(st, sig)
    assert 0 < g["pct"] < 100 and len(g["steps"]) == 6
    assert g["steps"][2]["pct"] == 0                 # an idea passed by the old checks (no `ref`: 2) is not evidence
    st["pipeline"][0]["check"]["ref"] = 2
    st["labs"] = {"faults": {"good": 5, "of": 10}, "live": {"days": 5, "need": 20}}
    g = team.goal(st, sig)
    assert [x["pct"] for x in g["steps"][:3]] == [50, 25, 100]
    assert team.retro(st, D, NOW) and team.retro(st, "2026-12-14", NOW) is None and team.retro(st, "2026-12-18", NOW)
    pp = team.people(st)
    assert pp[team.SHADY]["role"] == "المستكشف" and pp[team.SHADIA]["role"] == "المدققة"


def test_a_real_day_and_night_through_the_employee_rounds(tmp_path):
    from zoneinfo import ZoneInfo
    from engine import employee_life
    z = ZoneInfo("Africa/Cairo")
    st0 = {"xp": 900, "counts": {}, "experiments": [], "notebook": [], "reviews": [], "whatif": [],
           "pipeline": [_p(key="lower_wick>60|5")], "shift": {"date": "2026-12-11", "last_round": "2026-12-11T19:40:00+00:00"}}
    (tmp_path / "employee.json").write_text(json.dumps(st0, ensure_ascii=False))
    dfs = _market(edge=0.5, seed=4, n=1300)
    night = employee_life.night_round(str(tmp_path), dfs, now=dt.datetime(2026, 12, 11, 23, 30, tzinfo=z), sig={}, ideas=[])
    kinds = [m["kind"] for m in night["team"]["room"]]
    assert "evening" in kinds and "verdict" in kinds and night["pipeline"][0]["status"] == "ثابتة"
    day = employee_life.work_round(str(tmp_path), {"live_test": {"n": 3}}, dfs, now=dt.datetime(2026, 12, 12, 10, 5, tzinfo=z),
                                   key="", reviews={}, ideas=[])
    kinds = [m["kind"] for m in day["team"]["room"]]
    assert "standup" in kinds and day["pipeline"][0]["status"] == "متابعة" and day["team"]["goal"]["pct"] > 0
    assert set(day["team"]["config"]["values"]) == set(team.SETTINGS)
    json.loads((tmp_path / "employee.json").read_text())


def test_team_writes_no_message_with_a_model_and_touches_no_rules_or_money():
    import ast
    tree = ast.parse(open("engine/team.py", encoding="utf-8").read())
    mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {f"{n.module or ''}:{a.name}" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert mods <= {"datetime", "math", "numpy", "zoneinfo:ZoneInfo", ":shadia", ":evolution", ":shady_mind", ":understand", ":council", ":designer", ":inventor", ":projects", ":company", ":minds", ":referee"}, mods   # no model, no journal, no rules


# ---------- understanding (engine/understand.py): when, how strongly and how fast an idea works ----------
def _regime_market(n_stocks=14, n=1000, seed=3, flip=600, dose=False):
    """A common up-trend for `flip` days then a down-trend; the lower-wick edge is planted only while rising."""
    r = np.random.default_rng(seed)
    out = {}
    for k in range(n_stocks):
        drift = np.where(np.arange(n) < flip, 0.0015, -0.0015)
        o, c = np.full(n, 0.0), np.full(n, 100.0)
        for i in range(1, n):
            o[i] = c[i - 1] * (1 + r.normal(0, 0.003))
            c[i] = o[i] * (1 + drift[i] + r.normal(0, 0.012))
        h = np.maximum(o, c) * (1 + abs(r.normal(0, 0.003, n)))
        lo = np.minimum(o, c) * (1 - abs(r.normal(0, 0.003, n)))
        wick = r.random(n) < 0.08
        depth = r.uniform(0.02, 0.06, n)
        lo[wick] = np.minimum(o, c)[wick] * (1 - depth[wick])
        for i in np.where(wick)[0]:
            if 250 < i < flip - 6:
                e = 0.02 * (depth[i] / 0.04 if dose else 1)
                for a in (o, c, h, lo):   # the whole candle moves, so no fake wick appears on the bumped days
                    a[i + 2:] *= np.r_[1 + e * np.arange(1, 6) / 5, np.full(n - i - 7, 1 + e)]
        out[f"R{k}.CA"] = pd.DataFrame({"open": o, "high": np.maximum(h, np.maximum(o, c)), "low": np.minimum(lo, np.minimum(o, c)),
                                       "close": c, "volume": 1e6}, index=pd.bdate_range("2020-01-01", periods=n))
    return out


def test_understanding_finds_the_market_it_works_in_and_explains_it():
    from engine import understand
    dfs = _regime_market()
    u = understand.understand(WICK, dfs)
    assert u and u["only"] == "up", u
    assert u["market"]["up"]["diff"] > 0 >= u["market"]["down"]["diff"]
    assert [x["h"] for x in u["timing"]] == [1, 3, 5, 10] and u["first_h"] in (1, 3, 5)
    assert u["ar"] and "طالع" in u["ar"][0] and all("nan" not in s for s in u["ar"])
    mk = understand.market_now(dfs)
    assert mk and mk["up"] is False and mk["ar"] == "نازل"     # the run ends in the down-trend


def test_a_stronger_signal_doing_more_is_seen():
    from engine import understand
    u = understand.understand(WICK, _regime_market(dose=True, seed=5))
    assert u["dose"] and u["dose"]["rises"] is True and "أقوى" in " ".join(u["ar"])


def test_noise_has_no_market_preference():
    from engine import understand
    u = understand.understand(WICK, _market(n=900, seed=4))
    assert u is None or u["only"] is None


def test_team_understands_cleared_ideas_and_the_gate_opens_only_at_level_4():
    dfs = _regime_market()
    st = {"pipeline": [_p("k1", "متابعة", check={"ok": True, "checks": []})]}
    assert team.understand_ideas(st, dfs, 2, D, NOW) == 0 and "understanding" not in st["pipeline"][0]   # locked below 3
    assert team.understand_ideas(st, dfs, 3, D, NOW, compute=False) == 0 and st["team"]["market"]["ar"] == "نازل"   # his day: market only
    assert team.understand_ideas(st, dfs, 3, D, NOW) == 1
    u = st["pipeline"][0]["understanding"]
    assert u["only"] == "up" and u["gate"] is False and st["team"]["market"]["ar"] == "نازل"
    assert team.last_msg(st, "understand")["text"].startswith("فهمت فكرة")
    always = dict(st["pipeline"][0], when=[{"f": "rsi", "op": ">", "v": -1}])   # a condition every stock meets today
    assert shadia.idea_signals([always], dfs)                    # not gated at level 3: booked
    team.understand_ideas(st, dfs, 4, D, NOW)                    # same understanding, his level opens the gate
    assert st["pipeline"][0]["understanding"]["gate"] is True and "قفل جديد" in team.last_msg(st, "understand")["text"]
    always = dict(st["pipeline"][0], when=[{"f": "rsi", "op": ">", "v": -1}])
    assert shadia.idea_signals([always], dfs) == []              # the market is falling: the up-only idea is not booked
    assert team.understand_ideas(st, dfs, 4, D, NOW) == 0        # fresh: not redone every round
    assert any("بس" in x["text"] for x in st["team"]["lessons"])


def test_an_odd_dose_makes_her_ask_and_him_study_it():
    st = {"pipeline": [_p("k1", "ثابتة", check={"ok": True, "checks": []})]}
    from engine import understand
    real = understand.understand
    def fake(idea, dfs):
        u = real(idea, dfs)
        u["dose"] = {"strong": {"n": 50, "diff": 0.1, "t": 1}, "weak": {"n": 50, "diff": 0.9, "t": 3}, "cut": 12.5, "f": "lower_wick", "rises": False, "odd": True}
        return u
    import engine.understand as U
    U.understand, old = fake, U.understand
    try:
        team.understand_ideas(st, _regime_market(), 3, D, NOW)
    finally:
        U.understand = old
    q = team.last_msg(st, "question", who=team.SHADIA)
    assert q and q["reply_to"] == team.last_msg(st, "understand")["id"]
    assert st["curiosity"][0]["from"] == team.SHADIA and "الأضعف" in st["curiosity"][0]["q"]


def test_his_study_builds_on_the_team_memory(monkeypatch):
    from engine import shady_mind as sm
    st = {"pipeline": [_p("k1", "متابعة", check={"ok": True, "checks": []}, understanding={"ar": ["بتشتغل لما السوق طالع بس"]})],
          "curiosity": [{"q": "سؤال عن RSI في البورصة", "why": "x", "from": "فضوله"}]}
    team.lesson(st, team.SHADIA, "أفكار الحجم بتسقط", D, "x")
    seen = {}
    monkeypatch.setattr(sm, "research", lambda key, q, **k: (seen.update(k), ('{"summary":"م","points":[]}', [], "gemini"))[1])
    monkeypatch.setattr(sm, "inbox", lambda *a, **k: [])
    sm.study(st, "KEY", {}, _act(), D, max_topics=1)
    assert "أفكار الحجم بتسقط" in seen["team_note"] and "طالع بس" in seen["team_note"]


def test_her_load_ceiling_rises_with_the_level():
    st = {"pipeline": [_p(f"k{i}") for i in range(9)]}
    for d in range(30):
        team.workload(st, (dt.date(2026, 1, 1) + dt.timedelta(days=8 * d)).isoformat(), NOW, level_n=4)
    assert team.cfg(st, "checks_per_round") == 4
    for d in range(30, 60):
        team.workload(st, (dt.date(2026, 1, 1) + dt.timedelta(days=8 * d)).isoformat(), NOW, level_n=5)
    assert team.cfg(st, "checks_per_round") == 6
    assert [c["open"] for c in shadia.caps(4)] == [True, True, True, True, False]


def test_titles_in_the_room_are_cut_at_a_word():
    t = team._short("جسم الشمعة (الإغلاق - الافتتاح) % من الافتتاح أكبر من 1.59 و الرسي أقل من 30 ويمسك 5 يوم", 62)
    assert t.endswith("…") and not t[:-1].rstrip().endswith(" و")
    assert team._short("قصير") == "قصير"

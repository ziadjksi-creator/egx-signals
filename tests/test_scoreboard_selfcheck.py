"""The team scoreboard (engine/scoreboard.py) and the repo self-check (tools/selfcheck.py)."""
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import selfcheck  # noqa: E402

from engine import scoreboard  # noqa: E402


def _sig(closed=0, avg=None, bench=1.0, lt_n=0):
    return {"journal": {"signals": {"closed": closed, "avg_gross_pct": avg, "open": 5, "bench": {"avg_gross_pct": bench}},
                        "ideas": {"closed": 0, "open": 7},
                        "live_test": {"n": lt_n, "early_n": 30, "avg_net_pct": None, "backtest": {"avg_net_pct": 1.1}}}}


def test_small_samples_are_never_judged():
    b = scoreboard.build(_sig(closed=5, avg=9.0), {"team": {"calib": {"brier": [0.1] * 10}}}, {"live": {"days": 3, "hit_pct": 40}}, {})
    R = {r["key"]: r for r in b["rows"]}
    assert R["committee"]["status"] == "early" and "بدري" in R["committee"]["verdict_ar"]   # 9% avg on 5 trades: no verdict
    assert R["shady"]["status"] == "early" and R["jumpcast"]["status"] == "early"
    assert R["desk"]["status"] == "none" and R["ideas"]["status"] == "none"
    assert "بدري" in b["head_ar"] and "ما بتغيّرش" in b["note_ar"]


def test_verdict_after_enough_and_lower_is_better_for_brier():
    b = scoreboard.build(_sig(closed=40, avg=0.5, bench=1.0), {"team": {"calib": {"brier": [0.2] * 30}}},
                         {"live": {"days": 25, "hit_pct": 10.0, "expected_pct": 15.0}}, {"summary": {"picks": {"days": 31, "avg_excess_pct": 0.3}}})
    R = {r["key"]: r for r in b["rows"]}
    assert R["committee"]["status"] == "behind"           # 0.5% < 1.0% for any stock
    assert R["shady"]["status"] == "ahead"                # Brier 0.2 beats 0.25
    assert R["jumpcast"]["status"] == "behind" and R["desk"]["status"] == "ahead"
    assert "مش مثبت" in R["desk"]["verdict_ar"]            # even "ahead" never claims a proven edge


def test_scoreboard_on_the_real_records_is_strict_json():
    b = scoreboard.build(*(json.load(open(os.path.join(ROOT, "docs", n))) if os.path.exists(os.path.join(ROOT, "docs", n)) else None
                           for n in ("signals.json", "employee.json", "jumpcast.json", "desk.json")))
    json.loads(json.dumps(b), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    assert {r["key"] for r in b["rows"]} == {"shady", "committee", "ideas", "desk", "jumpcast", "nextday", "gate", "system"}


def test_page_shows_the_scoreboard_and_the_booked_list():
    html = open(os.path.join(ROOT, "docs", "index.html"), encoding="utf-8").read()
    assert 'id="sboard"' in html and "getJSON('scoreboard.json')" in html and "سجل الفريق" in html
    assert "t.booked" in html and "فرص النهارده مقفولة" in html


def test_selfcheck_passes_on_the_repo():
    rep = selfcheck.run(ROOT)
    assert rep.errors == [], rep.errors


def _card(**k):
    d = {"symbol": "X.CA", "entry": 10.0, "stop": 9.5, "target": 10.6, "risk_pct": 5.0, "gain_pct": 6.0, "action": "راقب"}
    d.update(k)
    return d


def test_selfcheck_catches_the_numbers_that_must_never_happen():
    rep = selfcheck.Report()
    selfcheck.check_cards({"agents": {"executive": {"gate_closed": True, "decisions": [
        _card(), _card(symbol="A.CA", stop=10.2), _card(symbol="B.CA", gain_pct=9.0), _card(symbol="C.CA", action="ادخل"),
        _card(symbol="D.CA", hist_win_rate=120)]}}}, rep)
    bad = " ".join(x["msg"] for x in rep.errors)
    assert "X.CA" not in bad and all(s in bad for s in ("A.CA", "B.CA", "C.CA", "D.CA"))
    rep = selfcheck.Report()
    selfcheck.check_journal({"positions": [], "signals": {"positions": [
        {"id": 1, "symbol": "Q.CA", "status": "open", "stop_price": 9, "entry_price": 10, "target_price": 11},
        {"id": 2, "symbol": "Q.CA", "status": "pending", "stop_ref": 9, "entry_ref": 10, "target_ref": 11},
        {"id": 3, "symbol": "R.CA", "status": "win", "stop_price": 9, "entry_price": 10, "target_price": 11, "exit_date": "2026-12-11"}]}},
        rep, is_trading_day=lambda d: d != "2026-12-11")
    msgs = [x["msg"] for x in rep.errors]
    assert any("open twice" in m for m in msgs) and any("not a trading day" in m for m in msgs)
    rep = selfcheck.Report()
    selfcheck.check_jumpcast({"tonight": {"date": "d", "picks": [{"s": "A", "chance_pct": 99}]}, "days": [{"date": "d", "picks": [{"s": "B"}]}]},
                             {"calibration": [{"hit_pct": 2.8}, {"hit_pct": 23.5}]}, rep)
    assert len(rep.errors) == 2   # chance outside the table, and a shown list that isn't the judged one


def test_selfcheck_catches_version_conflicts_and_bad_json(tmp_path):
    os.makedirs(tmp_path / "docs")
    shutil.copy(os.path.join(ROOT, "VERSION"), tmp_path / "VERSION")
    (tmp_path / "docs" / "index.html").write_text("const UI_VERSION='0.0.1';\nconst CHANGES=[[\"0.0.1\",\"a\"],[\"0.0.1\",\"b\"]];\n", encoding="utf-8")
    (tmp_path / "docs" / "x.json").write_text('{"a": NaN}', encoding="utf-8")
    (tmp_path / "docs" / "k.json").write_text('{"k": "AIza' + "x" * 35 + '"}', encoding="utf-8")
    rep = selfcheck.Report()
    selfcheck.check_versions(str(tmp_path), rep)
    selfcheck.check_json(str(tmp_path), rep)
    selfcheck.check_secrets(str(tmp_path), rep)
    areas = [x["area"] for x in rep.errors]
    assert areas.count("version") == 3 and "json" in areas and "secret" in areas


def test_the_team_file_has_no_size_budget(tmp_path):
    os.makedirs(tmp_path / "docs")
    (tmp_path / "docs" / "employee.json").write_text('{"a": "' + "x" * 2_100_000 + '"}', encoding="utf-8")
    (tmp_path / "docs" / "other.json").write_text('{"a": "' + "x" * 2_100_000 + '"}', encoding="utf-8")
    rep = selfcheck.Report()
    selfcheck.check_json(str(tmp_path), rep)
    assert [x["msg"].split()[0] for x in rep.errors] == ["docs/other.json"]


def _wi(status, ret=None, unreal=None):
    w = {"id": "x", "symbol": "AAA.CA", "status": status}
    if ret is not None:
        w["ret"] = ret
    if unreal is not None:
        w["unrealized_pct"] = unreal
    return w


def test_gate_row_scores_the_blocked_setups_lower_is_better():
    # 2.0.3: the «don't enter» voice gets its own record from Shady's paper follow-up of what it blocked
    few = {"whatif": [_wi("loss", -3.0), _wi("open", unreal=1.5), _wi("pending")]}
    R = {r["key"]: r for r in scoreboard.build(_sig(), few, {}, {})["rows"]}
    g = R["gate"]
    assert g["n"] == 1 and g["status"] == "early" and g["pending"] == 2 and g["better"] == "lower"
    assert "+1.50%" in g["now_ar"] and "مش محسوبة" in g["now_ar"]       # open trades shown, never counted
    many = {"whatif": [_wi("loss", -2.0)] * 20 + [_wi("win", 1.0)] * 10}
    g = {r["key"]: r for r in scoreboard.build(_sig(), many, {}, {})["rows"]}["gate"]
    assert g["n"] == 30 and g["value"] == -1.0 and g["status"] == "ahead"   # blocked trades lost: the block was right
    bad = {"whatif": [_wi("win", 2.0)] * 30}
    g = {r["key"]: r for r in scoreboard.build(_sig(), bad, {}, {})["rows"]}["gate"]
    assert g["status"] == "behind" and "مش أحسن" in g["verdict_ar"]
    assert "now_ar" not in g and json.dumps(g)                               # nothing open: no extra line


def test_gate_row_survives_odd_records():
    odd = {"whatif": [None, "x", {"status": "win", "ret": None}, {"status": "skipped"}]}
    g = {r["key"]: r for r in scoreboard.build(_sig(), odd, {}, {})["rows"]}["gate"]
    assert g["n"] == 0 and g["status"] == "none"


def test_page_look_pass_203():
    html = open(os.path.join(ROOT, "docs", "index.html"), encoding="utf-8").read()
    assert "function arN(" in html and "r.now_ar" in html
    assert "ساعة`" not in html.split("function ageTxt")[1].split("\n")[0]      # no more «4 ساعة»
    assert ".dzx::after" in html and "main details>summary{padding-block:8px}" in html
    assert 'class="ltr nw"' in html                                          # ▲n ▼n never split across lines

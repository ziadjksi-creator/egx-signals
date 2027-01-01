"""2.99.7: توقع بكرة joins the team's scoreboard (engine/scoreboard.py), and the page says dates the friendly way.

The row counts judged DAYS against the same 20-day bar as تنبؤ, compares the share of the top ten that really beat the
market with what the model itself said, never judges before the bar, and warns early only when the record so far
would happen by luck rarely. Information only: nothing here changes a list, a rule or a trade."""
import json
import os
import re
import subprocess

from engine import scoreboard

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _nd(days, hits_per_day, said=56.0, pending=1):
    d = [{"date": f"2026-12-{i + 1:02d}", "done": True, "n": 140, "top_hits": hits_per_day, "said_top": said} for i in range(days)]
    d += [{"date": "2026-12-31", "p": {}} for _ in range(pending)]
    n = days * 10
    return {"days": d, "live": {"days": days, "top_picks": n, "top_hits": days * hits_per_day,
                                "top_hit_pct": round(hits_per_day * 10.0, 1) if days else None, "said_pct": said if days else None}}


def _row(nd):
    return {r["key"]: r for r in scoreboard.build({}, {}, {}, {}, nd=nd)["rows"]}["nextday"]


def test_nextday_row_is_early_under_20_days_and_counts_pending():
    r = _row(_nd(14, 6))
    assert r["status"] == "early" and r["n"] == 14 and r["need"] == 20 and r["pending"] == 1
    assert r["value"] == 60.0 and r["base"] == 56.0
    assert "84 من 140" in r["picks_ar"] and "14 ليلة" in r["picks_ar"]


def test_nextday_row_judged_only_after_the_bar_and_never_claims_proof():
    ahead = _row(_nd(25, 6))
    assert ahead["status"] == "ahead" and "مش مثبت" in ahead["verdict_ar"]
    behind = _row(_nd(25, 5))
    assert behind["status"] == "behind"


def test_nextday_early_warning_only_when_luck_rarely_explains_it():
    assert "warn_ar" not in _row(_nd(14, 6))            # ahead of what it said: no warning
    low = _row(_nd(14, 3, said=60.0))                   # 42 of 140 where it said 60%: very unlikely by luck
    assert low["warn_ar"].startswith("⚠️ إنذار مبكر") and low["luck_pct"] < 5


def test_nextday_row_survives_a_missing_or_empty_file():
    for nd in (None, {}, {"live": {}}, {"days": [None, "x"], "live": {"days": 0}}):
        r = _row(nd)
        assert r["status"] == "none" and r["n"] == 0


def test_real_board_has_the_nextday_row_and_the_page_shows_its_sample():
    b = json.load(open(os.path.join(ROOT, "docs", "scoreboard.json"), encoding="utf-8"))
    nd = json.load(open(os.path.join(ROOT, "docs", "nextday.json"), encoding="utf-8"))
    r = {x["key"]: x for x in b["rows"]}.get("nextday")
    assert r is not None
    assert r["n"] == nd["live"]["days"] and r["value"] == nd["live"]["top_hit_pct"] and r["base"] == nd["live"]["said_pct"]
    html = open(os.path.join(ROOT, "docs", "index.html"), encoding="utf-8").read()
    assert "r.picks_ar" in html and "العينة بالليالي مش بالأسهم" in html
    src = open(os.path.join(ROOT, "run.py"), encoding="utf-8").read()
    assert 'nd=_load(os.path.join(out_dir, "nextday.json"))' in src


def test_page_dates_are_said_the_friendly_way():
    html = open(os.path.join(ROOT, "docs", "index.html"), encoding="utf-8").read()
    fn = re.search(r"function dShort\(d\)\{.*\}\n", html).group(0)
    js = fn + ("const y=new Date().getFullYear();console.log(JSON.stringify([dShort(y+'-01-03'),dShort('2020-12-31'),"
               "dShort('2020-12-31T20:32:05Z'),dShort(''),dShort(null),dShort('abc'),dShort(y+'-03-05 (x)')]))")
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert out[0] == "3 يناير" and out[1] == "31 ديسمبر 2020" and out[2] == "31 ديسمبر 2020"
    assert out[3] == "" and out[4] == "" and out[5] == "abc" and out[6] == "5 مارس (x)"
    for site in ("قرار إقفال ${dShort(DATA.decision_date||'')}", "'من '+dShort(EMP.born||'')", "💬 شادي • ${esc(dShort(m.date))}",
                 "ونموذج الليلة متدرب لحد ${esc(dShort(S.trained_until||''))}"):
        assert site in html


def test_shady_round_keeps_the_what_changed_note(tmp_path):
    """shady_round.py rebuilds the board every half hour with scoreboard.write(); the evening's daychange note stays."""
    note = {"since": "2026-12-30", "cur": {"date": "2026-12-31"}, "lines": ["x"], "note_ar": "y"}
    (tmp_path / "scoreboard.json").write_text(json.dumps({"rows": [], "daychange": note}), encoding="utf-8")
    b = scoreboard.write(str(tmp_path))
    assert b["daychange"] == note
    assert json.loads((tmp_path / "scoreboard.json").read_text(encoding="utf-8"))["daychange"] == note
    (tmp_path / "scoreboard.json").write_text("not json", encoding="utf-8")
    assert "daychange" not in scoreboard.write(str(tmp_path))

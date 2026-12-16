"""2.21.0: the owner's daily lists are watched by the self-check, تنبؤ grades its own luck, and the page's
"data still missing" note no longer sits above a list already booked on the whole market."""
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import selfcheck  # noqa: E402

from engine import jumpcast, scoreboard  # noqa: E402
from engine.calendar_egx import Calendar  # noqa: E402

TD = Calendar().is_trading_day
UTC = dt.timezone.utc


def _files(night, jdays=None, ndays=None):
    return {"jumpcast": {"tonight": {"date": night}, "days": jdays or []},
            "forecast": {"tonight": {"date": night}},
            "nextday": {"tonight": {"date": night}, "days": ndays or []}}


def _msgs(files, now):
    rep = selfcheck.Report()
    selfcheck.check_daily(files, rep, now, TD)
    return [(x["level"], x["msg"]) for x in rep.items]


def test_last_session_follows_the_cairo_close_and_skips_the_weekend():
    # Wed 2026-12-16: before 15:00 Cairo the last finished session is Tuesday's, after it Wednesday's
    assert selfcheck.last_session(dt.datetime(2026, 12, 16, 5, 0, tzinfo=UTC), TD) == dt.date(2026, 12, 15)
    assert selfcheck.last_session(dt.datetime(2026, 12, 16, 14, 0, tzinfo=UTC), TD) == dt.date(2026, 12, 16)
    # Saturday: Thursday's session (Friday and Saturday are closed)
    assert selfcheck.last_session(dt.datetime(2026, 12, 19, 10, 0, tzinfo=UTC), TD) == dt.date(2026, 12, 17)
    assert selfcheck.sessions_after("2026-12-10", dt.date(2026, 12, 13), TD) == 1    # Thu -> Sun


def test_fresh_late_and_stale_nights():
    assert _msgs(_files("2026-12-15"), dt.datetime(2026, 12, 16, 5, 0, tzinfo=UTC)) == []
    late = _msgs(_files("2026-12-15"), dt.datetime(2026, 12, 16, 14, 0, tzinfo=UTC))
    assert len(late) == 3 and all(lv == "warn" for lv, _ in late)          # evening run may not have landed yet
    stale = _msgs(_files("2026-12-14"), dt.datetime(2026, 12, 16, 5, 0, tzinfo=UTC))   # Tuesday's night missing next morning
    assert len(stale) == 3 and all(lv == "error" and "behind" in m for lv, m in stale)
    old = _msgs(_files("2026-12-13"), dt.datetime(2026, 12, 15, 14, 0, tzinfo=UTC))   # two sessions behind: error at once
    assert len(old) == 3 and all(lv == "error" for lv, _ in old)


def test_judging_rules_twice_early_and_forgotten():
    now = dt.datetime(2026, 12, 16, 5, 0, tzinfo=UTC)                     # last finished: Tue 15th
    days = [{"date": "2026-12-10", "void": "test model", "picks": []},     # a void copy is allowed
            {"date": "2026-12-10", "done": True, "picks": []},
            {"date": "2026-12-13", "done": True, "picks": []},
            {"date": "2026-12-13", "done": True, "picks": []},             # booked twice
            {"date": "2026-12-15", "done": True, "picks": []}]             # judged before Wednesday's session
    m = _msgs(_files("2026-12-15", jdays=days, ndays=[{"date": "2026-12-09"}]), now)   # nextday 9th never judged
    assert ("error", "jumpcast: 2026-12-13 is booked 2 times") in m
    assert ("error", "jumpcast: 2026-12-15 was judged before its next session finished") in m
    assert any(lv == "error" and m_.startswith("nextday: 2026-12-09 is still not judged") for lv, m_ in m)
    assert not any("2026-12-10" in m_ for _, m_ in m)


def test_real_files_pass_at_the_time_they_were_written():
    jc = json.loads(Path(ROOT, "docs", "jumpcast.json").read_text(encoding="utf-8"))
    night = dt.date.fromisoformat(jc["tonight"]["date"])
    # the morning after the night they carry, nothing may be wrong with them
    nxt = Calendar().next_trading_day(night)
    now = dt.datetime(nxt.year, nxt.month, nxt.day, 6, 0, tzinfo=UTC)
    files = {n: json.loads(Path(ROOT, "docs", f"{n}.json").read_text(encoding="utf-8")) for n in selfcheck.DAILY}
    assert [x for x in _msgs(files, now) if x[0] == "error"] == []


def test_luck_is_an_exact_poisson_binomial():
    days = [{"done": True, "picks": [{"chance_pct": 50, "hit": False}, {"chance_pct": 50, "hit": False}]}]
    r = jumpcast.luck(days)
    assert r == {"exp_hits": 1.0, "luck_n": 2, "p_low_pct": 25.0, "p_high_pct": 100.0}
    days[0]["picks"][0]["hit"] = True
    assert jumpcast.luck(days)["p_low_pct"] == 75.0 and jumpcast.luck(days)["p_high_pct"] == 75.0
    assert jumpcast.luck([]) == {} and jumpcast.luck([{"picks": [{"chance_pct": None, "hit": True}]}]) == {}


def test_luck_rides_on_the_live_record_and_void_days_are_not_pending():
    st = {"days": [{"date": "2026-12-10", "void": "x", "picks": [{"s": "A.CA", "chance_pct": None}]},
                   {"date": "2026-12-13", "done": True, "hits": 0, "picks": [{"s": "B.CA", "chance_pct": 10.0, "hit": False}]}]}
    st = jumpcast.log(st, None, [], {})
    assert st["live"]["luck_n"] == 1 and st["live"]["p_low_pct"] == 90.0
    row = {r["key"]: r for r in scoreboard.build({}, {}, st, {})["rows"]}["jumpcast"]
    assert row["pending"] == 0                      # the void day is a record, not a day waiting to be judged


PAGE = Path(ROOT, "docs", "index.html").read_text(encoding="utf-8")


def _grab(start, end):
    i = PAGE.index(start)
    return PAGE[i:PAGE.index(end, i)]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_pool_note_and_luck_line_on_the_page():
    src = _grab("function poolNote(", "async function renderCast(){")
    js = "const L=x=>String(x),esc=x=>String(x);" + src + """
const full={date:'2026-12-15',pool:{n:170,of:170}},part={date:'2026-12-15',pool:{n:24,of:170}};
const pc={pool_check:{date:'2026-12-15',n:24,of:170,ok:false}},later={pool_check:{date:'2026-12-16',n:24,of:170,ok:false}};
console.log(JSON.stringify({
 same_full:poolNote(pc,full).includes('لسه ناقصة'), same_part:poolNote(pc,part).includes('لسه ناقصة'),
 later_full:poolNote(later,full).includes('لسه ناقصة'), none:poolNote(pc,null).includes('لسه ناقصة'),
 luck:castLuck({p_low_pct:22.6,p_high_pct:94.5,exp_hits:2.7,luck_n:24,hits:1}),
 bad:castLuck({p_low_pct:2,p_high_pct:99,exp_hits:9,luck_n:80,hits:2}), empty:castLuck({days:3})}))"""
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    r = json.loads(out.stdout)
    assert r["same_full"] is False                  # a complete list booked for that night: no false alarm
    assert r["same_part"] and r["later_full"] and r["none"]
    assert "22.6%" in r["luck"] and "حظ عادي" in r["luck"] and "2.7" in r["luck"]
    assert "بيبالغ" in r["bad"] and "مش إثبات" in r["bad"] and r["empty"] == ""

"""2.73.0: Shady's «لو كنت دخلت» book no longer drops rows that are still open (the old book[-80:] cut kept only the
quick target hits), closed rows that leave the book are still counted, the dropped rows come back once from
data/whatif_restore.json, and the self-check now watches the team's own paper books (whatif rows and the desk)."""
import datetime as dt
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from engine import employee_life as el
from engine import scoreboard

ROOT = Path(__file__).resolve().parent.parent
PAGE = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
sys.path.insert(0, str(ROOT / "tools"))
import selfcheck as sc  # noqa: E402


def _row(i, status, ret=None, day="2026-12-10"):
    w = {"id": f"{day}:S{i}.CA", "symbol": f"S{i}.CA", "signal_date": day, "status": status}
    if ret is not None:
        w["ret"] = ret
    return w


def test_trim_never_drops_open_rows_and_tallies_the_closed_ones():
    book = [_row(i, "open") for i in range(5)] + [_row(10, "win", 4.0), _row(11, "loss", -3.0), _row(12, "skipped")]
    book += [_row(20 + i, "pending", day="2026-12-27") for i in range(3)]
    st = {}
    out = el.trim_whatif(book, st, keep=6)
    assert sum(w["status"] == "open" for w in out) == 5 and sum(w["status"] == "pending" for w in out) == 3
    assert not any(w["status"] in ("win", "loss", "skipped") for w in out)   # only closed rows left the book
    a = st["whatif_archive"]
    assert (a["n"], a["win"], a["loss"], a["skipped"], a["pos"]) == (3, 1, 1, 1, 1) and a["sum_ret"] == 1.0
    assert a["first"] == a["last"] == "2026-12-10"
    small = [_row(1, "open")]
    assert el.trim_whatif(small, {}, keep=6) is small


def test_restore_puts_dropped_rows_back_once(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"rows": [_row(1, "open", day="2026-12-13"), _row(2, "loss", -2.0, day="2026-12-10")]}))
    book, st = [_row(1, "open", day="2026-12-13"), _row(3, "pending", day="2026-12-27")], {}
    assert el.restore_whatif(st, book, path=str(p)) == 1
    assert [w["id"] for w in book] == ["2026-12-10:S2.CA", "2026-12-13:S1.CA", "2026-12-27:S3.CA"]   # date order, no twin
    assert el.restore_whatif(st, book, path=str(p)) == 0 and len(book) == 3       # only once
    assert el.restore_whatif({}, [], path=str(tmp_path / "missing.json")) == 0


def test_restore_file_is_strict_json_with_unique_ids():
    rows = json.loads((ROOT / "data" / "whatif_restore.json").read_text(encoding="utf-8"))["rows"]
    ids = [r["id"] for r in rows]
    assert rows and len(ids) == len(set(ids))
    assert all(r["status"] in ("open", "pending", "win", "loss", "skipped") for r in rows)


def test_scoreboard_counts_rows_that_left_the_book():
    emp = {"whatif": [_row(1, "win", 2.0)], "whatif_archive": {"win": 20, "loss": 10, "pos": 20, "sum_ret": 28.0}}
    g = next(r for r in scoreboard.build({}, emp, {}, {})["rows"] if r["key"] == "gate")
    assert g["n"] == 31 and abs(g["value"] - 30.0 / 31) < 0.01


def test_selfcheck_whatif_and_desk_rules():
    td = lambda d: dt.date.fromisoformat(d).weekday() in (6, 0, 1, 2, 3)   # noqa: E731 - Sun..Thu
    rep = sc.Report()
    sc.check_whatif({"whatif": [
        {"id": "ok", "status": "win", "signal_date": "2026-12-21", "entry_date": "2026-12-22", "exit_date": "2026-12-23",
         "stop_price": 9, "entry_price": 10, "target_price": 11},
        {"id": "bad", "status": "open", "signal_date": "2026-12-22", "entry_date": "2026-12-22",
         "stop_price": 11, "entry_price": 10, "target_price": 12},
        {"id": "fri", "status": "loss", "signal_date": "2026-12-21", "entry_date": "2026-12-22", "exit_date": "2026-12-25",
         "stop_price": 9, "entry_price": 10, "target_price": 11}]}, rep, td)
    msgs = [x["msg"] for x in rep.items]
    assert not any(m.startswith("ok:") for m in msgs)
    assert any("bad: stop" in m for m in msgs) and any("bad: entered" in m for m in msgs)
    assert any("fri: exited on 2026-12-25" in m for m in msgs)
    rep = sc.Report()
    now = dt.datetime(2026, 12, 28, 3, tzinfo=dt.timezone.utc)
    sc.check_desk({"hold": 10, "days": [{"date": "2026-12-13", "done": True}, {"date": "2026-12-24", "done": True},
                                        {"date": "2026-12-26"}, {"date": "2026-11-01"}]}, rep, now, td)
    got = {(x["level"], x["msg"].split(":")[0]) for x in rep.items}
    assert ("error", "2026-12-24") in got and ("error", "2026-12-26") in got and ("warn", "2026-11-01") in got
    assert not any(m[1] == "2026-12-13" for m in got)


def test_live_files_pass_the_new_checks():
    from engine.calendar_egx import Calendar, load
    td = Calendar(load(str(ROOT / "docs"))).is_trading_day
    rep = sc.Report()
    sc.check_whatif(json.loads((ROOT / "docs" / "employee.json").read_text(encoding="utf-8")), rep, td)
    sc.check_whatif({"whatif": json.loads((ROOT / "data" / "whatif_restore.json").read_text(encoding="utf-8"))["rows"]}, rep, td)
    assert not rep.errors, rep.errors


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_page_tally_counts_the_archive_and_says_how_complete_it_is():
    i = PAGE.index("function wiTally(")
    src = PAGE[i:PAGE.index("/* 2.71.0 مراجعة اليوميات", i)]
    assert "function wiDone(" in src
    W = [_row(1, "win", 2.0), _row(2, "open"), _row(3, "open", day="2026-12-13"), _row(4, "pending")]
    js = ("const esc=s=>String(s),dayAr=d=>d;" + src +
          f"const W={json.dumps(W)};const a=wiTally(W,{{win:3,loss:1,pos:3,sum_ret:4}}),b=wiTally(W),c=wiTally([],null);"
          "console.log(JSON.stringify({a:{n:a.n,win:a.win,avg:a.avg,done:a.done,html:a.html},b:{n:b.n,done:b.done},c:c.n}))")
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    r = json.loads(out.stdout)
    assert r["a"]["n"] == 5 and r["a"]["win"] == 4 and r["a"]["avg"] == 1.2
    assert r["a"]["done"] == {"judged": 5, "entered": 7, "open": 2, "pct": 71, "oldest": "2026-12-10"}
    assert "السجل اكتمل 71%" in r["a"]["html"] and "لسه بدري" in r["a"]["html"]
    assert r["b"]["n"] == 1 and r["b"]["done"]["pct"] == 33 and r["c"] == 0

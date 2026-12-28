"""2.30.0: the team's new scoreboard of the committee's blocks — of the trades the system refused (employee.json whatif),
how many would have won or lost after cost, per block reason, with an honest "too early" under 20 judged trades.
Also: sector names in the market map and the stock list's sector filter show in Arabic (the value stays English)."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text(encoding="utf-8")


def _grab(start, end):
    i = PAGE.index(start)
    return PAGE[i:PAGE.index(end, i)]


def _run(rows):
    src = "const esc=s=>String(s),dayAr=d=>d;\n" + _grab("function wiTally(", "function xTally(")
    js = src + f"const r=wiTally({json.dumps(rows, ensure_ascii=False)});console.log(JSON.stringify(r));"
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_tally_counts_only_finished_trades_with_a_number():
    a = "السوق هابط"
    rows = [
        {"status": "loss", "ret": -9.0, "why_not": a}, {"status": "loss", "ret": -3.0, "why_not": a},
        {"status": "win", "ret": 6.0, "why_not": "سيولة ضعيفة"}, {"status": "open"}, {"status": "pending"},
        {"status": "skipped", "ret": 5.0}, {"status": "loss", "ret": None},
    ]
    r = _run(rows)
    assert r["n"] == 3 and r["win"] == 1 and r["run"] == 2
    assert r["avg"] == -2.0
    assert r["rows"][0]["why"] == a and r["rows"][0]["n"] == 2 and r["rows"][0]["win"] == 0
    assert "لسه بدري" in r["html"] and "مش بتغيّر قواعد التداول" in r["html"]
    assert "undefined" not in r["html"] and "NaN" not in r["html"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_tally_empty_and_real_file():
    assert _run([])["html"] == ""
    assert "لسه بيتتابعوا" in _run([{"status": "open"}])["html"]
    emp = json.loads((Path(__file__).resolve().parent.parent / "docs" / "employee.json").read_text(encoding="utf-8"))
    w = emp.get("whatif") or []
    r = _run(w)
    done = [x for x in w if x.get("status") in ("win", "loss") and isinstance(x.get("ret"), (int, float))]
    assert r["n"] == len(done)
    if done:
        assert r["win"] == sum(1 for x in done if x["ret"] > 0)
        assert abs(r["avg"] - round(sum(x["ret"] for x in done) / len(done), 2)) < 0.011


def test_tally_is_shown_and_sectors_are_arabic():
    assert "${wiTally(EMP.whatif,EMP.whatif_archive).html}" in PAGE
    assert "esc(SEC_AR[sec]||sec)" in _grab("function heatBox(", "</div></div>`}")
    assert "esc(SEC_AR[x]||x)" in PAGE and 'value="${esc(x)}"' in PAGE

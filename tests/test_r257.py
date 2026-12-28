"""2.57.0: (team) the "لو كنت دخلت" tally and Shady's own draft line say how many *different* stocks the refused
trades really are, because the same stock refused on three days is one bet, not three; (work environment)
tools/selfcheck.py also reads data/*.json: strict JSON, and a warning for a file big enough to bloat the git history."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from engine.employee_life import independent_note
from tools import selfcheck

ROOT = Path(__file__).resolve().parent.parent
PAGE = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")


def _grab(start, end):
    i = PAGE.index(start)
    return PAGE[i:PAGE.index(end, i)]


def _tally(rows):
    src = "const esc=s=>String(s),dayAr=d=>d;\n" + _grab("function wiTally(", "function xTally(")
    js = src + f"const r=wiTally({json.dumps(rows, ensure_ascii=False)});console.log(JSON.stringify(r));"
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def _row(sym, ret):
    return {"symbol": sym, "status": "win" if ret > 0 else "loss", "ret": ret, "why_not": "السوق هابط"}


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_page_names_the_real_number_of_different_stocks():
    r = _tally([_row("COSG.CA", 5), _row("COSG.CA", 6), _row("COSG.CA", 4), _row("KABO.CA", 3), _row("EGREF.CA", -9)])
    assert r["n"] == 5 and r["uniq"] == 3
    assert "3</b> أسهم مختلفة" in r["html"] and "COSG</span> اتكرر 3 مرات" in r["html"] and "مش مستقلة" in r["html"]
    two = _tally([_row("A.CA", 1), _row("A.CA", 2), _row("B.CA", -1)])
    assert "اتكرر مرتين" in two["html"]
    assert "undefined" not in r["html"] and "NaN" not in r["html"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_no_independence_line_when_every_stock_is_different():
    r = _tally([_row("A.CA", 1), _row("B.CA", -2), _row("C.CA", 3)])
    assert r["uniq"] == 3 and "مش مستقلة" not in r["html"]


def test_shady_draft_line_uses_the_same_honest_count():
    rows = [_row("COSG.CA", 5), _row("COSG.CA", 6), _row("KABO.CA", 3)]
    note = independent_note(rows)
    assert "2 سهم مختلف" in note and "COSG اتكرر مرتين" in note and "مش مستقلة" in note
    assert independent_note([_row("A.CA", 1), _row("B.CA", 2)]) == ""
    assert independent_note([]) == ""
    emp = json.loads((ROOT / "docs" / "employee.json").read_text(encoding="utf-8"))
    done = [w for w in emp.get("whatif") or [] if w.get("status") in ("win", "loss")]
    syms = [w["symbol"] for w in done]
    assert (independent_note(done) == "") == (len(syms) == len(set(syms)))


def test_selfcheck_reads_data_json(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    (d / "ok.json").write_text('{"a": 1}', encoding="utf-8")
    (d / "bad.json").write_text('{"a": NaN}', encoding="utf-8")
    (d / "big.json").write_text(json.dumps({"x": "y" * 200}), encoding="utf-8")
    rep = selfcheck.Report()
    selfcheck.check_data_json(str(tmp_path), rep, warn_at=100)
    errs = [x["msg"] for x in rep.errors]
    warns = [x["msg"] for x in rep.items if x["level"] == "warn"]
    assert any("bad.json" in m for m in errs) and not any("ok.json" in m for m in errs)
    assert any("big.json" in m for m in warns)
    rep2 = selfcheck.Report()
    selfcheck.check_data_json(str(tmp_path / "missing"), rep2)
    assert rep2.items == []


def test_real_data_folder_is_strict_json():
    rep = selfcheck.Report()
    selfcheck.check_data_json(os.fspath(ROOT), rep)
    assert rep.errors == []

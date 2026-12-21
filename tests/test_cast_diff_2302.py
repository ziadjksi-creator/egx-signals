"""2.30.2: تنبؤ says what changed since the previous recorded list, and tallies repeat vs new names (information only);
plus two small-screen wrap fixes (next-day "(أي سهم X%)" and the readiness values column)."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text(encoding="utf-8")


def _grab(start, end):
    i = PAGE.index(start)
    return PAGE[i:PAGE.index(end, i)]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_cast_diff_new_kept_left_and_repeat_tally():
    src = "const esc=s=>String(s),tk=s=>String(s).replace('.CA',''),L=v=>String(v),dayAr=d=>d;\n" + _grab(
        "function castDiff(", "async function renderCast(")
    J = {
        "days": [
            {"date": "2026-12-09", "picks": [{"s": "Z.CA"}], "void": "bad model"},
            {"date": "2026-12-10", "done": True, "picks": [{"s": "A.CA", "hit": False}, {"s": "B.CA", "hit": True}]},
            {"date": "2026-12-13", "done": True, "picks": [{"s": "A.CA", "hit": True}, {"s": "C.CA", "hit": False}]},
            {"date": "2026-12-14", "picks": [{"s": "C.CA"}, {"s": "D.CA"}]},
        ],
        "tonight": {"date": "2026-12-14", "booked": ["C.CA", "D.CA"], "picks": [{"s": "X.CA"}]},
    }
    js = src + f"const J={json.dumps(J)};console.log(JSON.stringify({{d:castDiff(J),h:castDiffHTML(J),e:castDiff({{}}),n:castDiffHTML({{tonight:{{date:'2026-12-10'}},days:[]}})}}));"
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    r = json.loads(out.stdout)
    d = r["d"]
    # tonight is compared with the BOOKED list (what gets judged), against the previous non-void day
    assert d["prev"] == "2026-12-13"
    assert d["neu"] == ["D.CA"] and d["kept"] == ["C.CA"] and d["out"] == ["A.CA"]
    # 12-13 is the only judged day with a judged day before it: A repeated (hit), C was new (miss); 12-10 has no
    # non-void day before it, the void day never counts, and tonight (not done) never counts
    assert d["st"] == {"rep": {"n": 1, "h": 1}, "neu": {"n": 1, "h": 0}}
    assert "جديد (1)" in r["h"] and "خرج (1)" in r["h"] and "لسه بدري" in r["h"]
    assert r["e"] is None and r["n"] == ""


def test_small_screen_wrap_fixes_present():
    assert ".ndsub i{white-space:nowrap;" in PAGE
    assert 'class="m rdv"' in PAGE and ".rdv{flex:0 0 auto;max-width:46%" in PAGE
    assert "castDiffHTML(J)+t.picks.map(" in PAGE

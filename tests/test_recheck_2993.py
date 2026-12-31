"""2.99.3: a Shady draft says when the experiment it rests on has since fallen under the multiple-testing bar
(engine/employee_life.draft_recheck + the page's drChk), the scout's sentence carries the same up/down counts as the
page (engine/agents.restate_breadth), and tools/selfcheck.py names a missing or off-pin library in one line."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from engine import employee_life as el
from engine.agents import restate_breadth
from tools import selfcheck

ROOT = Path(__file__).resolve().parent.parent
PAGE = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")

EXP = [
    {"key": "drop5", "title": "السهم بعد ما ينزل 5% في يوم: بيرجع؟", "n": 4091, "t": -3.08, "t_eff": -3.08,
     "verdict": "لأ، العكس وبفرق ثابت", "verdict_strict": "عكسه ثابت حتى بعد التصحيح", "date": "2026-12-27"},
    {"key": "x", "title": "فكرة تانية", "n": 900, "t": 3.4, "t_eff": 3.4, "verdict_strict": "ثابت حتى بعد التصحيح", "date": "2026-12-28"},
    {"key": "drop5", "title": "السهم بعد ما ينزل 5% في يوم: بيرجع؟", "n": 4002, "t": -2.99, "t_eff": -2.99,
     "verdict_strict": "مش ثابت بعد التصحيح", "date": "2026-12-30"},
    {"key": "small", "title": "عينة", "n": 10, "verdict": "عينة صغيرة"},
]
DRAFTS = [
    {"id": "a", "idea": 'نستخدم "السهم بعد ما ينزل 5% في يوم: بيرجع؟" كفلتر إضافي للدخول'},
    {"id": "b", "idea": "أي كلام", "exp_title": "فكرة تانية"},
    {"id": "c", "idea": "ملاحظة عن الفرص اللي النظام بيسيبها"},
    {"id": "d", "idea": 'نستخدم "عينة" كفلتر'},
]


def test_recheck_uses_the_latest_run_and_says_when_the_evidence_fell():
    c = el.draft_recheck(DRAFTS, EXP)
    assert set(c) == {"a", "b"}            # no quoted experiment, or one without a strict verdict: nothing said
    assert c["a"] == {"date": "2026-12-30", "n": 4002, "t": -2.99, "strict": "مش ثابت بعد التصحيح", "holds": False}
    assert c["b"]["holds"] is True and c["b"]["n"] == 900
    assert el.draft_recheck(None, None) == {} and el.draft_recheck([{"idea": "x"}], EXP) == {}


def test_a_new_fallback_draft_remembers_its_experiment(monkeypatch):
    st = {"drafts": [], "experiments": EXP[:1], "whatif": []}
    out = el.draft_ideas(st, [], None, "2026-12-31")
    assert out and out[0]["exp_title"] == EXP[0]["title"] and out[0]["status"] == "pending"
    assert el.draft_recheck(st["drafts"], EXP)[out[0]["id"]]["holds"] is False


def test_scout_sentence_gets_the_page_counts():
    s = "فحصت 168 سهم (168 سيولتهم كويسة). الاتجاه العام هابط، و42.3% من الأسهم فوق متوسط 50 يوم. صاعد 113 / هابط 55."
    assert restate_breadth(s, 108, 55).endswith("صاعد 108 / هابط 55.")
    assert restate_breadth("مفيش عدد هنا", 1, 2) == "مفيش عدد هنا" and restate_breadth(None, 1, 2) == ""


def test_run_py_rewrites_the_sentence_where_it_recounts():
    src = (ROOT / "run.py").read_text(encoding="utf-8")
    i = src.index('scout["market"]["breadth_source"] = "quotes"')
    assert "restate_breadth(" in src[i:i + 300]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_page_line_for_a_fallen_and_a_standing_draft():
    i = PAGE.index("function drChk(")
    src = PAGE[i:PAGE.index("function draftEcho(", i)]
    js = ("const esc=s=>String(s),L=v=>String(v),dayAr=d=>d;" + src +
          f"const C={json.dumps(el.draft_recheck(DRAFTS, EXP), ensure_ascii=False)};"
          "console.log(JSON.stringify([drChk(C.a),drChk(C.b),drChk(undefined)]))")
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    fell, ok, none = json.loads(out.stdout)
    assert "drchk fell" in fell and "4002" in fell and "-2.99" in fell and "وقع" in fell
    assert "drchk ok" in ok and "لسه قايم" in ok
    assert none == ""
    assert "drChk((EMP.draft_checks||{})[d.id])" in PAGE
    for bad in ("undefined", "NaN", "null"):
        assert bad not in fell + ok


def test_selfcheck_names_a_missing_and_an_off_pin_library(tmp_path):
    (tmp_path / "requirements.txt").write_text("# pins\npandas>=3.1,<3.2\nlightgbm>=4.7,<4.8   # trees\n"
                                              "scikit-learn>=1.10,<1.11\n\n", encoding="utf-8")
    seen = []

    def find(m):
        seen.append(m)
        return None if m == "lightgbm" else object()

    rep = selfcheck.Report()
    selfcheck.check_deps(str(tmp_path), rep, find=find, version=lambda n: {"pandas": "3.0.5", "scikit-learn": "1.10.2"}[n])
    msgs = [x["msg"] for x in rep.items]
    assert seen == ["pandas", "lightgbm", "sklearn"]
    assert all(x["level"] == "warn" for x in rep.items) and len(msgs) == 2
    assert any("lightgbm is not installed" in m and "pip install -r requirements.txt" in m for m in msgs)
    assert any("pandas 3.0.5 is outside its pin >=3.1,<3.2" in m for m in msgs)
    rep2 = selfcheck.Report()
    selfcheck.check_deps(str(tmp_path / "nope"), rep2)
    assert [x["area"] for x in rep2.items] == ["deps"]

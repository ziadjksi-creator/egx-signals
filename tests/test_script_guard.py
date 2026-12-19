"""2.29.3: the language guard on Shady's notes (Gemini slipped Thai and Hebrew letters into the Arabic notebook)."""
from engine import shady_mind as sm


def test_known_slip_is_translated_and_clean_text_untouched():
    assert sm.script_guard("قيمة tเท่ากับ 2.4.") == ("قيمة t = 2.4.", "fixed")
    assert sm.script_guard("نص عربي عادي +1.2%") == ("نص عربي عادي +1.2%", "ok")
    assert sm.script_guard(None) == ("", "ok")


def test_lone_foreign_word_removed_but_glued_letters_mark_broken():
    assert sm.script_guard("كلمة שלום هنا") == ("كلمة هنا", "fixed")
    txt, how = sm.script_guard("الفكرة دي اشتבت في السوق")
    assert how == "broken" and "ב" not in txt


def test_guard_entry_drops_broken_points_and_counts():
    st = {}
    e = {"summary": "ملخص فيه ותوقعات", "points": ["درس سليم", "عائد مع قيمة tเท่ากับ 0.0", "اشتבت"], "checked": None}
    sm.guard_entry(st, e)
    assert e["points"] == ["درس سليم", "عائد مع قيمة t = 0.0"]
    assert "ו" not in e["summary"] and "لغة تانية" in e["checked"]
    assert st["brain_checks"]["script"] == 3
    clean = {"summary": "تمام", "points": ["أ"]}
    sm.guard_entry(st, clean)
    assert st["brain_checks"]["script"] == 3 and clean["points"] == ["أ"]


def test_page_cleans_old_notes_on_display():
    import shutil
    import subprocess
    from pathlib import Path
    import pytest
    if shutil.which("node") is None:
        pytest.skip("node not installed")
    page = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text(encoding="utf-8")
    i = page.index("const STRAY_RE=")
    src = page[i:page.index("function brainsLine", i)]
    out = subprocess.run(["node", "-e", src + "console.log(JSON.stringify([noStray('قيمة tเท่ากับ 2.4'),noStray('عادي'),noStray(null)]))"],
                         capture_output=True, text=True, timeout=20)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == '["قيمة t = 2.4","عادي",""]'

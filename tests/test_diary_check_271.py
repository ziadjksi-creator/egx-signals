"""2.71.0 مراجعة اليوميات: Shady's diary (written by a language model) is checked against the recorded scoreboard.
The page flags bragging words and shows the real counts; the diary prompt carries the same counts."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from engine.employee_life import diary_truth

PAGE = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text(encoding="utf-8")
ST = {"mind": {"checked": 60, "stable": 0, "forward": {"closed": 23, "avg_ret_pct": -0.51}}, "era": {"judged": 58, "kept": 0}}


def test_diary_truth_states_the_recorded_counts():
    t = diary_truth(ST)
    assert "من 60 فكرة" in t and "فضل 0" in t and "58 فكرة" in t and "-0.51%" in t
    assert "مية في المية" in t   # the instruction not to claim it
    assert diary_truth({}) == "" and diary_truth(None) == ""
    assert "الصفقات" not in diary_truth({"mind": {"checked": 3, "stable": 1, "forward": {"closed": 0}}})


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_page_flags_bragging_diary_lines():
    i = PAGE.index("const DIARY_CLAIMS=")
    src = PAGE[i:PAGE.index("function xTally(", i)]
    js = src + f"""
const E={json.dumps(ST, ensure_ascii=False)};
const a=diaryCheck('وصلت بعد ما أثبتت الأرقام دقة تقديراتي بنسبة مية في المية، والأفكار عدت كلها بنجاح',E);
const b=diaryCheck('النهارده قريت أخبار وراجعت الأرقام، وبكرة هكمّل',E);
const c=diaryCheck('نتيجة قوية ومؤكدة إحصائياً',{{}});
console.log(JSON.stringify({{a,b,c}}));
"""
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    r = json.loads(out.stdout)
    assert r["a"]["flags"] == ["مية في المية", "عدّت كلها بنجاح"]
    assert "من 60 فكرة" in r["a"]["fact"] and "فضل 0" in r["a"]["fact"] and "مش نتيجة اتثبتت" in r["a"]["fact"]
    assert r["b"] is None                      # an honest line gets no flag
    assert set(r["c"]["flags"]) == {"ثابتة إحصائيًا", "نتايج قوية"} and "مفيش أرقام" in r["c"]["fact"]

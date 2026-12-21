"""2.35.2-2.36.2 display fixes: the team goal rows keep their own class, the live record says "under the market"."""
import json
import os
import re
import subprocess

HTML = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "index.html"), encoding="utf-8").read()


def test_goal_row_class_is_its_own():
    row = re.search(r"function kpiRow\(x\)\{.*?\n.*?\n", HTML).group(0)
    assert 'class="jkr"' in row and 'class="jk"' not in row
    # the jump page's 3-box grid keeps ".jk"; nothing else may share it
    uses = re.findall(r'class="jk"', HTML)
    assert len(uses) == 2


def test_under_the_market_wording():
    fn = re.search(r"const vsMkt=.*?\n", HTML).group(0)
    js = "const L=x=>x;" + fn + "console.log(JSON.stringify([vsMkt(-1.25),vsMkt(0.5),vsMkt(null)]))"
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert out[0] == "1.25% تحت السوق" and out[1] == "0.50% فوق السوق" and out[2] == "—"


def test_team_lines_end_at_a_whole_word():
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from engine.company import _clip
    s = "فكرة «اختبار اتساع السوق mkt_breadth في السوق الصاعد والهابط» بتشتغل في أنهي نوع سوق بالظبط، وإيه اللي بيحصل لما السوق يقلب"
    c = _clip(s, 110)
    assert c.endswith("…") and len(c) <= 111 and s.startswith(c[:-1]) and s[len(c) - 1] == " "
    assert _clip("قصير", 110) == "قصير"


def test_research_ideas_the_page_already_does_are_closed():
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from engine import salim_ideas as si
    d = {"ideas": [{"id": "i:1", "kind": "بحث", "status": "في طابور الكود", "title": 'إضافة dir="rtl" في وسم الـ html الأساسي'},
                   {"id": "i:2", "kind": "بحث", "status": "في طابور الكود", "title": "تثبيت الـ 4 تبويبات في شريط التنقل السفلي"},
                   {"id": "i:3", "kind": "بحث", "status": "في طابور الكود", "title": "تحويل الهوامش لخصائص منطقية (Logical Properties)"}]}
    done = si.mark_solved(d, {}, HTML, "2026-12-22")
    assert [x["id"] for x in done] == ["i:1", "i:2"] and d["ideas"][2]["status"] == "في طابور الكود"
    assert not si.page_does('إضافة dir="rtl" في وسم الـ html', "<html lang='ar'>")

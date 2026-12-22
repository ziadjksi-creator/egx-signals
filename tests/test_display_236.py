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


def test_rank_move_chip_follows_last_night():
    a = HTML.index("function fcPrevRank(")
    b = HTML.index("function fcRow(")
    js = "const L=x=>String(x);" + HTML[a:b] + """
    let FC={tonight:{date:'2026-12-21'},days:[{date:'2026-12-20',m:'A',p:{'X.CA':[1,0,0,0,0,25],'Y.CA':[1,0,0,0,0,3],'Z.CA':[1,0,0,0,0,9]}},
                                          {date:'2026-12-21',m:'A',p:{}}]};
    const r=[fcMove({s:'X.CA',rank:4}),fcMove({s:'Y.CA',rank:9}),fcMove({s:'Z.CA',rank:8}),fcMove({s:'N.CA',rank:2}),fcMove({s:'N.CA',rank:40})];
    FC={tonight:{date:'2026-12-21'},days:[{date:'2026-12-21',m:'B',p:{}}]};
    r.push(fcMove({s:'X.CA',rank:4}));
    console.log(JSON.stringify(r));"""
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert "↑ 25" in out[0] and "↓6" in out[1] and out[2] == "" and "جديد" in out[3] and out[4] == "" and out[5] == ""


def test_factor_leaderboard_is_on_the_page_so_salims_idea_closes():
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from engine import salim_ideas as si
    assert "gh:leaderboard" not in {x["sig"] for x in si.github_ideas(HTML)}
    assert "function lbTable(" in HTML and "lbTable(F.slice(0,10),ok,fx)" in HTML


def test_stop_target_heat_map():
    a = HTML.index("function heatGrid(")
    b = HTML.index("function lbTable(")
    H = {"current": 10, "grid": [{"max_hold": 10, "stop_atr": s, "target_atr": t, "cagr_pct": v, "max_drawdown_pct": -20}
                                 for (s, t, v) in [(1.0, 2.0, 21.0), (1.0, 3.0, 0.2), (2.0, 2.0, -8.4), (2.0, 3.0, 55.3)]]}
    js = "const L=x=>String(x);" + HTML[a:b] + f"console.log(JSON.stringify(heatGrid({json.dumps(H)})))"
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert "خريطة حرارية" in out and "3 من 4" in out and "+0.2%" in out and "−8%" in out and "(الحالي)" in out
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from engine import salim_ideas as si
    assert "gh:heatmap" not in {x["sig"] for x in si.github_ideas(HTML)}


def test_ranking_tenths_as_bars():
    a = HTML.index("function quintileBars(")
    b = HTML.index("function fcRec(")
    sg = re.search(r"const sgp=.*?\n", HTML).group(0)
    ar = [{"said_pct": -0.7 + 0.25 * i, "real_pct": -0.5 + 0.22 * i} for i in range(10)]
    js = sg + HTML[a:b] + f"console.log(JSON.stringify(quintileBars({json.dumps(ar)},'5')))"
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert out.count("<rect") == 10 and out.count("<line") == 11 and ">الأقوى<" in out and ">+1.48%<" in out and ">−0.50%<" in out
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from engine import salim_ideas as si
    assert "gh:quantile_bars" not in {x["sig"] for x in si.github_ideas(HTML)}


def test_yearly_and_drawdown_numbers_keep_their_order_in_arabic():
    # an LTR box around Arabic words flipped "+48% سنويًا • نزول −22%" into "−22% سنويًا • نزول +48%" on screen
    assert not re.search(r'<b class="ltr[^"]*">\$\{pc\([^)]*\)\}( سنويًا)? • نزول', HTML)


def test_tracker_row_class_does_not_reuse_header_class():
    """2.40.10: an open pinned forecast got class "top", which the header's .top{display:flex} also styles, so the
    row turned into a flex row on phones (one word per line, the range bar squeezed to nothing)."""
    s = open("docs/index.html", encoding="utf-8").read()
    assert ":'topen';" in s.replace("'):'topen'", ":'topen'") or "'topen'" in s
    assert "):'top'," not in s and ".trk.top::" not in s
    assert ".trk{position:relative;display:block;" in s and ".trk .tkb{width:100%}" in s

"""2.98.19: a Shady draft that repeats an earlier one says so (engine/employee_life.draft_echo and the page's
draftEcho() agree), the review tally counts honestly, and touch screens get finger-size hit areas without a new look."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from engine import employee_life as el

PAGE = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text(encoding="utf-8")

DRAFTS = [
    {"id": "d1", "date": "2026-12-21", "idea": "التركيز فقط على الأفكار اللي أثبتت فرقاً ثابت إحصائياً بعدد حالات ضخم"},
    {"id": "d2", "date": "2026-12-22", "idea": "ملاحظة عن الفرص اللي النظام بيسيبها"},
    {"id": "d3", "date": "2026-12-23", "idea": "التركيز على الأفكار اللي أثبتت فرق إيجابي وثابت إحصائيًا وتجنب الأفكار العكسية"},
    {"id": "d4", "date": "2026-12-24", "idea": "ملاحظة عن الفرص اللي النظام بيسيبها"},
    {"id": "d5", "date": "2026-12-27", "idea": "نستخدم السهم بعد ما ينزل 5% في يوم كفلتر إضافي للدخول"},
]
REV = {"reviews": {"d1": {"status": "rejected"}, "d2": {"status": "noted"}, "d3": {"status": "rejected"},
                   "d4": {"status": "noted"}, "d5": {"status": "rejected"}}}


def _py():
    out = {}
    for i, d in enumerate(DRAFTS):
        e = el.draft_echo(d["idea"], DRAFTS[:i], REV)
        if e:
            out[d["id"]] = e
    return out


def test_python_echo_finds_repeats_and_the_review_status():
    E = _py()
    assert set(E) == {"d3", "d4"}
    assert E["d3"]["id"] == "d1" and E["d3"]["status"] == "rejected" and E["d3"]["sim"] >= el.ECHO_BAR
    assert E["d4"] == {"id": "d2", "date": "2026-12-22", "status": "noted", "sim": 1.0}
    # nothing earlier, empty text, or unrelated text: no echo
    assert el.draft_echo("أي فكرة", [], REV) is None
    assert el.draft_echo("", DRAFTS, REV) is None
    assert el.draft_echo("ربط الإشارات بتوزيعات الأرباح", DRAFTS, REV) is None
    # an earlier draft nobody reviewed yet is "pending"
    assert el.draft_echo(DRAFTS[1]["idea"], DRAFTS[1:2], {})["status"] == "pending"


def test_draft_ideas_tags_a_repeat_but_keeps_it_pending():
    st = {"drafts": [dict(DRAFTS[1], status="pending")], "whatif": [{"status": "win"}] * 3 + [{"status": "loss"}] * 3}
    got = el.draft_ideas(st, [], "", "2026-12-30", reviews=REV)
    assert got and got[0]["idea"] == "ملاحظة عن الفرص اللي النظام بيسيبها"
    assert got[0]["status"] == "pending" and got[0]["echo"]["id"] == "d2" and got[0]["echo"]["status"] == "noted"


def _grab(start, end):
    i = PAGE.index(start)
    return PAGE[i:PAGE.index(end, i)]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_page_echo_matches_python_and_tally_is_honest():
    src = "const L=v=>String(v);\n" + _grab("const ECHO_BAR=", "function xTally(")
    js = src + (f"const D={json.dumps(DRAFTS, ensure_ascii=False)},R={json.dumps(REV['reviews'], ensure_ascii=False)};"
                "const E=draftEcho(D,R);console.log(JSON.stringify({E,t:draftTally(D,R,E),z:draftTally(D,{},{}),"
                "k:draftEcho([{id:'x',idea:'a',echo:{id:'d1',date:'2026-12-21',sim:.5}}],R)}));")
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    r = json.loads(out.stdout)
    py = _py()
    assert set(r["E"]) == set(py)
    for k, v in py.items():
        assert r["E"][k]["id"] == v["id"] and r["E"][k]["status"] == v["status"] and abs(r["E"][k]["sim"] - v["sim"]) < 0.011
    t = r["t"]
    assert "من 5 مسودة اتراجعت" in t and "0 اتقبلت" in t and "2 اتسجلت للعلم" in t and "3 اترفضت" in t
    assert "2 منهم شبه مسودة" in t and "لسه صغير" in t      # under 20 reviewed: too early to judge him
    assert r["z"] == ""                                      # nothing reviewed: no tally line
    assert r["k"]["x"]["id"] == "d1" and r["k"]["x"]["status"] == "rejected"   # a stored echo is used as it is


def test_touch_hit_areas_are_invisible_and_scoped():
    css = next(x for x in PAGE.split("\n") if x.startswith("@media (pointer:coarse){.pxtf button,.dmb,.symlink:not(.q)"))
    assert "#sx::after{inset:-6px}" in css and ".symlink:not(.q)::after{inset:-7px -1px}" in css
    assert "background" not in css            # hit areas only: nothing is drawn
    assert ".symlink.q::before,.symlink.q::after{content:none}" in PAGE   # the quiet links keep their old rule

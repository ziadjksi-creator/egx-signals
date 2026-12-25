"""2.20.0: the daily lists (تنبؤ, forecasts, next day, desk) are fetched again on every new signals file or refresh.

Before, each was read once per page life, and the Android app keeps the page open for days, so تنبؤ stayed on an
old night. Run in node on the real page source with stubbed fetching and drawing."""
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
def test_new_night_replaces_old_lists_and_redraws_only_them():
    src = _grab("const dayKey=", "async function load(manual){")
    js = """
let FC={tonight:{date:'2026-12-14',preds:[]},filt:{modes:1}},JC={tonight:{date:'2026-12-14'},days:[{date:'a'}]},ND=null,DESK={days:[1]},FC_OLD=1,BOOK={tonight:{date:'2026-12-14',on:false},summary:{n:0}};
const SRV={'forecast.json':{tonight:{date:'2026-12-15',preds:[]}},'jumpcast.json':{tonight:{date:'2026-12-15'},days:[{date:'a'},{date:'b'}]},
           'nextday.json':{tonight:{date:'2026-12-15'}},'desk.json':{days:[1]},'book.json':{tonight:{date:'2026-12-15',on:true},summary:{n:0}}};
const asked=[],drawn=[];
const getJSON=async f=>{asked.push(f);return JSON.parse(JSON.stringify(SRV[f]))};
const renderFC=()=>drawn.push('fc'),renderDash=()=>drawn.push('dash'),renderRecov=()=>drawn.push('recov'),
      renderCast=()=>drawn.push('cast'),renderNext=()=>drawn.push('next'),renderDesk=()=>drawn.push('desk'),renderBook=()=>drawn.push('book');
""" + src + """
(async()=>{const a=await refreshDaily();const b=await refreshDaily();
 console.log(JSON.stringify({a,b,asked,drawn,fc:FC.tonight.date,filt:!!FC.filt,old:FC_OLD,jc:JC.tonight.date,nd:ND,book:BOOK.tonight.on}))})();
"""
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    r = json.loads(out.stdout)
    assert r["a"] == ["forecast.json", "jumpcast.json", "book.json"]          # the desk file did not change: not redrawn
    assert r["b"] == []                                           # nothing new the second time
    assert r["fc"] == "2026-12-15" and r["jc"] == "2026-12-15"
    assert r["filt"] and r["old"] == 0                           # keeps the filter test, drops the "offline copy" flag
    assert r["nd"] is None and "nextday.json" not in r["asked"]   # a list never opened is not fetched
    assert r["book"] is True                                      # 2.69.1: the book's market rule follows the night too
    assert sorted(set(r["drawn"])) == ["book", "cast", "dash", "fc", "recov"]


def test_refresh_is_wired_into_load():
    body = _grab("async function load(manual){", "/* ---------- 2.0 التوقعات")
    assert "refreshDaily()" in body and "changed||manual||cached" in body


def test_table_cells_keep_cell_layout_and_daily_panel_names_the_session():
    """the global .ltr is inline-block; a <td class="ltr"> must stay a table cell or the ⚡ يومي year table falls apart."""
    assert "td.ltr,th.ltr{display:table-cell}" in PAGE
    assert PAGE.index(".ltr{direction:ltr;display:inline-block") < PAGE.index("td.ltr,th.ltr{display:table-cell}")
    assert "fcDate(nextTD(t.date))" in _grab("function dayPanel(", "بطريقة اتجربت على سنين")   # «جلسة الأربعاء، 16 ديسمبر»
    assert "لـ${fcDays(h)}" not in PAGE   # «لـالجلسة الجاية» read as a typo

"""2.75.0 «عايزه يديني الخلاصة»: one word on top of فيلدي, everything it stands on one tap away."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from engine import myfield, think

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "docs/index.html").read_text(encoding="utf-8")
LAB = json.loads((ROOT / "docs/myfield_lab.json").read_text(encoding="utf-8"))


def test_the_word_follows_the_written_rule():
    assert think.call(False, "low", 5.0) == "wait"                       # a falling market says wait, whatever the stock
    assert think.call(True, "low", 0.0) == think.call(True, "mid", 1.2) == "go"
    assert think.call(True, "high", 3.0) == think.call(True, "low", -0.1) == "care"
    assert think.call(True, None, None) == "care"                        # nothing known about it is never a green light


def test_the_word_is_booked_with_the_pick_and_changes_no_pick():
    fp = [{"s": f"S{k}.CA", "rank": k + 1, "px": 1.0, "h5": {"up": 55, "drop": 3}} for k in range(40)]
    st = myfield.update({}, "2026-12-27", fp, [], {})
    assert [st["today"][r]["s"] for r in ("main", "backup")] == ["S0.CA", "S1.CA"]
    assert st["today"]["main"]["call"] == st["days"][-1]["main"]["call"] == "care"


def test_the_nightly_study_judges_the_word():
    C = {r["k"]: r for r in LAB["calls"]}
    assert set(C) == set(think.CALLS)
    assert C["go"]["sealed"]["n"] >= 300 and C["go"]["sealed"]["bad"] < C["wait"]["sealed"]["bad"] and C["go"]["seen"]["bad"] < C["wait"]["seen"]["bad"]


def test_the_message_says_the_word_first():
    import run
    th = {"n": 1000, "risk": "mid", "h": {"10": {"up": 51, "bad": 20}}}
    mf = {"today": {"date": "2026-12-27", "main": {"s": "A.CA", "px": 10.0, "call": "go", "think": th}, "backup": {"s": "B.CA", "px": 5.0}}, "days": []}
    a, b = run.myfield_alert(mf, "2026-12-27", "closed", on=True)[0], run.myfield_alert(mf, "2026-12-27", "closed", on=False)[0]
    assert "🟢 الظروف معاه" in a["title"] and "خطره متوسط" in a["body"] and "مش مضمون" in a["body"]
    assert "🔴 استنى" in b["title"] and b["body"].startswith("للمتابعة بس")    # the market rule closed since: never a green title
    assert len(a["body"]) < 170


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_the_page_says_it_short_and_never_greener_than_the_system():
    i = PAGE.index("const MFRISK=")
    src = PAGE[i:PAGE.index("\n", i)] + "\n"
    i = PAGE.index("const MFCALL=")
    src += PAGE[i:PAGE.index("function myField(){", i)]
    js = ("const L=x=>String(x),f=x=>String(x),num=x=>String(x),esc=x=>String(x),tk=x=>x.replace('.CA',''),sgp=(v,d)=>(v>0?'+':'')+v.toFixed(d)+'%',symB=s=>s,nthSess=()=>'2026-12-28',fcDate=x=>x,"
          "livePrice=(s,p)=>p*1.01,arName=()=>'',name=s=>s,mfCard=()=>'CARD';let DATA={agents:{executive:{gate_closed:false}}};"
          + src + "const LAB=" + json.dumps(LAB, ensure_ascii=False) + """;
const T=(call,risk,avg)=>({date:'2026-12-27',main:{s:'A.CA',px:10,of:142,call,think:risk?{n:1000,risk,h:{'10':{avg}}}:null}}),o=[];
for(const a of [['go','low',1],['care','high',1],['care','mid',-1],['care'],['wait','low',1],[undefined,'low',1]])o.push(mfVerdict(T(...a)));
DATA.agents.executive.gate_closed=true;o.push(mfVerdict(T('go','low',1)));o.push(mfVerdict({}));
const sell={date:'2026-12-20',main:{s:'X.CA',f:{act:'sell'}},backup:{s:'Y.CA',f:{act:'hold'}}};
console.log(JSON.stringify({v:o,row:mfRow(T('go','high',1).main,1),none:mfRow(null,0),sell:mfSell(T('go').main&&T('go'),[sell,sell]),nosell:mfSell(T('go'),[]),
 score:mfScore({main:{done:1,open:3,done_net:4,done_mk:2,done_up:1,open_net:0,open_mk:1,open_up:1}}),noscore:mfScore(null)+mfScore({main:{done:0,open:0}}),why:mfWhy(T('go','low',1),LAB),why0:mfWhy(T('go','low',1),null)}))""")
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    assert [x["k"] for x in o["v"][:7]] == ["go", "care", "care", "care", "wait", "wait", "wait"] and o["v"][7] is None
    assert "خطره عالي" in o["v"][1]["why"] and "خسروا في المتوسط" in o["v"][2]["why"] and "النظام قافل" in o["v"][6]["why"]
    assert "خطر عالي" in o["row"] and "+1.0%" in o["row"] and "CARD" in o["row"] and "<details" in o["row"] and " open" not in o["row"] and o["none"] == ""
    assert o["sell"].count("X.CA") == 1 and "Y.CA" not in o["sell"] and o["nosell"] == ""
    assert "كسب 2 من 4" in o["score"] and "+1.0%" in o["score"] and o["noscore"] == ""
    assert o["why"].count("mfkr") == 4 and "مش ضمان" in o["why"] and "mfkr" not in o["why0"]
    assert not re.search(r"undefined|NaN", r.stdout)


def test_the_details_stay_open_while_the_page_redraws():
    assert "data-mfe" in PAGE and "MFOPEN[d.dataset.mfe]=d.open" in PAGE

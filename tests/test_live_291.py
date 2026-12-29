"""2.91.0: the open picks are shown at the price of this moment, after costs, and the page says which moment that is."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = (Path(__file__).resolve().parents[1] / "docs/index.html").read_text(encoding="utf-8")


def _cut(a, b):
    i = PAGE.index(a)
    return PAGE[i:PAGE.index(b, i)]


def _run(tail):
    js = ("const L=x=>String(x),esc=x=>String(x),sgp=(v,d)=>(v>0?'+':'')+v.toFixed(d)+'%',symB=s=>s,fcDate=x=>x,mfStatus=()=>'',cairoDay=()=>TODAY,localT=x=>new Date(x).toISOString().slice(11,16),"
          "hm2m=t=>+t.slice(0,2)*60+ +t.slice(3);let TODAY='2026-12-29',QS={};const Q=s=>QS[s]||null;"
          "let MF={today:{date:'2026-12-28'},lab:{age:{sealed:{net:[-1.4,-0.8,-0.4],red:[92,72,60]}}}};"
          + _cut("function liveF(", "/* 2.43.0") + _cut("const MFACT=", "function mfStatus(p){") + tail)
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert not re.search(r"undefined|NaN", r.stdout), r.stdout
    return json.loads(r.stdout)


ENGC = "{s:'ENGC',f:{act:'hold',in:34.083,out:33.97,cost:1.47,held:0,net:-1.8,mk:0}}"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def test_the_number_follows_the_price_and_says_todays_move():
    a, wait, sell = _run("const T=p=>mfTrack(p,1);QS={ENGC:{price:35.3288,prev_close:33.97,change_pct:4,day:'2026-12-29',at:'2026-12-29T10:16+02:00'}};"
                         f"const P={ENGC};console.log(JSON.stringify([T(P),T({{s:'ENGC',f:{{act:'wait'}}}}),T({{s:'ENGC',f:Object.assign({{}},P.f,{{act:'sell'}})}})]))")
    assert "+2.2%" in a and "-1.8%" not in a and "النهارده" in a and "+4.0%" in a and "السوق" not in a       # 35.3288 / 34.083 - 1.47% of costs
    assert "الجلسة 2" in a and "العادي -0.8%" in a                                                         # today is one session later than last night's count
    assert "بيتشري النهارده" in wait and "+4.0%" in wait and "<b" not in wait                    # not bought yet: today's move, never a gain
    assert "بيعه النهارده" in sell


def test_last_nights_number_stays_when_there_is_no_newer_price_or_the_price_was_cut():
    o = _run(f"const P={ENGC},T=()=>mfTrack(P,1),q={{price:34,prev_close:33.97,change_pct:0.1,day:'2026-12-29',at:'2026-12-29T10:16+02:00'}};const o=[T()];QS={{ENGC:Object.assign({{}},q,{{day:'2026-12-28'}})}};o.push(T());"
             "QS={ENGC:Object.assign({},q,{price:17,prev_close:16.98})};o.push(T());console.log(JSON.stringify(o))")
    assert all("-1.8%" in x and "السوق 0.0%" in x and "الجلسة 1" in x and "النهارده" not in x for x in o)
    done = _run("QS={A:{price:99,prev_close:98,day:'2026-12-29',at:'2026-12-29T10:16+02:00'}};console.log(JSON.stringify(mfTrack({s:'A',f:{act:'done',in:10,out:11,cost:1,held:7,net:9,mk:1}},1)))")
    assert "+9.0%" in done and "النهارده" not in done                                                       # sold: its number is final


def test_the_summary_and_the_line_above_the_list_are_of_the_same_moment():
    o = _run("const q=(p,c)=>({price:p,prev_close:c,day:'2026-12-29',at:'2026-12-29T10:16+02:00'}),D=[{main:{s:'A',f:{act:'hold',in:10,out:10,cost:1,held:1,net:-1,mk:0}}},{main:{s:'B',f:{act:'sell',in:10,out:10,cost:1,held:5,net:-1,mk:0}}},{main:{s:'C',f:{act:'wait'}}}],"
             "F={main:{done:3,done_up:3,done_net:7.1,done_mk:1.3,open:2,open_up:0,open_net:-1,open_mk:0}};const o=[mfNow(D,'2026-12-28'),mfSum(F,null),liveWhen('2026-12-28',['A'])];"
             "QS={A:q(10.5,10)};const n=mfNow(D,'2026-12-28');o.push(n,mfSum(F,n),liveWhen('2026-12-28',['A','B']));QS.A.at='2026-12-29T14:29+02:00';o.push(liveWhen('2026-12-28',['A']));"
             "TODAY='2026-12-30';o.push(liveDay(liveF('A',D[0].main.f,'2026-12-28')),liveAct({act:'sell'},liveF('A',D[0].main.f,'2026-12-28')));console.log(JSON.stringify(o))")
    assert o[0] is None and "لسه ماسك 2: كسب 0" in o[1] and "على إقفال 2026-12-28" in o[2]
    assert o[3] == {"n": 2, "up": 1, "net": pytest.approx(1.5)} and "كسبان 1 منهم دلوقتي" in o[4] and "+1.5%" in o[4] and "اتباع 3" in o[4]
    assert "سعر الساعة 08:16" in o[5] and "كل ربع ساعة" in o[5] and "على إقفال الجلسة" in o[6]
    assert "آخر جلسة" in o[7] and o[8] == ""


def test_both_lists_use_the_one_rule():
    assert PAGE.count("function liveF(") == 1 and "l=liveF(b.s,x,DUO&&DUO.today.date)" in PAGE and "l=liveF(p.s,f,MF&&MF.today&&MF.today.date)" in PAGE
    assert PAGE.count("liveWhen(") == 3

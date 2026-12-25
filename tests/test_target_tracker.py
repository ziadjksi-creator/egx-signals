"""2.31.0: 🎯 target tracker in صفقاتي: one history point per close, nothing before the buy, your own target untouched."""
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
def test_tracker_log_and_box():
    js = ("const L=v=>`<span class=\"ltr\">${v}</span>`;const f=v=>v==null?'—':(+v).toFixed(2);"
          "const sgp=(v,d=1)=>(v>0?'+':v<0?'−':'')+Math.abs(v).toFixed(d)+'%';\n"
          "const esc=s=>String(s);\n" + _grab("function pxDay(", "function drawPx(").split("\nconst PXCANDLE")[0].split("\n/*")[0] + "\n"
          + _grab("const MC={}", "/* your account day by day")                 # 2.64: the shared chart engine
          + _grab("function tgtNow(", "function renderReal(){") + """
let STK={bar_date:'2026-12-21',stocks:{'COMI.CA':{target:132,d:'2026-12-21'},'ETEL.CA':{target:45,d:'2026-12-21'}}};
const A=[{id:1,sym:'COMI',buy:124,target:130,start:'2026-12-16',tgh:[['2026-12-16',130.4],['2026-12-18',131]]},
         {id:2,sym:'ETEL',buy:40,target:44,start:'2026-12-22'},{id:3,sym:'COMI',buy:1,target:2,sell:3}];
const c1=tgtLog(A),c2=tgtLog(A);STK.stocks['COMI.CA'].target=133;const c3=tgtLog(A);
STK.bar_date='2026-12-22';STK.stocks['COMI.CA']={target:128,d:'2026-12-22'};tgtLog(A);
const box=tgtBox(A[0],126.5),box2=tgtBox(A[1],40);
console.log(JSON.stringify({c1,c2,c3,h:A[0].tgh,tg0:A[0].tg0,my:A[0].target,e:A[1].tgh||null,closed:A[2].tgh||null,box,box2}));""")
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    r = json.loads(out.stdout)
    assert r["c1"] and not r["c2"] and r["c3"]                          # same close twice: nothing new; same day re-run: updated
    assert r["h"] == [["2026-12-16", 130.4], ["2026-12-18", 131], ["2026-12-21", 133], ["2026-12-22", 128]]
    assert r["tg0"] == 130 and r["my"] == 130                            # your target is never changed by itself
    assert r["closed"] is None                                           # a closed trade is not tracked
    assert r["e"] is None or all(d >= "2026-12-22" for d, _ in r["e"])   # nothing before the buy
    b = r["box"]
    assert "تراكر الهدف" in b and "128.00" in b and "قل" in b and 'data-tgset="1"' in b   # 128 vs 130: −1.5%, offers the button
    assert "−1.5%" in b and "−1.8%" in b                                 # vs your target, and since the first point (130.4 → 128)
    assert "بيبدأ من بكرة" in r["box2"]                                  # one point only: no trend yet

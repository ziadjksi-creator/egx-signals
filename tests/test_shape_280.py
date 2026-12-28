"""2.80.0: the bento on top of الرئيسية, the market's colour, springs and shapes, and the ticker that flies to its sheet."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "docs/index.html").read_text(encoding="utf-8")
node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def _run(js):
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_shapes_can_flow_into_each_other():
    P = {k: re.search(r"--%s:polygon\(([^)]*)\)" % k, PAGE).group(1).split(",") for k in ("c0", "c1", "c2", "c3")}
    assert {len(v) for v in P.values()} == {72}                       # clip-path only morphs between polygons with the same points
    for v in P.values():
        assert all(-7 <= float(x[:-1]) <= 107 for q in v for x in q.split())


def test_springs_settle_and_overshoot_only_where_wanted():
    L = [[float(x) for x in m.split(",")] for m in re.findall(r"--spring(?:-s)?:linear\(([^)]*)\)", PAGE)]
    assert len(L) == 2 and all(x[0] == 0 and x[-1] == 1 for x in L)
    assert 1.1 < max(L[0]) < 1.25 and max(L[1]) < 1.01                # small things bounce; a sheet that did would show what is under it
    assert "@supports (transition-timing-function:linear(0,1))" in PAGE


@node
def test_the_bento_tells_the_hour_and_never_greener():
    i = PAGE.index("function bento(")
    src = PAGE[i:PAGE.index("document.addEventListener('click',e=>{const b=e.target.closest&&e.target.closest('[data-bnt]')", i)]
    i = PAGE.index("const MFRISK=")
    src += PAGE[i:PAGE.index("\n", i)]
    js = ("const L=x=>String(x),f=x=>String(x),num=x=>String(Math.round(x)),esc=x=>String(x),tk=x=>String(x).replace('.CA',''),sgp=(v,d=2)=>(v>0?'+':'')+v.toFixed(d)+'%',livePrice=(s,p)=>p,vwOf=c=>c,useOrder=k=>k;"
          "let ON=false;const sessionInfo=()=>({on:ON});let MF={lab:{},today:{main:{s:'ENGC.CA',px:33.97,think:{risk:'high'},con:['السوق كله تحت متوسط 50 يوم']}}},BOOK={summary:{ret_pct:0,fund_pct:.18}};"
          "let T={on:false,ten:[{s:'ACTF.CA',conf:59.6}]};const t10Now=()=>T;" + src + """
const M={index_change_pct:-0.08,advancers:68,decliners:92},h=x=>(x.match(/class="hero" data-bnt="([^"]+)"/)||[])[1],n=x=>(x.match(/data-bnt=/g)||[]).length,o={};
const a=bento(M,[],0);o.night=[h(a),n(a)];const b=bento(M,[1,2],-31.4);o.nightHeld=[h(b),n(b)];ON=true;o.day=h(bento(M,[],0));const c=bento(M,[1],12);o.dayHeld=h(c);o.a=a;o.b=b;
MF=null;BOOK=null;T=null;ON=false;const d=bento(M,[],0);o.bare=[h(d),n(d)];o.none=bento({},[],0);console.log(JSON.stringify(o))""")
    o = _run(js)
    assert o["night"] == ["#mf", 5] and o["nightHeld"] == ["#mf", 5] and o["day"] == ".mkr" and o["dayHeld"] == "@mine"
    assert "خطر عالي" in o["a"] and "للمتابعة بس" in o["a"] and "السوق واقع" in o["a"] and "سهمين" in o["b"] and "−31" in o["b"]
    assert o["bare"][0] == ".mkr" and o["bare"][1] % 2 == 1 and not re.search(r"undefined|NaN", json.dumps(o))
    assert o["none"] == ""                                            # no market numbers and nothing else: no empty box


@node
def test_the_colour_follows_the_sky():
    i = PAGE.index("const SKYT=")
    src = PAGE[i:PAGE.index("function skyShow(){", i)]
    o = _run(src + "console.log(JSON.stringify([-20,-6,-3.4,0,3,8,30].map(skyTint)))")
    assert o[0] == o[1] and o[-1] == o[-2] and all(0 <= v <= 255 for c in o for v in c)
    assert o[1][0] > o[1][2] and o[-1][2] > o[-1][0]                  # warm when the market is under its average, blue when over


def test_the_flight_has_a_way_out():
    i = PAGE.index("function flyOpen(")
    f = PAGE[i:PAGE.index("function openStock(", i)]
    assert "prefers-reduced-motion" in f and "!document.startViewTransition" in f and "return false" in f and "v.finished.then(done,done)" in f

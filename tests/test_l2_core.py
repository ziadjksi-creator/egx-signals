"""Level 2 (docs/l2): the rules behind the one answer, the costs, the plan and the report card, run in node."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engine import agents, costs  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def run(js):
    src = f"const C=require({json.dumps(str(ROOT / 'docs/l2/core.js'))});console.log(JSON.stringify((()=>{{{js}}})()))"
    out = subprocess.run(["node", "-e", src], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_costs_and_gate_match_the_engine():
    r = run("return [500,2500,5000,40000].map(v=>[C.orderCost(v),C.roundTrip(v)])")
    for v, (one, rt) in zip([500, 2500, 5000, 40000], r):
        assert one == pytest.approx(costs.order_cost(v))
        assert rt == pytest.approx(costs.round_trip_pct(v) + 2 * costs.SLIPPAGE_PCT)
    assert run("return C.GATE") == agents.GATE_BREADTH


def test_closed_market_never_shows_a_buy():
    r = run("""const M=(b,a,g,act)=>C.decide({market:{regime:'bear',breadth50:b,ew_above200:a},agents:{executive:{gate_closed:g,decisions:[{symbol:'A.CA',action:act}]}}});
      const p={s:'A.CA',rank:1,h5:{mid:3,lo:-2,hi:8,up:60}},w=M(32,false,true,'ادخل'),w2=M(40,false,true,'راقب'),g=M(60,true,false,'ادخل'),n=M(60,true,false,'راقب');
      return {k:[w.k,w2.k,g.k,n.k],picks:w.picks.length,doors:w2.D.map(d=>d.open),lab:[w,g].map(d=>C.labelOf(p,d,2500).k),weak:C.labelOf({s:'B',rank:2,h5:{mid:.5,lo:-1,hi:2}},g,2500).k}""")
    assert r["k"] == ["wait", "wait", "go", "none"] and r["picks"] == 0
    assert r["doors"] == [True, False]                 # enough stocks up, but the whole market still under its 200-day
    assert r["lab"] == ["watch", "go"] and r["weak"] == "weak"


def test_plan_keeps_the_loss_inside_the_limit():
    r = run("return [C.plan(100,90,120,5000,5000,2),C.plan(100,99,103,2500,5000,2),C.plan(100,90,120,50,5000,2),C.plan(100,110,120,500,5000,2)]")
    assert r[0]["q"] < r[0]["byMoney"] and r[0]["loss"] <= 100
    assert r[1]["q"] == 25 and r[2]["q"] == 0 and r[3] is None


def test_report_card_and_money():
    r = run("""return {c:[C.card({said:11.3,real:5,n:80,min:60,days:10,minDays:20,lowP:4.4}),C.card({said:54,real:61,n:90,min:60,days:9,minDays:20}),C.card({said:54,real:52,n:300,min:60,days:25,minDays:20}),C.card({said:54,real:30,n:300,min:60,days:25,minDays:20}),C.card({n:0})],
      m:C.money([{sym:'A',buy:10,q:100},{sym:'B',buy:10,q:100,sell:12}],5000,()=>11)}""")
    assert r["c"] == ["stop", "early", "ok", "watch", "new"]
    m = r["m"]
    assert m["real"] == pytest.approx(200 - costs.order_cost(1000) - costs.order_cost(1200))
    assert m["open"] == pytest.approx(100 - costs.order_cost(1000) - costs.order_cost(1100))
    assert m["total"] == pytest.approx(5000 + m["real"] + m["open"]) and m["wins"] == 1

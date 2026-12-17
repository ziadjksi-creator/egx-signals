"""2.22.0: the team's strict verdict (honest t for overlapping windows), the تنبؤ judged chance beside a retrained
one, and the header's freshness pill that names the closed session instead of a yellow «تحديث من 5 ساعات»."""
import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest

from engine import employee_life as el
from engine import jumpcast
from engine import shady_mind as sm
from tests.test_engine import _fake_market

PAGE = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text(encoding="utf-8")


def test_strict_t_divides_by_sqrt_horizon_and_caps_by_days():
    # Shady's 2026-12-16 draft: t 4.03 on 16,961 rows of 5-day returns is about 1.8 once windows stop overlapping
    assert sm.strict_t(4.03, 16961, 5) == pytest.approx(4.03 / math.sqrt(5), abs=0.01)
    assert sm.strict_verdict(sm.strict_t(4.03, 16961, 5)) == "مش ثابت بعد التصحيح"
    assert sm.strict_t(10.0, 1000, 5, days=50) == pytest.approx(10 * math.sqrt(50 / 1000), abs=0.01)   # few days: fewer windows
    assert sm.strict_t(None, 10, 5) is None and sm.strict_t(2.0, 0, 5) is None
    assert sm.strict_verdict(3.2) == "ثابت حتى بعد التصحيح" and sm.strict_verdict(-3.5).startswith("عكسه")


def test_both_experiment_runners_report_the_strict_verdict():
    dfs = _fake_market(n_stocks=8, n=400)
    r = sm.run_idea({"title": "x", "when": [{"f": "lower_wick", "op": ">", "v": 50}], "horizon": 5}, dfs)
    assert r["days"] > 0 and r["t_eff"] is not None and abs(r["t_eff"]) <= abs(r["t"]) + 1e-9
    assert r["verdict_strict"] in ("ثابت حتى بعد التصحيح", "مش ثابت بعد التصحيح", "عكسه ثابت حتى بعد التصحيح")
    e = el.run_experiment("jump5", "t", 5, dfs)
    if e.get("avg_pct") is not None:
        assert e["t_eff"] == sm.strict_t(e["t"], e["n"], 5, e["days"]) or abs(e["t_eff"] - sm.strict_t(e["t"], e["n"], 5, e["days"])) < 0.02


def test_tonight_shows_the_judged_chance_when_a_retrain_moved_it():
    st = {"days": [{"date": "2026-12-16", "picks": [{"s": "A.CA", "chance_pct": 14.5}, {"s": "B.CA", "chance_pct": 11.0}]}]}
    out = jumpcast.tonight(st, "2026-12-16", [{"s": "A.CA", "chance_pct": 14.0}, {"s": "B.CA", "chance_pct": 11.0}])
    a, b = out["picks"]
    assert a["booked_pct"] == 14.5 and "booked_pct" not in b and "booked" not in out
    other = jumpcast.tonight(st, "2026-12-16", [{"s": "C.CA", "chance_pct": 9.0}])
    assert other["booked"] == ["A.CA", "B.CA"] and "booked_pct" not in other["picks"][0]


def _grab(start, end):
    i = PAGE.index(start)
    return PAGE[i:PAGE.index(end, i)]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_fresh_pill_and_strict_tally_in_the_page():
    src = _grab("function freshPill(", "function renderHead(){")
    js = """
const L=x=>String(x),esc=s=>String(s);let MISSED=0;const DATA={bar_date:'2026-12-16',generated_at:'2026-12-16T22:10:00Z'};
const missedSessions=()=>MISSED,closeHM=()=>[14,30],cairoMs=(d,h,m)=>Date.UTC(+d.slice(0,4),+d.slice(5,7)-1,+d.slice(8,10),h-2,m);
""" + src + """
const xs=[{title:'a',n:16961,horizon:5,t:4.03,diff_pct:.31},{title:'a',n:16961,horizon:5,t:4.03,diff_pct:.31},
          {title:'b',n:900,horizon:5,t:9.0,diff_pct:2,t_eff:3.4},{title:'c',n:500,horizon:5,t:1,diff_pct:.1}];
const r={closed:freshPill(false,300,'من 5 ساعات'),open:freshPill(true,5,'من 5 دقايق')};
MISSED=1;r.missed=freshPill(false,3000,'من 2 يوم');MISSED=0;DATA.generated_at='2026-12-16T11:00:00Z';r.early=freshPill(false,300,'x');
r.tally=xTally(xs);r.s0=xStrict(xs[0]);r.s2=xStrict(xs[2]);
console.log(JSON.stringify(r));
"""
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    r = json.loads(out.stdout)
    assert "إقفال" in r["closed"] and "pill ok" in r["closed"] and "متأخر 15د" not in r["closed"]
    assert "تحديث من 5 دقايق" in r["open"] and "متأخر 15د" in r["open"]
    assert "pill warn" in r["missed"] and "آخر أسعار" in r["missed"]
    assert "تحديث x" in r["early"]                     # prices taken before the close are not called «إقفال»
    assert r["s0"]["est"] and not r["s0"]["ok"] and r["s2"] == {"t": 3.4, "ok": True, "est": False}
    assert "آخر 3 تجربة مختلفة، 2" in r["tally"] and "<b>1 بس</b>" in r["tally"]   # the repeated one counts once

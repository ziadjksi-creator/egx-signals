"""2.69.1, the rest of the line-by-line review: the team, the studies, and the numbers the page still showed from the old test."""
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from engine import council, guardian, journal as jr, knowledge, news, newsig

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")


def _node(js):
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    return json.loads(r.stdout)


def test_overlapping_holds_count_once(monkeypatch):
    """A signal that fires for ten days in a row and is held ten sessions is one bet, not ten."""
    rng = np.random.default_rng(3)
    days = np.arange(1000)
    shock = np.repeat(rng.normal(0, .05, 100), 10)                     # each ten-session stretch shares one outcome
    r = np.concatenate([shock + .012, rng.normal(0, .01, 1000)])
    hit = np.r_[np.ones(1000, bool), np.zeros(1000, bool)]
    day = np.concatenate([days, days])
    n = len(r)
    obs = (r, hit, day // 21, day, r, np.zeros(n, bool), np.full(n, 50.0), np.full(n, 1e6))
    monkeypatch.setattr(council, "_obs", lambda idea, dfs: obs)
    c = {x["key"]: x for x in council.devil({"when": [], "horizon": 10}, {})["checks"]}["days"]
    g = shock + .012 - r.mean()
    every_day = g.mean() / (g.std(ddof=1) / np.sqrt(1000))
    assert c["blocks"] == 50 and every_day > 2.3 and c["ok"] is False   # counting every day would have passed it
    old = {"date": "2026-12-25", "ref": 1, "checks": [{"key": "regime", "ok": True}, {"key": "days", "ok": True}]}
    assert council._stale(old, "2026-12-25") and not council._stale(dict(old, ref=2, checks=[{"key": "regime", "ok": True}, c]), "2026-12-25")


def test_the_new_signal_study_buys_at_a_price_one_can_get():
    """The feed's open repeats yesterday's close: a bounce that happens before anyone can buy is not a gain."""
    ix = pd.bdate_range("2024-01-01", periods=60)
    st = []
    for k in range(4):
        c = np.full(60, 10.0)
        if k == 0:
            c[30], c[31:] = 9.0, 10.0                                   # falls 10%, is back the next day
        o = np.r_[c[0], c[:-1]]
        hi, lo = np.maximum(o, c), np.minimum(o, c)
        hi[31], lo[31] = 10.0, 9.9 if k == 0 else lo[31]
        st.append({"sym": f"S{k}.CA", "dates": ix, "open": o, "high": hi, "low": lo, "close": c, "value": np.full(60, 1e6)})
    liq = pd.DataFrame(1.0, index=ix, columns=[s["sym"] for s in st])
    r = newsig.evaluate(st, {"liq": liq}, {}, ix[10], 3.0)["drop_rebound"]
    assert r["oos"]["events"] == 1 and abs(r["oos"]["avg_excess_pct"]) < 1      # it used to read about +11%
    assert knowledge.LIQ_PCT < 1


def test_a_paper_book_holds_a_stock_once():
    P = [{"id": "a", "symbol": "X.CA", "signal_date": "2026-12-13", "status": "open"},
         {"id": "b", "symbol": "X.CA", "signal_date": "2026-12-15", "status": "win", "ret": 4.0, "exit_date": "2026-12-20"},
         {"id": "c", "symbol": "Y.CA", "signal_date": "2026-12-13", "status": "loss", "ret": -4.0, "exit_date": "2026-12-15"},
         {"id": "d", "symbol": "Y.CA", "signal_date": "2026-12-15", "status": "open"}]
    jr.one_at_a_time(P)
    assert [p["status"] for p in P] == ["open", "skipped", "loss", "open"] and "ret" not in P[1]
    jr.one_at_a_time(P)
    assert [p["status"] for p in P] == ["open", "skipped", "loss", "open"]


def test_a_failed_model_call_never_carries_the_key(monkeypatch):
    def bad(*a, **k):
        raise ValueError("url can't contain control characters: ?key=SECRETKEY")
    monkeypatch.setattr(news.urllib.request, "urlopen", bad)
    try:
        news._try("SECRETKEY", ["gemini-x"], b"{}")
    except RuntimeError as e:
        assert "SECRETKEY" not in str(e) and "***" in str(e)
    else:
        raise AssertionError("it should have raised")


def test_queued_runs_start_from_the_newest_files():
    for f in ("signals", "research", "shady", "autopilot"):
        y = (ROOT / ".github" / "workflows" / f"{f}.yml").read_text(encoding="utf-8")
        assert re.search(r"actions/checkout@v\d+\n\s+with: \{ ref: main \}", y), f


def _fn(name):
    a = HTML.index(f"function {name}(")
    return HTML[a:HTML.index("\nfunction ", a + 10)]


def test_the_capital_plan_gives_nothing_to_a_strategy_that_lost():
    js = ("let BT={fair:{ok:false},money:{bank_rate_pct:20},capital_analysis:[{best:1,capital:5000,cagr_pct:39,max_drawdown_pct:-20}]};"
          "const store={get:(k,d)=>d};function fairNo(){return !!(BT&&BT.fair&&BT.fair.ok===false)}"
          + _fn("stratAt") + "\n" + _fn("idxPct") + "\n" + _fn("allocPlan")
          + "\nconst a=allocPlan(10000);BT.fair.ok=true;const b=allocPlan(10000);console.log(JSON.stringify([a.short,a.cash,a.s.lost,b.short>0]))")
    assert _node(js) == [0, 10000, 1, True]


def test_no_new_stock_is_offered_to_make_up_a_loss_when_the_rule_says_stay_out():
    js = ("let BOOK={tonight:{on:false}},DATA={},RM=null;const rmGet=()=>RM,recovIdeas=()=>[{s:'A.CA',pl:-5,own:null,alt:{s:'B.CA',h5:{avg:1,lo:-5,hi:6,up:55}},closed:0}],"
          "symB=s=>s,L=x=>x,sgp=x=>x+'%',nf=x=>x,esc=x=>x,tk=x=>x;" + _fn("recovStop") + "\n" + _fn("recovCard")
          + "\nconst r=[recovCard(0),recovCard(1).includes('B.CA')];BOOK.tonight.on=true;r.push(recovCard(1).includes('B.CA'));RM={loan:5000};r.push(recovCard(1).includes('B.CA'));"
            "console.log(JSON.stringify(r))")
    assert _node(js) == ["", False, True, False]


def test_old_test_numbers_are_not_a_promise():
    assert "رفع العائد السنوي من حوالي 48% لـ 62%" not in HTML            # an old backtest, bought at a price nobody could get
    for t in ("أرقام القسم ده متفائلة، ما تبنيش عليها قرار", "كسبان لما الشرا والبيع يتحسبوا بسعر تقدر تاخده فعلًا", "bt=fairNo()?null:"):
        assert t in HTML, t


def test_the_sell_question_compares_a_trade_with_itself():
    """Every trade gains exactly 1% from any close to its exit: the table must say +1, whatever state the trade is in."""
    ix = pd.bdate_range("2024-01-01", periods=400)
    rng = np.random.default_rng(1)
    c = 100 * np.cumprod(1 + rng.normal(0, .02, 400))
    st = {"sym": "X.CA", "dates": ix, "open": np.r_[c[0], c[:-1]], "high": c * 1.001, "low": c * .999, "close": c}
    tl = []
    for i in range(5, 390):
        now = (c[i + 1] / st["open"][i + 1] - 1) * 100
        tl.append({"s": "X.CA", "d": str(ix[i].date()), "x": str(ix[i + 2].date()), "g": now + 1 + rng.normal(0, .1), "r": now + .2, "k": 50.0, "t": 50.0})
    R = guardian.path_table([st], tl)["rows"]
    assert R and all(abs(r["more_pct"] - 1) < .1 and r["more_t"] > 10 and r["trades"] == r["n"] for r in R)
    low = [r for r in R if r["state"] == "خسران 2-4%"]
    assert low and low[0]["final_avg_pct"] < -1                              # the group's end is a loss, and holding was still better


def test_the_page_only_takes_a_side_when_the_test_does():
    js = "let BT={guardian:{rows:[{d0:1,d1:10,r0:4,r1:99,more_pct:-2,more_t:-4}]}};" + _fn("gRow") + "\n" + _fn("gSide") + (
        "\nconsole.log(JSON.stringify([gSide(null),gSide({final_avg_pct:5}),gSide({more_pct:1.5,more_t:1.6}),gSide({more_pct:1.5,more_t:2.5}),"
        "gSide({more_pct:-1.5,more_t:-2.5}),gSide({more_pct:.1,more_t:5}),gRow(5,37),gRow(5,6)!==null]))")
    assert _node(js) == [0, 0, 0, 1, -1, 0, None, True]


def test_a_split_rescales_the_whole_trade():
    js = ("let DATA={corp_actions:{'X.CA':[{date:'2026-12-20',ratio:.5}]}},F=[{sym:'X',start:'2026-12-14',q:10,buy:100,stop:90,target:120,peak:110,tg0:120,tgh:[['2026-12-15',118]],"
          "plan_entry:100,plan_max:101,plan_stop:90,plan_target:120}];const fills=()=>F,saveFills=a=>{F=a},toast=()=>{};" + _fn("applyCorp")
          + "\napplyCorp();applyCorp();console.log(JSON.stringify(F[0]))")
    x = _node(js)
    assert (x["q"], x["buy"], x["stop"], x["target"], x["peak"], x["tg0"], x["plan_entry"], x["plan_target"]) == (20, 50, 45, 60, 55, 60, 50, 60)
    assert x["tgh"] == [["2026-12-15", 59]]


def test_no_order_is_ready_to_copy_while_entries_are_off():
    js = ("let DATA={agents:{executive:{}},account:{}},BT={fair:{ok:true,edge_fair_pct:-.17}};function fairNo(){return !!(BT&&BT.fair&&BT.fair.ok===false)}"
          + _fn("entryOff") + "\nconst r=[entryOff()];BT.fair.ok=false;r.push(entryOff());BT.fair.ok=true;DATA.account.paused_until='2099-01-01';r.push(entryOff());"
          "DATA.account={};DATA.agents.executive.gate_closed=true;r.push(entryOff());console.log(JSON.stringify(r))")
    assert _node(js.replace("const FAIR_NOTE", "var FAIR_NOTE")) == [False, True, True, True]
    assert "${off?'':(()=>{const lim=" in HTML and "[f,old]" in HTML and "['book.json',BOOK]" in HTML


def test_no_code_is_lost_behind_a_comment():
    """The stock sheet's «fewer than 4 sections: no jump row» rule sat behind a // comment on the same line."""
    assert "before the sheet was drawn)\n  if(hs.length<4)return;" in HTML

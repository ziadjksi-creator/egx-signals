"""2.66.0 فلوسك الحقيقية: the limits on the owner's own money: never loosened by accident, final when touched, and honest."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engine import book  # noqa: E402

PAGE = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
need_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def _run(on=True, rm=None, fills=(), cap=5000, px=None, extra="", hold_days=8):
    """rmState() on a small made-up night. tdBetween is the number of sessions from the buy to the next session, both counted."""
    i = PAGE.index("function rmGet()")
    code = PAGE[i:PAGE.index("function rmOdds(S)", i)]
    lead = [{"s": "AAA.CA", "px": 10, "max": 10.3}, {"s": "BBB.CA", "px": 50, "max": 51.5}, {"s": "CCC.CA", "px": 4, "max": 4.12}]
    B = {"real": book.REAL, "rules": {"k": 2, "hmin": 5, "hmax": 15, "out": .5}, "go": book.GO, "summary": {},
         "tonight": {"date": "2026-12-24", "on": on, "lead": lead, "rk": {"AAA.CA": 1, "BBB.CA": .98, "CCC.CA": .95, "LOW.CA": .2, "MID.CA": .7}}}
    js = f"""const mem={{rm:{json.dumps(json.dumps(rm)) if rm else 'null'},cap:{cap}}};const store={{get:(k,d)=>mem[k]==null?d:mem[k],set:(k,v)=>mem[k]=v}};
      let F={json.dumps(list(fills))};const PX={json.dumps(px or {})},BOOK={json.dumps(B)},DATA={{bar_date:'2026-12-24'}},bookLoad=()=>0,fills=()=>F;
      const startCap=()=>+store.get('cap',5000),netAt=(q,b,s)=>q*(s-b)-6-.0035*q*b,openEGP=(x,p)=>netAt(x.q,x.buy,p),realised=()=>F.filter(x=>x.sell>0).reduce((a,x)=>a+netAt(x.q,x.buy,x.sell),0);
      const livePrice=(s,d)=>PX[s]||d,cairoParts=()=>({{date:'2026-12-25'}}),nextTD=()=>'2026-12-27',tdBetween=()=>{hold_days}+1,L=v=>v,num=v=>Math.round(v);
      {code}
      const S=rmState();{extra or "console.log(JSON.stringify(S,(k,v)=>k==='B'||k==='R'||k==='T'?undefined:v instanceof Set?[...v]:v))"}"""
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


RM = {"v": 1, "res": 0, "start": "2026-12-01"}


@need_node
def test_limits_and_the_money_needed_soon_stays_out():
    s = _run(rm={**RM, "res": 1000})
    assert s["a0"] == 4000 and s["maxIn"] == 2000 and s["slot"] == 1000 and s["floor"] == 3600
    assert [b["s"] for b in s["buys"]] == ["AAA.CA", "BBB.CA"]
    assert all(b["q"] * b["max"] <= 1000 for b in s["buys"])                 # the ceiling price, so the limit holds even at the worst fill
    assert _run(rm=None)["buys"] == []                                       # nothing is offered before he writes his own numbers


@need_node
def test_no_buying_and_everything_sold_while_the_market_is_down():
    s = _run(on=False, rm=RM, fills=[{"id": "1", "sym": "AAA", "buy": 10, "q": 100, "start": "2026-12-14"}])
    assert s["buys"] == [] and [z["why"] for z in s["sells"]] == ["السوق تحت متوسطه"]


@need_node
def test_sells_follow_the_books_rules_and_free_the_place():
    f = [{"id": "1", "sym": "LOW", "buy": 10, "q": 100, "start": "x"}, {"id": "2", "sym": "MID", "buy": 10, "q": 100, "start": "x"}]
    s = _run(rm=RM, fills=f)
    assert [z["x"]["sym"] for z in s["sells"]] == ["LOW"] and len(s["buys"]) == 1
    assert _run(rm=RM, fills=f, hold_days=3)["sells"] == []                   # five sessions at least
    assert len(_run(rm=RM, fills=f, hold_days=15)["sells"]) == 2              # fifteen at most
    big = _run(rm=RM, fills=[{"id": "2", "sym": "MID", "buy": 10, "q": 240, "start": "x"}])
    assert big["buys"] == []                                                  # one stock already fills the half: no room for a second


@need_node
def test_the_exit_line_is_final_but_a_typing_mistake_can_be_corrected():
    f = [{"id": "1", "sym": "MID", "buy": 10, "q": 240, "start": "x"}]
    ex = """const out=[S.hit,S.buys.length,S.sells.length];PX['MID.CA']=12;const a=rmState();out.push(a.hit,a.val>a.floor);
      F.push({id:'2',sym:'AAA',buy:10,q:1,start:'x'});out.push(rmState().hit);F[0].q=24;const b=rmState();out.push(b.hit);console.log(JSON.stringify(out))"""
    got = _run(rm=RM, fills=f, px={"MID.CA": 7.5}, extra=ex)
    assert got[:3] == ["2026-12-25", 0, 1]
    assert got[3:5] == ["2026-12-25", True] and got[5] == "2026-12-25"        # neither a rebound nor a new trade opens it again
    assert got[6] is None                                                     # the quantity was typed ten times too big


@need_node
def test_a_purchase_outside_the_limits_is_named_not_blocked():
    m = _run(on=False, rm=RM, extra="console.log(JSON.stringify([rmCheck('ZZZ.CA',4000),rmCheck('AAA.CA',900)]))")
    assert len(m[0]) == 4 and len(m[1]) == 1
    assert _run(rm=RM, extra="console.log(JSON.stringify([rmCheck('AAA.CA',1200),rmGuard('AAA.CA',1200)]))")[0] == []
    form = PAGE[PAGE.index("function fillForm("):PAGE.index("/* ---------- capital plan")]
    save = form[form.index("$('fok').onclick"):]
    assert "rmGuard(" in form and "rmCheck" not in save                       # still saved: an unrecorded loss is worse


def test_numbers_come_from_the_weak_case_and_the_rule_that_chose_them():
    R = book.REAL
    for c in (R["caps"][k] for k in ("5000", "50000")):
        assert c["50"]["252"]["low"] > -15 > c["100"]["252"]["low"]
        assert c["50"]["252"]["bad"] > c["100"]["252"]["bad"] and c["50"]["63"]["loss"] < c["100"]["63"]["loss"]
    assert R["down"]["buy"][0] < R["down"]["wait"][0] and R["broken"][0] > R["broken"][1]
    assert book.K == 2 and book.GO["trades"] == 30                             # the paper book itself was not touched


def test_the_night_publishes_what_a_person_needs(monkeypatch):
    ix = pd.bdate_range("2026-06-01", periods=80)
    fr = {f"S{j:02d}.CA": pd.DataFrame({"open": 10., "high": 10.2, "low": 9.8, "close": 10 + .01 * np.arange(80), "volume": 1e5 + j}, index=ix) for j in range(60)}
    rk = {s: (i + 1) / 60 for i, s in enumerate(fr)}
    monkeypatch.setattr(book, "ranks", lambda *a, **k: rk)
    day = str(ix[-1].date())
    st = book.new(day)
    st["pos"] = [{"s": "S59.CA", "in": day, "buy": 10., "n": 5, "paid": 50., "px": 10., "lim": .1}]
    st = book.update(st, day, fr, {"x": 1}, True)
    T = st["tonight"]
    assert T["lead"][0]["s"] == "S59.CA" and "S59.CA" not in [x["s"] for x in T["top"]]   # held by the paper account, still open to him
    assert len(T["rk"]) == 60 and all(x["max"] <= round(x["px"] * 1.0301, 3) for x in T["lead"]) and st["real"] == book.REAL


def test_the_card_leads_the_page_and_stays_honest():
    assert "el.innerHTML=`${rmC}${bento(M,open,unreal)}${tenC}${mktRing(" in PAGE      # 2.80.0: the bento comes under it, never over
    c = PAGE[PAGE.index("function rmOdds(S)"):PAGE.index("/* 2.65.0 (زياد): الرئيسية opens on")]
    for w in ("الدفتر لسه ما عدّاش اختباره الحي", "تخسر كام من 100", "مش مضمون بالظبط", "ما بيبعتش أوامر لثاندر", "نسخة مضعّفة عمدًا"):
        assert w in c, w
    assert "rm:rmGet()" in PAGE and "if(o.rm&&typeof o.rm==='object'" in PAGE


# ---------- 2.67.0: borrowed money, small accounts, and the bell ----------
@need_node
def test_borrowed_money_never_reaches_the_stocks():
    s = _run(rm={**RM, "loan": 5000, "due": "2027-03-01"})
    assert s["a0"] == 0 and s["maxIn"] == 0 and s["buys"] == [] and s["hit"] is None
    p = _run(cap=9000, rm={**RM, "loan": 4000, "res": 500})
    assert p["a0"] == 4500 and p["maxIn"] == 2250 and all(b["q"] * b["max"] <= 1125 for b in p["buys"])
    m = _run(rm={**RM, "loan": 5000}, extra="console.log(JSON.stringify(rmCheck('AAA.CA',500)))")
    assert any("سلفة" in x for x in m)
    f = [{"id": "1", "sym": "MID", "buy": 10, "q": 100, "start": "x"}]
    assert _run(rm={**RM, "loan": 5000}, fills=f, px={"MID.CA": 6})["hit"] is None       # no exit line on an account of nothing


@need_node
def test_a_small_account_is_told_the_fund_is_better():
    s = _run(cap=3000, rm=RM)
    assert s["small"] and s["buys"] == [] and not _run(cap=4000, rm=RM)["small"]
    assert book.REAL["small"]["fund"]["3000"] < 50 <= book.REAL["small"]["fund"]["4000"]


@need_node
def test_loan_card_counts_the_days_and_promises_nothing():
    i = PAGE.index("function rmLoan(S)")
    code = PAGE[i:PAGE.index("function rmCard(place)", i)]
    js = ("const L=v=>v,num=v=>Math.round(v),fundRate=()=>18,cairoParts=()=>({date:'2026-12-25'}),arN=(n)=>n+' يوم';" + code +
          "const R=" + json.dumps(book.REAL) + ";const z=due=>rmLoan({loan:5000,r:{due},R});"
          "console.log(JSON.stringify([z('2027-03-25'),z('2027-01-01'),z('2026-12-20'),z(''),rmLoan({loan:0,r:{}}),rmLoanOdds({loan:5000,R})]))")
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    far, near, late, none, zero, odds = json.loads(out.stdout)
    assert "90 يوم" in far and "+208" in far and "تقدير" in far and "في الشهر" in far
    assert "اسحبها من أي مكان دلوقتي" in near and "hot" in near and "عدّى" in late and "اكتب ميعاد السداد" in none and zero == ""
    assert "−295" in odds and "42 من 100" in odds


def test_the_bell_rings_once_when_the_rule_changes():
    import datetime as dt
    import run
    at = lambda d, h: dt.datetime(2026, 12, d, h, tzinfo=dt.timezone.utc)  # noqa: E731
    st, bk = {}, lambda on, d: {"tonight": {"date": d, "on": on}}  # noqa: E731
    assert run.book_alert(bk(False, "2026-12-24"), st, "2026-12-24", "closed", at(24, 15)) == []          # the first run only remembers
    a = run.book_alert(bk(True, "2026-12-27"), st, "2026-12-27", "closed", at(27, 15))
    b = run.book_alert(bk(True, "2026-12-27"), st, "2026-12-27", "closed", at(27, 18))
    assert len(a) == 1 and a[0]["id"] == b[0]["id"] and "مش ضمان" in a[0]["body"] and "السلفة" in a[0]["body"]
    assert run.book_alert(bk(True, "2026-12-27"), st, "2026-12-27", "open", at(27, 16)) == []
    assert run.book_alert(bk(True, "2026-12-27"), st, "2026-12-27", "closed", at(28, 1)) == []             # not at night
    assert run.book_alert(bk(True, "2026-12-28"), st, "2026-12-28", "closed", at(28, 15)) == []            # still open: nothing new
    c = run.book_alert(bk(False, "2026-12-29"), st, "2026-12-29", "closed", at(29, 15))
    assert len(c) == 1 and c[0]["id"] != a[0]["id"] and "بيع" in c[0]["body"] or "تتباع" in c[0]["body"]
    json.dumps(st)

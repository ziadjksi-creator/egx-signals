"""2.83.0 «مقارناتي»: the night's first two, each followed to its end, and the next stock when one fails. And فيلدي's longer limit."""
import copy
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine import duo, myfield, think

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "docs/index.html").read_text(encoding="utf-8")
SRC = (ROOT / "engine/duo.py").read_text(encoding="utf-8")
LAB = json.loads((ROOT / "docs/myfield_lab.json").read_text(encoding="utf-8"))
N, DAYS = 30, pd.bdate_range(end="2026-12-31", periods=120)
D = [str(d.date()) for d in DAYS]


def _frames(falls=None, upto=None):
    """Flat stocks with a little noise; falls = {stock: (day, share)} makes one drop for good."""
    r, out = np.random.default_rng(4), {}
    for k in range(N):
        c = 50 * np.exp(np.cumsum(r.normal(0, 0.002, len(DAYS))))
        for s, (d, x) in (falls or {}).items():
            if s == f"S{k}.CA":
                c[D.index(d):] *= 1 + x
        out[f"S{k}.CA"] = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1e6}, index=DAYS).loc[:upto or D[-1]]
    return out


def _night(d, first):
    """The forecast's log of one night: `first` on top, the rest after them in their own order."""
    names = first + [f"S{k}.CA" for k in range(N) if f"S{k}.CA" not in first]
    return {"date": d, "p": {s: [50, 0, 0, 0, 0, i + 1] for i, s in enumerate(names)}}


def test_the_limit_changed_from_a_date_on_and_the_paper_book_kept_its_own():
    good = [0.9] * 60
    assert think.leave(good) == (15, "max") and think.leave(good, think.LONG) == (40, "max") and think.leave(good[:39], think.LONG) is None
    assert think.leave(good[:20] + [0.4], think.LONG) == (21, "rank")
    assert myfield.most("2026-12-27") == 15 and myfield.most("2026-12-28") == 40
    from engine import book
    assert book.HMAX == 15


def test_kept_says_what_leave_says():
    F = _frames()
    P = think.panels(F)
    pct = pd.DataFrame(0.9, P["close"].index, P["close"].columns)
    pct.iloc[37:, 3] = 0.2
    net, held, sale = think.kept(P, pct)
    assert held[30, 3] == 7 and sale[30, 3] == 38 and held[30, 4] == 40 and np.isnan(net[100, 4]) and sale[100, 4] == -1


def test_the_library_remembers_how_long_and_an_old_one_still_opens(tmp_path):
    r, idx = np.random.default_rng(1), pd.bdate_range(end="2026-12-27", periods=900)
    F = {}
    for k in range(40):
        c = 50 * np.exp(np.cumsum(r.normal(0, 0.02, 900)))
        F[f"S{k}.CA"] = pd.DataFrame({"open": c, "high": c * 1.004, "low": c * 0.996, "close": c, "volume": 1e6}, index=idx)
    x = pd.DataFrame(r.normal(size=(900, 40)), idx, list(F)).stack()
    x.index.names = ["date", "sym"]
    think.save(think.pack(F, x), str(tmp_path / "old.gz"))
    think.save(think.pack(F, x, rule=True), str(tmp_path / "new.gz"))
    old, new = think.load(str(tmp_path / "old.gz")), think.load(str(tmp_path / "new.gz"))
    assert "K" not in old and len(new["K"]) == len(new["M"]) == new["n"] == old["n"] and new["K"].max() <= 45 and (new["K"] == 0).any()
    assert think.stale(str(tmp_path / "old.gz"), "2026-12-27", rule=True) and not think.stale(str(tmp_path / "new.gz"), "2026-12-27", rule=True)
    ranks = {s: i + 1 for i, s in enumerate(F)}
    t = think.tonight(new, F, ranks, ["S0.CA"])["S0.CA"]
    assert 5 <= t["rule"]["h25"] <= t["rule"]["held"] <= 41 and "rule" not in think.tonight(old, F, ranks, ["S0.CA"])["S0.CA"]


def test_the_confidence_is_a_plain_fit():
    r = np.random.default_rng(3)
    X = r.normal(size=(20000, 2))
    y = (r.random(20000) < 1 / (1 + np.exp(-(0.8 * X[:, 0] - 0.3)))).astype(float)
    w = duo.fit(X, y)
    assert abs(w[0] - 0.8) < 0.06 and abs(w[1]) < 0.05 and abs(w[2] + 0.3) < 0.05
    assert abs(duo.chance(w, X).mean() - y.mean()) < 0.001 and duo.row(1, .5, 1, .2, 1, 1).shape == (duo.XN,)


def test_the_past_is_walked_the_way_the_page_trades():
    T, S = 60, 6
    A = np.full((T, S), 10.0)
    C = A.copy()
    C[5:, 0] = 9.0                                                 # stock 0 falls 10% on day 5
    net, sale, cost = np.full((T, S), 1.0), np.full((T, S), -1), np.full((T, S), 1.0)
    for t in range(40):
        sale[t] = t + 10
    net[:, 0] = -11
    pair, gift = duo.walk([[0, 1, 2, 3, 4, 5]] * T, C, A, cost, net, sale, range(0, 9))
    assert pair == [(0, 0), (0, 1)] and gift == [(5, 2, -11.0)]     # booked once, and one gift the evening it fell


def test_an_evening_two_then_a_gift_when_one_fails():
    a, b = D[100:102]
    F = _frames({"S5.CA": (D[102], -0.12)})
    log = [_night(a, ["S5.CA", "S6.CA"]), _night(b, ["S5.CA", "S7.CA"])]
    st = duo.update(None, b, {s: f.loc[:b] for s, f in F.items()}, log, None, {})
    assert [(x["d"], x["s"], x["role"]) for x in st["book"]] == [(a, "S5.CA", "two"), (a, "S6.CA", "two"), (b, "S7.CA", "two")]
    assert st["today"]["two"][0]["since"] == a and st["today"]["gift"] is None and st["book"][0].get("late") and not st["book"][2].get("late")
    log.append(_night(D[102], ["S8.CA", "S9.CA", "S6.CA", "S3.CA"]))
    now = {s: f.loc[:D[102]] for s, f in F.items()}
    st = duo.update(st, D[102], now, log, None, {})
    g = st["today"]["gift"]
    assert g["s"] == "S3.CA" and g["for"] == "S5.CA" and g["lost"] < -12 and g["why"] == "down"      # S6 is held already
    again = duo.update(copy.deepcopy(st), D[102], now, log, None, {})
    assert again == st                                                                               # the same evening twice changes nothing
    log.append(_night(D[103], ["S8.CA", "S9.CA"]))
    st = duo.update(st, D[103], {s: f.loc[:D[103]] for s, f in F.items()}, log, None, {})
    assert st["today"]["gift"] is None and sum(x["role"] == "gift" for x in st["book"]) == 1         # one failure, one gift
    x = {b_["s"]: b_ for b_ in st["book"]}
    assert x["S5.CA"]["fail"]["d"] == D[102] and x["S3.CA"]["f"]["act"] == "hold" and st["record"]["two"]["open"] == 5 and st["record"]["gift"]["open"] == 1


def test_a_stock_locked_at_its_limit_is_not_one_of_the_two():
    F = _frames({"S5.CA": (D[100], 0.12)}, D[100])
    st = duo.update(None, D[100], F, [_night(D[100], ["S5.CA", "S6.CA", "S7.CA"])], None, {})
    assert [c["s"] for c in st["today"]["two"]] == ["S6.CA", "S7.CA"]


def test_the_nights_before_the_log_come_from_filedi_once():
    old = [{"date": D[90], "from_log": True, "main": {"s": "S1.CA", "px": 50, "pc": {}}, "backup": {"s": "S2.CA", "px": 50, "pc": {}}},
           {"date": D[91], "from_log": True, "main": {"s": "S2.CA", "px": 50}, "backup": {"s": "S3.CA", "px": 50}}, {"date": D[92], "main": {"s": "S4.CA"}}]
    st = duo.update({}, D[100], _frames(upto=D[100]), [_night(D[100], ["S5.CA", "S6.CA"])], None, {}, old=old)
    assert [x["s"] for x in st["book"]] == ["S1.CA", "S2.CA", "S3.CA", "S5.CA", "S6.CA"] and all("_out" not in x for x in st["book"])


def test_the_gift_rings_in_the_evening_and_before_the_session_and_promises_nothing():
    st = {"today": {"date": "2026-12-28", "on": False, "gift": {"s": "S3.CA", "for": "S5.CA", "px": 12.5, "conf": 55, "lost": -6.2, "why": "down"}}}
    e, m = duo.alerts(st, "2026-12-28", "closed", 18), duo.alerts(st, "2026-12-28", "closed", 9)
    assert e[0]["id"] != m[0]["id"] and "قبل ما الجلسة تفتح" in m[0]["title"] and "S5 نزل -6.2%" in e[0]["body"]
    assert "مش مضمون" in e[0]["body"] and "للمتابعة بس" in e[0]["body"] and "بنفس المبلغ" in e[0]["body"]
    assert not duo.alerts(st, "2026-12-28", "open", 11) and not duo.alerts(st, "2026-12-29", "closed", 18) and not duo.alerts(st, "2026-12-28", "closed", 3)
    assert not duo.alerts({"today": {"date": "2026-12-28", "gift": None}}, "2026-12-28", "closed", 18) and not duo.alerts(None, "2026-12-28", "closed", 18)


def test_the_study_is_kept_and_the_files_are_written():
    d = LAB["duo"]
    assert len(d["w"]) == duo.XN + 1 and d["pair"]["sealed"]["n"] > 300 and 0 < d["gift"]["sealed"]["covers"] < 60 and d["limit"] == think.LONG
    assert {r["k"] for r in LAB["hold"]} >= {"long", "review"} and "K" in think.load(str(ROOT / "data/myfield_cases.json.gz"))
    assert "docs/duo.json" in (ROOT / ".github/workflows/signals.yml").read_text(encoding="utf-8")
    r = (ROOT / "research_run.py").read_text(encoding="utf-8")
    assert "duo.study(frn" in r and "rule=True" in r and "never" in SRC


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_the_page_draws_it():
    i = PAGE.index("let DUO=null")
    src = PAGE[i:PAGE.index("setTimeout(duLoad,6000);", i)]
    c = {"s": "ENGC.CA", "px": 34, "rank": 1, "of": 141, "cost": 1.47, "h5": {"avg": 2, "lo": -6.7, "hi": 10.1, "up": 58}, "beat": 61, "risk": "high", "conf": 53,
         "days": 12, "d25": 5, "d75": 15, "exp": -0.1, "since": "2026-12-27"}
    k = dict(c, s="AALR.CA", conf=55, risk="mid", days=8)
    k.pop("since")
    done = {"d": "2026-12-14", "s": "ORWE.CA", "role": "two", "late": True, "f": {"act": "done", "net": 2.9, "mk": 1.9, "held": 7, "dout": "2026-12-24", "in": 22, "cost": 1}}
    lost = {"d": "2026-12-15", "s": "NINH.CA", "role": "two", "f": {"act": "done", "net": -6.0, "mk": 0.1, "held": 9, "dout": "2026-12-28", "in": 14, "cost": 1}}
    hold = {"d": "2026-12-27", "s": "ENGC.CA", "role": "two", "days": 12, "f": {"act": "hold", "net": -1.8, "mk": 0, "held": 0, "in": 34, "cost": 1.5}}
    d = {"today": {"date": "2026-12-28", "on": False, "two": [c, k], "gift": dict(k, s="KWIN.CA", **{"for": "NINH.CA"}, lost=-6.0, why="sold")},
         "book": [done, lost, hold], "record": {"two": {}, "gift": {}}, "lab": LAB["duo"]}
    js = ("const L=x=>String(x),f=x=>String(x),num=x=>String(x),esc=x=>String(x),tk=x=>String(x).replace('.CA',''),sgp=(v,d)=>v==null?'—':(v>0?'+':'')+v.toFixed(d)+'%',"
          "livePrice=(s,p)=>p,arName=s=>'اسم '+s,name=()=>'',symB=s=>s,heldOf=s=>s==='AALR.CA'?[1]:[],nthSess=()=>'2026-12-29',fcDate=x=>x,buzz=()=>{},dayKey=()=>'',fillForm=()=>{},"
          "getJSON=()=>new Promise(()=>{}),store={get:(k,d)=>d,set:()=>{}};let q=null,stop='mkt',CURV='dash';const Q=s=>q,recovStop=()=>stop;"
          "const E={innerHTML:'',querySelectorAll:()=>[],querySelector:()=>null},$=()=>E,document={querySelector:()=>null};"
          + src + "const D=" + json.dumps(d, ensure_ascii=False) + """;
renderDuo();const wait=E.innerHTML;DUO=D;renderDuo();const a=E.innerHTML;stop='loan';const loan=duGift(D.today);D.today.gift=null;const none=duGift(D.today);
q={price:35.02,day:'2026-12-29'};const live=duNet(D.book[2]),done=duNet(D.book[0]);console.log(JSON.stringify({wait,a,loan,none,live,done}))""")
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    a = o["a"]
    assert "skel" in o["wait"] and ">53%<" in a and ">55%<" in a and "<b>12</b> جلسة" in a and "<b>8</b> جلسات" in a and "للمتابعة بس" in a
    assert "مش كفاية تختار" in a and "✓ عندك AALR" in a and "كسب" in a and "خسر" in a and "اتباع على -6.0%" in a and "KWIN" in a
    assert "وخسر هو كمان" in a and "مش ضمان" in a and "بنفس المبلغ" in a and "ما بيعرفش يقول مين" in a
    assert "KWIN" not in o["loan"] and "سلف" in o["loan"] and "مفيش تعويض" in o["none"] and "ENGC.CA" in o["none"]
    assert abs(o["live"]["v"] - 1.5) < 0.01 and o["live"]["live"] == 1 and o["done"]["v"] == 2.9 and not re.search(r"undefined|NaN", r.stdout)


def test_it_is_a_tab_of_its_own():
    nav = PAGE[PAGE.index('<nav aria-label="التبويبات">'):PAGE.index("</nav>", PAGE.index('<nav aria-label="التبويبات">'))]
    assert re.findall(r'data-v="(\w+)"', nav) == ["dash", "duo", "fc", "mkt", "mine", "more"] and "*16.667%" in PAGE
    assert 'id="v-duo"' in PAGE and "duo:['duo']" in PAGE and ".symlink.q{display:inline-block;width:auto" in PAGE

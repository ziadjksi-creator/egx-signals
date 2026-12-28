"""2.88.0: three months ahead, and the two the forecast is surest of."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine import duo, forecast, longview

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "docs/index.html").read_text(encoding="utf-8")


def _frames(n=40, t=900, seed=1, drift=0.0):
    r, idx, out = np.random.default_rng(seed), pd.bdate_range(end="2026-12-28", periods=t), {}
    for k in range(n):
        c = 50 * np.exp(np.cumsum(r.normal(drift * (k - n / 2) / n, 0.015, t)))       # some stocks climb for good, some sink
        out[f"S{k}.CA"] = pd.DataFrame({"open": c, "high": c * 1.004, "low": c * 0.996, "close": c, "volume": 1e6 * (1 + k % 5)}, index=idx)
    return out


def test_it_finds_a_lasting_difference_and_says_when_there_is_none(tmp_path, monkeypatch):
    monkeypatch.setattr(longview, "SEEDS", 1)
    monkeypatch.setattr(forecast, "CFG_DAY_GBM", dict(forecast.CFG_DAY_GBM, max_iter=40))
    F = _frames(n=60, drift=0.006)
    m, r = longview.study(F, first=2025)
    b, part = r["bands"], lambda x: list(x["parts"].values())[-1]
    assert part(r)["ic"] > 0.1 and b[-1]["avg"] > b[0]["avg"] + 5 and b[-1]["mkt"] == pytest.approx(b[0]["mkt"], abs=2)
    longview.save(str(tmp_path / "l.gz"), m, r)
    m2, r2 = longview.load(str(tmp_path / "l.gz"))
    assert r2 == json.loads(json.dumps(r)) and not longview.stale(str(tmp_path / "l.gz"), "2026-12-30") and longview.stale(str(tmp_path / "l.gz"), "2027-01-10")
    assert longview.load(str(tmp_path / "no.gz")) == (None, None)
    st = longview.update({}, "2026-12-28", F, m2, r2)
    T = st["tonight"]
    assert T["of"] >= 20 and T["place"][T["top"][0]["s"]] == 1 and len(st["lists"]) == 1 and len(st["lists"][0]["s"]) == 10
    assert longview.update(json.loads(json.dumps(st)), "2026-12-28", F, m2, r2) == json.loads(json.dumps(st))
    _, luck = longview.study(_frames(n=60, seed=3), first=2025)
    assert abs(part(luck)["ic"]) < 0.1


def test_a_list_is_judged_only_when_its_sixty_sessions_are_over():
    F = _frames(t=200)
    d = [str(x.date()) for x in F["S0.CA"].index]
    st = {"lists": [{"d": d[-70], "s": ["S0.CA", "S1.CA"]}, {"d": d[-20], "s": ["S0.CA"]}, {"d": d[-1], "s": ["S0.CA"]}]}
    longview.follow(st, F)
    a, b, c = st["lists"]
    assert a["done"] is True and a["held"] == 60 and b["done"] is False and b["held"] == 18 and "net" not in c
    x = F["S0.CA"]
    t = d.index(d[-20])
    from engine import referee
    p = (x["high"] + x["low"] + x["close"]) / 3
    v = float((x["close"] * x["volume"]).iloc[t - 19:t + 1].median())
    assert b["net"] == pytest.approx((x["close"].iloc[-1] / p.iloc[t + 1] - 1) * 100 - float(referee.cost_pct(v)), abs=0.06)
    was = dict(a)
    longview.follow(st, F)
    assert st["lists"][0] == was


def test_a_list_a_week_not_a_list_a_night(monkeypatch):
    F = _frames(t=200)
    monkeypatch.setattr(longview, "tonight", lambda m, f, day, only=None: [(f"S{k}.CA", 1.0) for k in range(25)])
    st = {}
    for day in ("2026-12-14", "2026-12-15", "2026-12-20", "2026-12-21", "2026-12-28"):
        st = longview.update(st, day, F, {"made": "x"}, {})
    assert [r["d"] for r in st["lists"]] == ["2026-12-14", "2026-12-21", "2026-12-28"]


def test_the_surest_two_have_their_own_book_and_touch_nothing(monkeypatch):
    idx = pd.bdate_range(end="2026-12-28", periods=80)
    c = np.full(80, 50.0)
    F = {f"S{k}.CA": pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1e6}, index=idx) for k in range(30)}
    log = [{"date": str(d.date()), "p": {f"S{k}.CA": [50, 0, 0, 0, 0, k + 1] for k in range(30)}} for d in idx[-3:]]
    real = duo.cards
    monkeypatch.setattr(duo, "cards", lambda names, *a, **k: [dict(x, conf=60 if x["s"] in ("S4.CA", "S7.CA", "S12.CA") else 50) for x in real(names, *a, **k)])
    lab = {"w": [0] * 7}
    st = duo.update(None, "2026-12-28", F, log, None, lab)
    assert [x["s"] for x in st["today"]["sure"]] == ["S4.CA", "S7.CA"] and [x["s"] for x in st["today"]["two"]] == ["S0.CA", "S1.CA"]     # of the first ten only
    assert {b["s"] for b in st["sure"]} == {"S4.CA", "S7.CA"} and {b["s"] for b in st["book"]} == {"S0.CA", "S1.CA"} and st["record"]["sure"]["open"] == 2
    assert duo.update(json.loads(json.dumps(st)), "2026-12-28", F, log, None, lab) == json.loads(json.dumps(st))
    old = {k: v for k, v in st.items() if k != "sure"}                                           # the page of yesterday, before there was such a book
    assert {(b["d"], b["s"]) for b in duo.update(old, "2026-12-28", F, log, None, lab)["sure"]} == {(b["d"], b["s"]) for b in st["sure"]}


def test_it_is_wired_and_kept():
    r, y = (ROOT / "run.py").read_text(encoding="utf-8"), (ROOT / ".github/workflows/signals.yml").read_text(encoding="utf-8")
    assert "longview.update(" in r and "docs/longview.json" in y and "data/longview.json.gz" in (ROOT / ".github/workflows/research.yml").read_text(encoding="utf-8")
    assert "longview.study(" in (ROOT / "research_run.py").read_text(encoding="utf-8")
    m, rep = longview.load(str(ROOT / "data/longview.json.gz"))
    assert m["feats"] == forecast.cols() and rep["h"] == 60 and all(rep["parts"][k]["ic_t"] > 2 and rep["parts"][k]["over"] > 0 for k in ("seen", "sealed"))


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_the_page_draws_them():
    i = PAGE.index("let LV=null")
    src = PAGE[i:PAGE.index("function duHist(){", i)]
    _, rep = longview.load(str(ROOT / "data/longview.json.gz"))
    lv = {"tonight": {"date": "2026-12-28", "of": 100, "top": [{"s": f"T{k}.CA", "px": 5} for k in range(10)], "place": {"T0.CA": 1, "Z.CA": 100}}, "lab": rep,
          "lists": [{"d": "2026-12-21", "s": [], "net": 1.5, "mk": 0.5, "held": 4, "done": False}, {"d": "2026-12-28", "s": []}]}
    js = ("const L=x=>String(x),f=x=>String(x),esc=x=>String(x),tk=x=>String(x).replace('.CA',''),sgp=(v,d)=>(v>0?'+':'')+v.toFixed(d)+'%',livePrice=(s,p)=>p,arName=()=>'',name=s=>s,"
          "duRed=()=>'',duJ=n=>n+' جلسات',fcShort=x=>x,nthSess=(d,n)=>d+'+'+n,renderDuo=()=>{},getJSON=()=>new Promise(()=>{});let CURV='duo',DUO=null;"
          + src + "const none=duFar();LV=" + json.dumps(lv, ensure_ascii=False) + ";console.log(JSON.stringify({none,a:duFar(),top:lvRow('T0.CA'),low:lvRow('Z.CA'),no:lvRow('Q.CA')}))")
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    assert o["none"] == "" and o["a"].count("data-open=") == 5 and "ومش بديل" in o["a"] and "الشك" in o["a"] and "2026-12-21+61" in o["a"] and "بعد 4 جلسات" in o["a"]
    assert o["top"].startswith("+") and not o["low"].startswith("+") and o["no"] == "—" and not re.search(r"undefined|NaN", r.stdout)
    assert "فاعتبرهم رأي تاني مش أقوى" in PAGE and "كان حظ" in PAGE and "i<40+n*3" in PAGE

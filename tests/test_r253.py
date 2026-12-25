"""2.53.0: one answer per stock (what to do, entry, how long, expected move, honest confidence) and the home's short list."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

HTML = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text(encoding="utf-8")


def _slice(a, b):
    i = HTML.index(a)
    return HTML[i:HTML.index(b, i)]


def _node(js):
    if not shutil.which("node"):
        pytest.skip("node missing")
    return subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout


STUBS = ("const L=v=>v,f=v=>(+v).toFixed(2),esc=s=>String(s),tk=s=>String(s).replace('.CA',''),SK=s=>STK[s],Q=()=>null;"
         "const sgp=(v,d=1)=>v==null?'—':(v>0?'+':v<0?'−':'')+Math.abs(v).toFixed(d)+'%';"
         "const nf=p=>Math.round(p/10)+' من 10';let FILLS=[];const fills=()=>FILLS;const fcNet=()=>null;\n")


def _env(gate, cards):
    fc = {"tonight": {"preds": [{"s": "A.CA", "rank": 1, "h5": {"avg": 2.2, "lo": -2.8, "hi": 6.5, "up": 57, "drop": 2.5}},
                                {"s": "B.CA", "rank": 2, "h5": {"avg": 0.1, "lo": -3, "hi": 3, "up": 50, "drop": 5}}]},
          "study": {"5": {"mkt_ret_pct": 0.6, "avg_rel": [{"said_pct": 0.1, "real_pct": 0.62}, {"said_pct": 2.0, "real_pct": 1.7}]}},
          "live": {"up5_n": 317, "up5_said": 48.6, "up5_real": 71.0}}
    stk = {"A.CA": {"c": 10, "tr": 0.3, "stop": 9.5, "target": 11, "res": 10.4},
           "B.CA": {"c": 5, "tr": -0.3, "stop": 4.7, "target": 5.5}}
    data = {"agents": {"executive": {"gate_closed": gate, "gate_reason_ar": "السوق هابط", "decisions": cards}}}
    return (f"const FC={json.dumps(fc)},STK={json.dumps(stk)},DATA={json.dumps(data)};"
            "const fcList=()=>FC.tonight.preds,fcOf=s=>fcList().find(x=>x.s===s)||null,allCards=()=>DATA.agents.executive.decisions;\n")


SRC = (_slice("function verdictOf(p,kind){", "\n/* ---------- confidence ring")
       + _slice("function sigCal(avg){", "function sigAge(")
       + _slice("function sigKind(s,S,card){", "function sigCard(s,S,card){"))


def test_a_watch_card_on_a_closed_day_is_not_a_buy():
    cards = [{"symbol": "A.CA", "go": False, "committee": {"verdict": "راقب"}, "entry": 9.9, "entry_max": 10.1, "stop": 9.4, "target": 11, "hold": {"median": 7}}]
    js = STUBS + _env(True, cards) + SRC + ("const c=allCards()[0];console.log(JSON.stringify({k:sigKind('A.CA',STK['A.CA'],c).kind[0],"
                                            "box:doBox('A.CA',STK['A.CA'],c),list:doList()}))")
    o = json.loads(_node(js))
    assert o["k"] == "watch"
    assert "استنى" in o["box"] and "مش دلوقتي" in o["box"] and "التوقع عن 5 جلسات" in o["box"]
    assert "+2.2%" in o["box"] and "8 من 10 بين −2.8% و+6.5%" in o["box"]
    assert "الثقة: أعلى من العادي" in o["box"]                    # 1.7% real vs 0.6% for the average stock
    assert "قال يطلع 49 من 100 وطلع فعلًا 71 من 100" in o["box"]
    assert "النظام قافل الدخول النهارده" in o["list"] and o["list"].count("data-dostk") == 2


def test_a_ready_entry_says_where_and_how_long_and_weak_edge_says_wait():
    cards = [{"symbol": "A.CA", "go": True, "committee": {"verdict": "ادخل"}, "entry": 9.9, "entry_max": 10.1, "stop": 9.4, "target": 11, "hold": {"median": 6}}]
    js = STUBS + _env(False, cards) + SRC + ("const c=allCards()[0];console.log(JSON.stringify({b:doBox('A.CA',STK['A.CA'],c),"
                                            "w:doBox('B.CA',STK['B.CA'],null),l:doList()}))")
    o = json.loads(_node(js))
    assert "ادخل بقواعد النظام" in o["b"] and "لحد 10.10" in o["b"] and "حوالي 6 جلسات" in o["b"] and "9.40" in o["b"]
    assert "الثقة: ضعيفة" in o["w"] and "الأفضل تستنى" in o["w"]   # 0.62% real vs 0.6%: no edge, said plainly
    assert "فيه 1 فرصة دخول من النظام" in o["l"]


def test_box_sits_under_the_price_and_list_on_home():
    op = _slice("function openStock(sym){", "<h3>📊 التحليل الفني</h3>")
    assert op.index("doBox(s,S,card)") < op.index('id="pxc"')
    assert "${doList()}" in HTML and "data-dostk" in HTML
    sc = _slice("function sigCard(s,S,card){", "function openStock(sym){")
    assert "sigKind(s,S,card)" in sc


def test_lightgbm_trees_match_the_library_and_run_without_it():
    """2.53.0: LightGBM's trees are copied into the plain JSON layout; predicting needs no LightGBM and no code."""
    lgb = pytest.importorskip("lightgbm")
    import numpy as np
    from engine import forecast as fc
    r = np.random.default_rng(0)
    A = r.normal(size=(6000, 8))
    A[r.random(A.shape) < 0.05] = np.nan
    y = np.nan_to_num(A[:, 0]) + np.sin(np.nan_to_num(A[:, 1])) + r.normal(size=6000) * 0.3
    old = fc._CFG
    try:
        fc._CFG = {"bag": 2, "gbm": dict(fc.CFG_DAY_GBM, max_iter=40), "lgbm": {"extra_trees": True}}
        m = fc.fit_lgbm(A, y)
    finally:
        fc._CFG = old
    ref = np.mean([lgb.LGBMRegressor(**fc.lgbm_params(dict(fc.CFG_DAY_GBM, max_iter=40), {"extra_trees": True, "random_state": s}))
                   .fit(A, y).predict(A) for s in range(2)], axis=0)
    assert np.abs(fc.predict(m, A) - ref).max() < 1e-4
    assert m["kind"] == "gbm" and m["lib"] == "lightgbm"
    json.dumps(m)


def test_myfield_and_followed_forecasts_carry_the_same_answer():
    """2.54.0: فيلدي's two picks and every followed forecast show tonight's reading in the box's own words."""
    assert "${mfDo(x)}" in HTML and "${t.r5?'':trkNow(t.s)}" in HTML
    for fn in ("function mfDo(x){", "function trkNow(s){"):
        seg = HTML[HTML.index(fn):HTML.index("\n", HTML.index(fn) + 200)]
        assert "sigKind(" in seg and "fcConf(" in seg and "doVerdict(" in seg
    assert "في السوق الهابط" in HTML and "S.bear" in HTML
    body = HTML[HTML.index("async function renderFC(){"):]
    assert body.index('id="fcQ"') < body.index("${dm?'':fcTruth(h)}")   # the list comes before the proof


def test_myfield_steady_pick_in_a_falling_market():
    """2.54.1: a falling market makes the main the first of last night's top 10%; a rising one changes nothing."""
    import numpy as np
    import pandas as pd
    from engine import myfield as mf
    fp = [{"s": f"S{i}.CA", "rank": i, "px": 10.0, "h5": {"avg": 1, "lo": -2, "hi": 3, "up": 55, "drop": 3}} for i in range(1, 41)]
    steady = {"S3.CA", "S7.CA"}
    a = mf.pick(fp, steady=steady, fall=False)
    assert a["main"]["s"] == "S1.CA" and a["backup"]["s"] == "S2.CA" and "rule" not in a["main"]
    b = mf.pick(fp, steady=steady, fall=True)
    assert b["main"]["s"] == "S3.CA" and b["backup"]["s"] == "S2.CA" and b["main"]["rule"] == "steady"
    assert "السوق هابط" in b["main"]["why"][0]
    c = mf.pick(fp, steady={"S2.CA", "S9.CA"}, fall=True)
    assert c["main"]["s"] == "S2.CA" and c["backup"]["s"] == "S1.CA"   # the backup never repeats the main
    assert mf.pick(fp, steady={"S3.CA"}, fall=True)["main"]["s"] == "S1.CA"   # too few steady names: plain rule
    days = [{"date": "2026-12-23", "p": {f"S{i}.CA": [10, 0, 0, 0, 0, i] for i in range(1, 41)}},
            {"date": "2026-12-24", "p": {"X.CA": [10, 0, 0, 0, 0, 1]}}]
    assert mf.prev_top(days, "2026-12-24") == {"S1.CA", "S2.CA", "S3.CA", "S4.CA"}
    idx = pd.bdate_range("2026-01-01", periods=120)
    dn = {f"S{i}.CA": pd.DataFrame({"close": np.linspace(20, 10, 120)}, index=idx) for i in range(3)}
    up = {f"S{i}.CA": pd.DataFrame({"close": np.linspace(10, 20, 120)}, index=idx) for i in range(3)}
    assert mf.falling(dn) is True and mf.falling(up) is False

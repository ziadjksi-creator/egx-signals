"""2.45: screening by conditions, the market beside each stock's chart, stocks that move alike."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

HTML = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text(encoding="utf-8")


def _fn(name, end):
    a = HTML.index(name)
    return HTML[a:HTML.index(end, a)]


def test_screener_conditions_are_joined_and_sorted_by_forecast():
    for k in ("const SCRF=[", "function scrOn(", "function scrPass(", "function scrBox(", "store.get('st_f'", "fc:'ترتيب التوقع'"):
        assert k in HTML, k
    body = _fn("function renderStocks(", "\n/* ---------- learn")
    assert "scrPass(s,S,on)" in body and "scrBox(on," in body and "loadFC()" in body
    assert "مش ترشيح للشراء" in HTML      # a filter is information, never a pick


def test_market_line_and_alike_stocks_on_synthetic_history():
    if not shutil.which("node"):
        pytest.skip("node missing")
    src = HTML[HTML.index("let MKI=null;"):HTML.index("function drawPx(s){")]
    hist = {}
    import math
    for k in range(25):
        c, x = [], 10.0
        for i in range(160):
            r = 0.01 * math.sin(i * 0.7 + (0 if k < 3 else k)) + 0.002 * ((i * 7 + k * 13) % 5 - 2)
            x *= 1 + r
            c.append(round(x, 3))
        hist[f"S{k}.CA"] = {"d0": "2026-01-01", "o": list(range(160)), "c": c}
    js = f"let HIST={json.dumps(hist)};\n{src}\nconst M=mktIdx();const a=pxSim('S0.CA');" \
         "console.log(JSON.stringify({n:M.size,first:[...M.values()][0],sim:a.map(x=>x.s)}))"
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert out["n"] == 160 and abs(out["first"] - 100) < 1e-9
    assert set(out["sim"][:2]) == {"S1.CA", "S2.CA"}     # the two that share S0's rhythm come first


def test_chart_offers_the_market_comparison():
    body = _fn("function drawPx(s){", "\n/* 2.5.0")
    assert "data-pxmk" in body and "store.get('pxmkt','')" in body and "data-pxsim" in body


def test_diversification_box_counts_independent_stocks():
    if not shutil.which("node"):
        pytest.skip("node missing")
    import math
    src = HTML[HTML.index("let MKI=null;"):HTML.index("function drawPx(s){")]
    hist = {}
    for k in range(4):
        c, x = [], 10.0
        for i in range(160):
            x *= 1 + (0.01 * math.sin(i * 0.9) if k < 3 else 0.01 * math.cos(i * 2.3 + 1))
            c.append(round(x, 4))
        hist[f"S{k}.CA"] = {"d0": "2026-01-01", "o": list(range(160)), "c": c}
    js = (f"let HIST={json.dumps(hist)};let CURV='mine';const L=v=>v,tk=s=>s.replace('.CA',''),symB=s=>tk(s);function renderReal(){{}}\n{src}\n"
          "console.log(divBox(['S0','S1','S2'],'محفظتك'));console.log('---');console.log(divBox(['S0'],'محفظتك'))")
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout
    same, one = out.split("---")
    assert "كأنهم حوالي 1 سهم بس" in same and "S0 وS1" in same
    assert one.strip() == ""
    assert "divBox(open.map(x=>x.sym),'محفظتك')" in HTML


def test_behaviour_box_reads_a_year_of_closes():
    if not shutil.which("node"):
        pytest.skip("node missing")
    src = HTML[HTML.index("let MKI=null;"):HTML.index("function drawPx(s){")]
    c = [10, 11, 9, 9.9, 10.5] * 20
    hist = {"A.CA": {"d0": "2026-01-01", "o": list(range(100)), "c": c}}
    js = f"let HIST={json.dumps(hist)};{src}\nconsole.log(JSON.stringify(pxStats('A.CA')))"
    t = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert round(t["dd"], 1) == -18.2 and round(t["best"], 1) == 10.0 and round(t["worst"], 1) == -18.2
    assert "${pxStatBox(s)}" in HTML and "مش توقع" in HTML


def test_screener_history_file_matches_the_conditions():
    d = json.loads((Path(__file__).resolve().parent.parent / "docs" / "screen_study.json").read_text(encoding="utf-8"))
    keys = set(d["conds"])
    for k in keys:
        assert f"['{k}'," in HTML, k          # every condition with a history is a chip on the page
        h5 = d["conds"][k]["h5"]
        assert set(h5) >= {"margin_pct", "pos_years", "n_years"} and h5["n_years"] >= 8
    assert "scrHist(on)" in HTML and "مش ضمان" in HTML


def test_month_horizon_in_engine_and_page():
    from engine import forecast as fc
    assert fc.HORIZONS == (1, 5, 20) and fc._ret_col(20) == "n20" and fc._ret_col(5) == "n5" and fc._ret_col(1) == "nxt"
    assert fc.CFG["by_h"][20] == {"bag": 3, "gbm": fc.CFG_250_GBM}   # 2.53.0: the 5-session model moved to LightGBM
    import numpy as np
    import pandas as pd
    from engine import nextday
    idx = pd.bdate_range("2024-01-01", periods=80)
    fr = {f"S{k}.CA": pd.DataFrame({"open": np.linspace(10, 12 + k, 80), "high": np.linspace(10.1, 12.2 + k, 80), "low": np.linspace(9.9, 11.8 + k, 80),
                                    "close": np.linspace(10, 12 + k, 80), "volume": np.full(80, 1e6)}, index=idx) for k in range(12)}
    X = fc.add_targets(nextday.features(fr), fr)
    assert {"n20", "z20", "k20"} <= set(X.columns) and X["n20"].notna().any()
    assert 'data-h="20"' in HTML and "${blk('20')}" in HTML and "h==='20'?'الشهر الجاي (20 جلسة)'" in HTML


def test_late_data_redraws_without_waiting_for_the_view():
    for bad in ("if(CURV==='mkt')renderStocks()", "if(CURV==='mine')renderReal()", "if(CURV==='mkt'&&typeof renderMarket"):
        assert bad not in HTML, bad
    assert "بيحمّل البيانات…" in HTML


def test_compare_two_stocks_on_the_chart():
    body = _fn("function drawPx(s){", "\n/* 2.5.0")
    for k in ("data-pxcmp", "data-pxpick", "data-pxcx", "cmpTable(s,o,ch,oc,lab)", "PXCMP[s]"):
        assert k in body, k
    if not shutil.which("node"):
        pytest.skip("node missing")
    src = HTML[HTML.index("let MKI=null;"):HTML.index("function drawPx(s){")]
    c = [10 + i * 0.1 for i in range(100)]
    hist = {"A.CA": {"d0": "2026-01-01", "o": list(range(100)), "c": c}, "B.CA": {"d0": "2026-01-01", "o": list(range(100)), "c": c[::-1]}}
    js = (f"let HIST={json.dumps(hist)};const L=v=>v,tk=s=>s.replace('.CA',''),nf=v=>v,sgp=(v,d)=>v.toFixed(d);"
          "const FCX={'A.CA':{rank:3,h5:{avg:1.2,up:60}}};function fcOf(s){return FCX[s]||null}\n"
          f"{src}\nconsole.log(cmpTable('A.CA','B.CA',5,-4,'شهر'))")
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout
    assert "<th>A</th><th>B</th>" in out and "#3" in out and "متوسط الشهر" not in out


def test_saved_screen_tells_only_about_new_stocks():
    if not shutil.which("node"):
        pytest.skip("node missing")
    src = HTML[HTML.index("function fcR20(s){"):HTML.index("function scrBox(on,n,tot){")]
    js = ("const mem={},store={get:(k,d)=>k in mem?mem[k]:d,set:(k,v)=>{mem[k]=v}},msgs=[];function toast(t){msgs.push(t)}"
          "const tk=s=>s.replace('.CA',''),FC=null,fcOf=()=>null,newsOf=()=>[],fundScore=()=>null,fcList=()=>[];let STK;\n" + src +
          "\nmem.st_watch=JSON.stringify({f:['os'],seen:['A.CA'],bar:'2026-12-21'});"
          "STK={bar_date:'2026-12-22',stocks:{'A.CA':{rsi:20},'B.CA':{rsi:25},'C.CA':{rsi:60}}};scrWatchCheck();scrWatchCheck();"
          "console.log(JSON.stringify({msgs,w:JSON.parse(mem.st_watch)}))")
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert len(out["msgs"]) == 1 and "B" in out["msgs"][0] and "A" not in out["msgs"][0].split(":")[1]
    assert out["w"]["fresh"] == ["B.CA"] and sorted(out["w"]["seen"]) == ["A.CA", "B.CA"]


def test_home_card_shows_month_top3_only_when_present():
    if not shutil.which("node"):
        pytest.skip("node missing")
    a = HTML.index("function dashMonth(T){")
    src = HTML[a:HTML.index("\ndocument.addEventListener", a)]
    js = ("const esc=s=>s,tk=s=>s.replace('.CA',''),sgp=(v,d)=>v.toFixed(d);" + src +
          ";console.log(dashMonth([{s:'A.CA',h20:{score:1,avg:3}},{s:'B.CA',h20:{score:2,avg:-1}},{s:'C.CA'}]));console.log('|'+dashMonth([{s:'C.CA'}])+'|')")
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout
    assert out.index("B</b>") < out.index("A</b>") and "C</b>" not in out and out.strip().endswith("||")


def test_month_forecast_is_booked_and_judged_after_20_sessions():
    import numpy as np
    import pandas as pd
    from engine import forecast as fc
    idx = pd.bdate_range("2026-10-01", periods=40)
    frames, preds = {}, []
    for k in range(25):
        c = 10 * np.cumprod(np.full(40, 1 + 0.0005 * k))
        frames[f"S{k}.CA"] = pd.DataFrame({"open": c, "close": c}, index=idx)
        preds.append({"s": f"S{k}.CA", "px": float(c[5]), "rank": k + 1,
                      "h1": {"lo": -2, "hi": 2, "score": 0.1, "up": 50}, "h5": {"lo": -5, "hi": 5, "up": 50},
                      "h20": {"lo": -30, "hi": 30, "score": float(k), "up": 60}, "lim": 10})
    day = str(idx[5].date())
    st = fc.log({}, day, preds)
    assert len(st["days"][0]["p"]["S0.CA"]) == 14
    st = fc.judge(st, frames)
    d = st["days"][0]
    assert d.get("h20_done") and d["h20_n"] == 25 and d["h20_in"] == 25
    assert d["top20_pct"] > d["all20_pct"]          # the top-scored names rose most in this made-up market
    assert st["live"]["h20_n"] == 25 and st["live"]["up20_said"] == 60.0
    st2 = fc.judge(fc.log({}, str(idx[25].date()), preds), frames)   # only 14 sessions later: not judged yet
    assert not st2["days"][0].get("h20_done") and st2["live"]["h20_n"] == 0


def test_explain_gives_three_pushes_per_stock_without_market_measures():
    import numpy as np
    from engine import forecast as fc
    from engine import nextday
    feats = ["roc20", "r1", "mkt_r1", "liq"]
    rng = np.random.default_rng(1)
    A = rng.uniform(-0.5, 0.5, (40, 4))
    y = A[:, 0] * 2 - A[:, 1] + A[:, 2] * 3
    m = fc.fit_lin(A, y)
    sc = fc.predict(m, A)
    w = fc.explain(m, A, sc, feats)
    assert len(w) == 40 and all(len(r) <= 3 for r in w)
    assert all(k in feats and k not in nextday.MKT_FEATS for r in w for k, _, _ in r)
    top = max(range(40), key=lambda i: abs(A[i, 0]))
    assert w[top][0][0] == "roc20" and np.sign(w[top][0][1]) == np.sign(A[top, 0])
    assert "${fcWhy(x)}" in HTML and all(f"{k}:[" in HTML for k in ("roc20", "rmom60", "d_hi250"))


def test_why_labels_follow_how_the_measures_are_built():
    a = HTML.index("const WHY_AR=")
    seg = HTML[a:HTML.index("};", a)]
    assert "ma20:['تحت متوسط 20 يوم" in seg and "ma5:['تحت متوسط 5 أيام" in seg   # ma = average / close
    assert "['r1sq','roc5sq'].includes(k)?(v>=0.0625" in HTML


def test_signal_card_shows_every_field_and_builds_no_new_rule():
    a = HTML.index("function sigCard(")
    seg = HTML[a:HTML.index("function openStock(", a)]
    for lab in ("'الثقة'", "'الأسباب'", "'المخاطر'", "'يتأكد لو'", "'يتلغي لو'", "'المدة'", "'البيانات'"):
        assert lab in seg
    assert "سعر إقفال، مش مباشر" in seg and "مش ضمان" in seg
    # the kind comes from the same three readings the summary weighs, nothing new
    # (2.53.0: read in sigKind, shared with the «تعمل إيه» box; a card counts only when the system says it is ready)
    kseg = HTML[HTML.index("function sigKind("):HTML.index("function sigCard(")]
    assert "sigKind(s,S,card)" in seg
    assert "fz=fr==null?0:fr<=0.1?1:fr>0.7?-1:0" in kseg and "sz=go?1:ex.gate_closed?-1:0" in kseg
    assert "verdictOf(card,'dec').cls==='v-buy'&&!ex.gate_closed" in kseg
    assert "${FC?sigCard(s,S,card):" in HTML and "e.outerHTML=sigCard(s,S,card)" in HTML
    assert "function whyList(x)" in HTML and "const ph=whyPh(k,p,v)" in HTML


def test_signal_card_confidence_is_the_nearest_calibration_bin():
    import json
    import subprocess
    a = HTML.index("function sigCal(")
    fn = HTML[a:HTML.index("\nfunction sigAge(", a)]
    js = ("const FC={study:{'5':{mkt_ret_pct:0.6,avg_rel:[{said_pct:-0.7,real_pct:-0.5},{said_pct:0.4,real_pct:0.7},{said_pct:1.7,real_pct:1.6}]}}};"
          + fn + "console.log(JSON.stringify([sigCal(1.5),sigCal(0.1),sigCal(null)]))")
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert out[0]["real"] == 1.6 and out[0]["mkt"] == 0.6 and out[1]["real"] == 0.7 and out[2] is None


def test_scanner_patterns_match_the_lab_definitions():
    import json
    import subprocess
    a = HTML.index("function scrAvg(")
    fn = HTML[a:HTML.index("  return false}", a) + len("  return false}")]
    up = [10 + i * 0.01 for i in range(60)] + [9.9, 10.9]          # a fresh 20-session high
    turn = [10.0] * 50 + [9.0] * 5 + [12.0] * 7                      # the 20-day average crossed the 50 within 5 sessions
    js = ("const HIST={a:{c:%s},b:{c:%s},c:{c:[1,2,3]}};" % (json.dumps(up), json.dumps(turn)) + fn
          + "console.log(JSON.stringify([scrPat('a','brk'),scrPat('b','turn'),scrPat('a','turn'),scrPat('c','brk')]))")
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert out == [True, True, False, False]
    lab = open("tools/lab_screen_hist.py").read()
    assert '"brk"' in lab and '"pull"' in lab and '"turn"' in lab
    assert "['brk'," in HTML and "['pull'," in HTML and "['turn'," in HTML


def test_signal_card_scenarios_and_source_warning():
    a = HTML.index("function sigAge(")
    seg = HTML[a:HTML.index("function openStock(", a)]
    assert "source_check||{}).mismatch" in seg and "bad=mm.find(m=>m.symbol===s)" in seg
    assert "row('السيناريوهات',scn)" in seg and "v5.px_lo" in seg and "v5.px_hi" in seg
    assert "risks.map(esc)" not in seg and "esc(ok)" not in seg   # numbers carry markup, so only the tip text is escaped


def test_home_scanner_lists_breakouts_by_forecast_rank():
    a = HTML.index("function dashScan(")
    seg = HTML[a:HTML.index("document.addEventListener('click',e=>{const b=e.target.closest&&e.target.closest('[data-scan]')", a)]
    assert "scrPat(s,'brk')" in seg and "rk.get(x)-rk.get(y)" in seg and "SCRH.conds.brk" in seg and "قبل العمولة" in seg
    assert "${dashMonth(T)}${dashScan(T)}" in HTML and "store.set('st_f',b.dataset.scan)" in HTML


def test_signal_card_lists_todays_indicator_events_both_ways():
    import re
    run = open("run.py").read()
    assert 'snap["ev"] = [[k, NAMES[k][0]]' in run and 'snap["bev"] = [[k, NAMES[k][0]]' in run
    assert re.search(r"^from engine\.features import NAMES$", run, re.M)
    a = HTML.index("function sigEv(")
    seg = HTML[a:HTML.index("function sigCard(", a)]
    assert "sel.includes(k)?'✔ '" in seg and "فيه إشارات في الاتجاهين" in seg
    assert "row('إشارات فنية',sigEv(S))" in HTML


def test_r2515_breakout_in_top20_is_info_only():
    s = HTML
    assert "const FCBRK={m:2.06,top10:1.27,better:6,of:8,drop:12.6,drop10:10.1" in s
    assert "${fcBrkChip(x,h)}${fcRiskChip(x,h)}" in s
    assert "مش بيغيّره" in s  # the note says it does not change the ranking
    # the chip only shows for the 5-session list and the top 20
    i = s.index("function fcBrkChip")
    assert "h!=='5'||!x||x.rank>20" in s[i:i + 200]


def test_r2516_signal_card_mentions_top20_breakout():
    s = HTML
    i = s.index("function sigCard")
    body = s[i:i + 4000]
    assert "const bk=!!(x&&x.rank<=20&&HIST&&scrPat(s,'brk'))" in body
    assert "if(bk)why.push(" in body and "if(bk)risks.push(" in body


def test_r2517_breakout_edge_said_to_be_an_up_market_one():
    s = HTML
    assert "up:2.33,up10:1.24,dn:1.03,dn10:1.33,dnLoss:3" in s
    assert "function fcBear(){return !!(typeof DATA!=='undefined'&&DATA&&DATA.regime==='bear')}" in s
    assert "if(bk&&fcBear())risks.push(" in s
    assert "الميزة دي كانت لما السوق فوق متوسط 50 يوم" in s

"""2.77.0 «اسأل فيلدي عن أي سهم»: the thousand past cases for any ranked stock, with only the two words the test earned."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine import myfield, think

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "docs/index.html").read_text(encoding="utf-8")
LAB = json.loads((ROOT / "docs/myfield_lab.json").read_text(encoding="utf-8"))


def _market(n=40, t=900, seed=1):
    r, idx, out = np.random.default_rng(seed), pd.bdate_range(end="2026-12-27", periods=t), {}
    for k in range(n):
        c = 50 * np.exp(np.cumsum(r.normal(0, 0.008 if k % 2 else 0.04, t)))      # calm and wild stocks
        out[f"S{k}.CA"] = pd.DataFrame({"open": c, "high": c * 1.004, "low": c * 0.996, "close": c, "volume": 1e6}, index=idx)
    return out


def _score(F, seed=2):
    C = pd.DataFrame({s: f["close"] for s, f in F.items()})
    x = pd.DataFrame(np.random.default_rng(seed).normal(size=C.shape), C.index, C.columns).stack()
    x.index.names = ["date", "sym"]
    return x


FP = [{"s": f"S{k}.CA", "rank": k + 1, "px": 1.0, "h5": {"up": 55, "drop": 3}} for k in range(40)]


def test_the_two_words():
    assert [think.third(p) for p in (0.0, 0.5, 1.0)] == [0, 1, 2]
    assert think.ask_level(10, [20, 27], 0.9) == "low" and think.ask_level(10, [20, 27], 0.1) == "mid"    # the forecast's last are never "low"
    assert think.ask_level(35, [20, 27], 0.1) == "high" and think.ask_level(10, None, 0.9) is None


def test_every_ranked_stock_is_answered_and_wild_ones_are_riskier():
    F = _market()
    sc = _score(F)
    lib = think.pack(F, sc, floor=0)
    assert lib["n"] > think.pack(F, sc)["n"]                        # all places, not only the forecast's best
    think.save(lib, "/tmp/ask277.json.gz")
    lab = {"ask": think.study_ask(F, sc, start="2024-06-01") or {"cuts": [10, 25]}}
    a = myfield.ask("2026-12-27", FP, [{"s": "S0.CA", "beat": 61.2}], F, think.load("/tmp/ask277.json.gz"), lab, True)
    assert set(a["s"]) == set(F) and a["of"] == 40 and a["down"] is True and a["s"]["S0.CA"]["b"] == 61 and "b" not in a["s"]["S1.CA"]
    assert a["s"]["S0.CA"]["z"] == 2 and a["s"]["S39.CA"]["z"] == 0
    w = [x["w"] for s, x in a["s"].items() if int(s[1:-3]) % 2 == 0]
    c = [x["w"] for s, x in a["s"].items() if int(s[1:-3]) % 2]
    assert np.mean(w) > np.mean(c) + 10
    assert "NaN" not in json.dumps(a) and len(json.dumps(a)) < 20000


def test_silent_without_its_library_or_its_test():
    F = _market(n=22, t=300)
    assert myfield.ask("2026-12-27", FP, [], F, None, LAB, False) is None
    assert myfield.ask("2026-12-27", FP, [], F, {"n": 60000}, {}, False) is None


def test_asking_changes_no_pick():
    a = json.dumps([FP[0], FP[1]])
    myfield.ask("2026-12-27", FP, [], {}, None, LAB, False)
    assert json.dumps([FP[0], FP[1]]) == a and "ask(" not in (ROOT / "engine/myfield.py").read_text(encoding="utf-8").split("def update(")[1]


def test_the_shipped_test_earned_the_words():
    y = LAB["ask"]
    for p in ("seen", "sealed"):
        assert y[p]["was"][2] - y[p]["was"][0] >= 8 and y[p]["was"] == sorted(y[p]["was"]) and y[p]["t"] > 2 and y[p]["diff"] >= 0.5
    assert think.load(str(ROOT / "data/myfield_ask_cases.json.gz"))["n"] >= 20000
    assert "docs/myfield_ask.json" in (ROOT / ".github/workflows/signals.yml").read_text(encoding="utf-8")
    assert "data/myfield_ask_cases.json.gz" in (ROOT / ".github/workflows/research.yml").read_text(encoding="utf-8")


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_the_page_answers():
    i = PAGE.index("const MFRISK=")
    src = PAGE[i:PAGE.index("function mfCard(x,main){", i)]
    i = PAGE.index("let MFA=null")
    src += PAGE[i:PAGE.index("function myField(){", i)]
    D = {"date": "2026-12-27", "n": 1000, "of": 142, "down": True, "words": {"con": myfield.AGAINST, "pro": myfield.FOR}, "test": LAB["ask"], "s": {
        "A.CA": {"r": 5, "px": 2, "z": 2, "k": "low", "h": [41, 26, -1.2, -11, 8], "w": 19, "c": 1.0, "kinds": ["calm"], "b": 61},
        "B.CA": {"r": 120, "px": 9, "z": 0, "k": "high", "h": [37, 39, -2.1, -14, 10.6], "w": 34, "c": 1.5, "kinds": ["wild", "thin"]},
        "P.CA": {"r": 1, "px": 34, "z": 2, "k": "mid", "h": [44, 29, -0.8, -11, 10], "w": 23, "c": 1.5, "kinds": []}}}
    js = ("const L=x=>String(x),f=x=>String(x),num=x=>String(x),esc=x=>String(x),tk=x=>String(x).replace('.CA',''),sgp=(v,d)=>(v>0?'+':'')+v.toFixed(d)+'%',"
          "livePrice=(s,p)=>p,arName=()=>'',name=s=>'اسم '+s,renderDash=()=>{},getJSON=()=>new Promise(()=>{});let st={};const store={get:(k,d)=>k in st?st[k]:d,set:(k,v)=>{st[k]=v}};"
          "const fills=()=>[{sym:'B'},{sym:'A.CA',sell:3},{sym:'B.CA'}];"
          "const MF={today:{date:'2026-12-27',main:{s:'P.CA',pro:['سبب'],con:['عيب'],think:{n:1000,risk:'high',h:{'10':{up:41,bad:33,avg:-1.4,lo:-13,hi:9}}}}},lab:{sealed_from:'2024-01-01'}};"
          + src + "const D=" + json.dumps(D, ensure_ascii=False) + """;
const none=mfAsk();MFA=D;const e=mfAsk();st.mf_ask='A.CA';const a=mfAsk();
console.log(JSON.stringify({none,e,a,b:mfAskCard('B.CA',D),p:mfAskCard('P.CA',D),z:mfAskCard('Z.CA',D)}))""")
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    assert o["none"] == "" and o["e"].count("<option") == 4 and o["e"].count("mfab") == 1 and "mfcs" not in o["e"]     # only what he still holds
    assert "من التلت القوي" in o["a"] and "خطره أقل من غيره" in o["a"] and "61%" in o["a"] and "مش ضمان" in o["a"] and 'value="A.CA" selected' in o["a"]
    assert "من التلت الضعيف" in o["b"] and "معاك" in o["b"] and "راجع وقفك" in o["b"] and o["b"].count("تداوله قليل") == 1
    assert "خطر عالي" in o["p"] and ">33<" in o["p"] and "خطره زي غيره" not in o["p"] and "الأساسي" in o["p"]      # a pick says here what it says above
    assert "ما يقدرش يحكم" in o["z"] and not re.search(r"undefined|NaN", r.stdout)

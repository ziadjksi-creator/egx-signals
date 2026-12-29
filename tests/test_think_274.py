"""2.74.0 فيلدي بيفكر ألف مرة: the thousand past cases beside a pick, the nightly second look at every past pick, and the honest record."""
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


def _market(n=40, t=900, seed=1, end="2026-12-27"):
    r = np.random.default_rng(seed)
    idx = pd.bdate_range(end=end, periods=t)
    out = {}
    for k in range(n):
        vol = 0.008 if k % 2 else 0.035                                   # calm and wild stocks
        c = 50 * np.exp(np.cumsum(r.normal(0, vol, t)))
        out[f"S{k}.CA"] = pd.DataFrame({"open": c, "high": c * 1.004, "low": c * 0.996, "close": c, "volume": 1e6}, index=idx)
    return out


def _score(F, seed=2, peek=0.0):
    C = pd.DataFrame({s: d["close"] for s, d in F.items()})
    S = pd.DataFrame(np.random.default_rng(seed).normal(0, 1, C.shape), C.index, C.columns)
    return (S + peek * (C.shift(-11) / C.shift(-1) - 1).fillna(0) * 40).stack().rename_axis(["date", "sym"])


def test_when_a_pick_is_let_go():
    good = [0.9] * 20
    assert think.leave(good[:4]) is None and think.leave([0.1] * 4) is None     # nothing before five sessions
    assert think.leave([0.1] * 5) == (5, "rank") and think.leave(good[:6] + [0.49]) == (7, "rank")
    assert think.leave(good[:14]) is None and think.leave(good[:15]) == (15, "max")
    assert think.leave([None] * 9) is None                                       # a night it was not ranked decides nothing


def test_a_hole_in_the_feed_is_not_a_session():
    F = _market(n=20, t=200)
    d = F["S0.CA"].index[150]
    for k in range(3, 20):
        F[f"S{k}.CA"] = F[f"S{k}.CA"].drop(d)
    P = think.panels(F)
    assert d not in P["close"].index and len(P["close"]) == 199


def test_the_library_round_trip_and_an_honest_risk(tmp_path):
    F = _market()
    lib0 = think.pack(F, _score(F))
    p = tmp_path / "c.json.gz"
    assert think.stale(str(p), "2026-12-27") is True
    think.save(lib0, str(p))
    lib = think.load(str(p))
    assert lib["X"].shape == (lib["n"], 8) and lib["Y"].shape == (lib["n"], 3) and lib["n"] >= 5 * think.N
    assert think.stale(str(p), "2026-12-28") is False and think.stale(str(p), "2027-01-10") is True
    t = think.tonight(lib, F, {f"S{k}.CA": k + 1 for k in range(40)}, ["S0.CA", "S1.CA", "NO.CA"], cuts=[10, 25])
    assert set(t) == {"S0.CA", "S1.CA"} and t["S0.CA"]["n"] == 1000
    w, c = t["S0.CA"]["h"]["10"], t["S1.CA"]["h"]["10"]
    assert w["bad"] > c["bad"] + 10 and t["S0.CA"]["risk"] == "high" and w["lo"] < c["lo"]      # the wild one is told as the riskier one
    assert think.tonight(None, F, {"S0.CA": 1}, ["S0.CA"]) == {} and think.load(str(tmp_path / "x")) is None


def test_the_study_knows_a_forecast_from_luck():
    F = _market(n=40, t=1900, seed=5)
    good, luck = think.study(F, _score(F, peek=1.0)), think.study(F, _score(F))
    g = {r["k"]: r for r in good["hold"]}
    assert set(g) == {"long", "review", "fix5", "fix10", "fix15", "half"} and g["fix10"]["sealed"]["x"] > 1 and g["fix10"]["seen"]["t"] > 3
    z = {r["k"]: r for r in luck["hold"]}
    assert z["fix10"]["sealed"]["x"] < 1 and abs(z["review"]["seen"]["held"] - 6) < 3        # a random ranking is left early
    h = luck["honest"]["sealed"]
    assert h["was"][2] > h["was"][0] and abs(h["said"][2] - h["was"][2]) < 15
    json.dumps(good)


def _days(n, step=1):
    return [str(d.date()) for d in pd.bdate_range(end="2026-12-27", periods=n)][::step]


def test_every_past_pick_is_looked_at_again():
    F = _market(n=30, t=120)
    s = [str(d.date()) for d in F["S0.CA"].index]
    st = {"days": [{"date": s[-9], "main": {"s": "S1.CA", "px": 1}, "backup": {"s": "S2.CA", "px": 1}}]}

    def night(i, p1, p2):
        r = {f"S{k}.CA": [0, 0, 0, 0, 0, k + 5] for k in range(3, 30)}
        r["S1.CA"], r["S2.CA"] = [0, 0, 0, 0, 0, p1], [0, 0, 0, 0, 0, p2]
        return {"date": s[i], "p": r}
    cut = lambda i: {k: f.iloc[: len(f) + i + 1] for k, f in F.items()}  # noqa: E731
    myfield.follow(st, [night(-9, 1, 2)], cut(-9))
    assert st["days"][0]["main"]["f"] == {"act": "wait"}
    for i in range(-8, -3):
        myfield.follow(st, [night(i, 1, 28)], cut(i))                     # the ranking of older nights is gone from the file by then
    m, b = st["days"][0]["main"]["f"], st["days"][0]["backup"]["f"]
    assert m["act"] == "hold" and m["held"] == 4 and b["act"] == "sell" and b["why"] == "rank" and "dout" not in b
    f1 = F["S1.CA"].iloc[-8]
    assert abs(m["in"] - (f1["high"] + f1["low"] + f1["close"]) / 3) < 0.01 and m["net"] < (m["out"] / m["in"] - 1) * 100     # the cost is taken
    myfield.follow(st, [night(-3, 1, 28)], cut(-3))
    b = st["days"][0]["backup"]["f"]
    assert b["act"] == "done" and b["held"] == 5 and b["dout"] == s[-3]
    myfield.follow(st, [night(-2, 1, 1)], cut(-2))
    assert st["days"][0]["backup"]["f"] == b                               # a finished pick is not touched again
    r = myfield.fair_record(st)
    assert r["main"]["open"] == 1 and r["main"]["done"] == 0 and r["backup"]["done"] == 1 and r["backup"]["done_net"] == b["net"]
    json.dumps(st)


def test_a_pick_nobody_could_buy_is_not_counted():
    F = _market(n=30, t=120)
    s = F["S1.CA"].index
    F["S1.CA"] = F["S1.CA"].drop(s[-1])
    st = {"days": [{"date": str(s[-2].date()), "main": {"s": "S1.CA", "px": 1}, "backup": {"s": "S2.CA", "px": 1}}]}
    myfield.follow(st, [], F)
    assert st["days"][0]["main"]["f"]["act"] == "none" and myfield.fair_record(st)["main"] == {"done": 0, "open": 0}


def test_for_and_against_come_from_numbers_and_choose_nothing():
    x = {"why": ["الأول في ترتيب توقع الخمس جلسات من 142 سهم"], "beat": 63}
    t = {"n": 1000, "risk": "high", "h": {"5": {"bad": 30}, "10": {"avg": -1.4}}}
    w = myfield.weigh(x, ["thin", "wild"], t, 1.47, True)
    assert len(w["pro"]) == 2 and any("30 من كل 100" in c for c in w["con"]) and sum("تداوله قليل" in c for c in w["con"]) == 1
    fp = [{"s": f"S{k}.CA", "rank": k + 1, "px": 1.0, "h5": {"up": 55, "drop": 3}} for k in range(40)]
    F, lib = _market(), None
    a = myfield.update({}, "2026-12-27", fp, [], F)["today"]
    lib = think.pack(F, _score(F))
    lib["X"], lib["Y"] = np.zeros((lib["n"], 8), np.float32), np.full((lib["n"], 3), -20, np.float32)   # every past case lost 20%
    b = myfield.update({}, "2026-12-27", fp, [], F, lib=lib, lab={"cuts": [5, 10]})["today"]
    assert b["main"]["think"]["h"]["10"]["bad"] == 100 and b["main"]["risk" if "risk" in b["main"] else "think"]["risk"] == "high"
    assert [a[r]["s"] for r in ("main", "backup")] == [b[r]["s"] for r in ("main", "backup")]


def test_the_evening_message_tells_what_to_sell_and_the_thousand():
    import run
    th = {"n": 1000, "h": {"10": {"up": 41, "bad": 33}}}
    mf = {"today": {"date": "2026-12-27", "main": {"s": "A.CA", "px": 10.0, "h5": {"up": 58}, "think": th}, "backup": {"s": "B.CA", "px": 5.0}},
          "days": [{"date": "2026-12-20", "main": {"s": "C.CA", "f": {"act": "sell"}}, "backup": {"s": "D.CA", "f": {"act": "hold"}}}]}
    b = run.myfield_alert(mf, "2026-12-27", "closed")[0]["body"]
    assert b.startswith("🔔 وقت بيع اختيار قديم: C.") and "33 خسروا 5% أو أكتر" in b and "مش مضمون" in b and "D" not in b


def test_the_files_are_there_and_kept_by_the_nightly_run():
    lib, lab = think.load(str(ROOT / "data/myfield_cases.json.gz")), json.loads((ROOT / "docs/myfield_lab.json").read_text(encoding="utf-8"))
    assert lib["n"] >= 20000 and len(lab["cuts"]) == 2 and {r["k"] for r in lab["hold"]} >= {"review", "fix5", "half"}
    y = (ROOT / ".github/workflows/research.yml").read_text(encoding="utf-8")
    assert "docs/myfield_lab.json" in y and "data/myfield_cases.json.gz" in y
    r = (ROOT / "research_run.py").read_text(encoding="utf-8")
    assert r.index("think.study(frn") < r.index("fkeep = None")


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_the_page_draws_it():
    i = PAGE.index("const MFRISK=")
    src = PAGE[i:PAGE.index("function mfCard(x,main){", i)]
    j = PAGE.index("const MFACT=")
    src += PAGE[j:PAGE.index("function mfStatus(p){", j)]
    j = PAGE.index("const MFKEEP=")
    src += PAGE[j:PAGE.index("function mfHold(S,T){", j)]
    lab = json.loads((ROOT / "docs/myfield_lab.json").read_text(encoding="utf-8"))
    js = ("const L=x=>String(x),num=x=>String(x),esc=x=>String(x),sgp=(v,d)=>(v>0?'+':'')+v.toFixed(d)+'%',symB=s=>s,store={get:()=>''},nthSess=()=>'2026-12-28',fcDate=x=>x,mfStatus=()=>'',liveF=()=>null,liveDay=()=>'',liveAct=()=>'';let MF=null;"
          + src + "const LAB=" + json.dumps(lab, ensure_ascii=False) + """;
const out=[mfCases({think:{n:1000,risk:'high',h:{'10':{up:41,bad:33,avg:-1.4,lo:-13.5,hi:9.5}}}}),mfCases({}),mfWeigh({pro:['أ'],con:['ب','ج']},1),mfWeigh({why:['س']},1),mfWeigh({},0),
 mfTrack({s:'A',f:{act:'sell',net:5.4,mk:1.4}},1),mfTrack({s:'A',f:{act:'wait'}},1),mfTrack({s:'A'},0),mfSum({main:{done:1,open:2,done_up:1,done_net:2.8,done_mk:1.9,open_up:1,open_net:-1,open_mk:0.5}}),mfSum(null),mfKeep(LAB,{date:'2026-12-27'}),mfProof(LAB),mfProof(null)];
console.log(JSON.stringify(out))""")
    o = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=60)
    assert o.returncode == 0, o.stderr
    h = json.loads(o.stdout)
    assert "خطر عالي" in h[0] and ">26<" in h[0] and h[1] == "" and "اللي معاه 1 واللي ضده 2" in h[2] and "س" in h[3] and h[4] == ""
    assert "بيعه الجلسة الجاية" in h[5] and "+5.4%" in h[5] and "يتشري الجلسة الجاية" in h[6] and "لسه" in h[7]
    assert "اتباع 1" in h[8] and "بدري نحكم" in h[8] and "أول نتيجة" in h[9]
    assert "بيعه" in h[10] and h[10].count("mfkr") >= 6 and "مش مضمون" in h[11] and h[12] == ""
    assert not re.search(r"undefined|NaN", "".join(h))

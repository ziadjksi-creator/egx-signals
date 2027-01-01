"""2.92.0: one night gives one answer; the picks are checked after every run; and the owner chooses the team's track."""
import datetime as dt
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine import employee_life, forecast, pickcheck, pickstudy, shady_mind

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "docs/index.html").read_text(encoding="utf-8")
RUN = (ROOT / "run.py").read_text(encoding="utf-8")


def test_a_night_is_settled_from_three_oclock():
    at = lambda s: dt.datetime.fromisoformat(s)
    t = {"date": "2026-12-29", "preds": [1]}
    late, next_day = at("2026-12-29T23:50+02:00"), at("2026-12-30T05:40+02:00")
    assert forecast.settled(dict(t, at="2026-12-29T15:02+02:00"), "2026-12-29", late)
    assert not forecast.settled(dict(t, at="2026-12-29T14:52+02:00"), "2026-12-29", late)            # a first look, before the prices were final
    assert forecast.settled(dict(t, at="2026-12-30T05:40+02:00"), "2026-12-29", next_day)            # first worked out the next morning
    assert forecast.settled(t, "2026-12-29", next_day) and not forecast.settled(t, "2026-12-29", late)
    assert not forecast.settled(dict(t, at="2026-12-29T15:02+02:00"), "2026-12-30", next_day)        # a new session: a new night
    assert not forecast.settled({}, "2026-12-29", late) and not forecast.settled(None, "2026-12-29", late)


def test_a_retrain_does_not_book_a_settled_night_again():
    P = lambda a, b: [{"s": s, "px": 10, "rank": k + 1, "h1": {}, "h5": {}} for k, s in enumerate((a, b))]
    st = forecast.log({}, "2026-12-29", P("A", "B"), stamp="m1", on=True)
    st["tonight"] = {"date": "2026-12-29", "preds": P("A", "B"), "model_gen": "m1", "at": "2026-12-29T15:02+02:00"}
    assert forecast.settled(st["tonight"], "2026-12-29", dt.datetime.fromisoformat("2026-12-29T23:50+02:00"))
    st = forecast.log(st, "2026-12-29", st["tonight"]["preds"], stamp=st["tonight"]["model_gen"], on=True)          # as run.py calls it, whatever model is on file
    assert "re" not in st["days"][0] and st["days"][0]["p"]["A"][5] == 1
    assert 'fst["tonight"]["preds"] if told_ else forecast.today(' in RUN and 'fst["tonight"].get("model_gen") if fp_ else' in RUN and 'nst["tonight"]["preds"] if told_' in RUN
    assert RUN.count('"at": cairo_now.isoformat(timespec="minutes")') == 2


def _world():
    idx = pd.bdate_range(end="2026-12-28", periods=60, freq="C", weekmask="Sun Mon Tue Wed Thu")
    F = {f"{s}.CA": pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1e6}, index=idx)
         for s, c in (("UP", 10 * 1.01 ** np.arange(60)), ("DN", 10 * 0.99 ** np.arange(60)), ("AA", np.full(60, 10.)), ("BB", np.full(60, 20.)))}
    d = [str(x.date()) for x in idx]

    def f(s, i, act="hold", out=59):
        c = F[s]["close"]
        return {"act": act, "din": d[i + 1], "cost": 1.0, "in": round(float(c.iloc[i + 1]), 3), "out": round(float(c.iloc[out]), 3), "held": out - i - 1, "mk": 0.5,
                "net": round((float(c.iloc[out]) / float(c.iloc[i + 1]) - 1) * 100 - 1, 2), **({"dout": d[out], "why": "rank"} if act == "done" else {})}
    a, b, y = f("UP.CA", 45, "done", 55), f("DN.CA", 46), f("AA.CA", 57)
    pc = {x: .9 for x in d[46:54]}
    mf = {"today": {"date": d[-1], "main": {"s": "AA.CA"}, "backup": {"s": "BB.CA"}},
          "days": [{"date": d[45], "main": {"s": "UP.CA", "f": a}, "backup": {"s": "ZZ.CA", "f": {"act": "none"}}}, {"date": d[46], "main": {"s": "DN.CA", "f": b}, "backup": {"s": "AA.CA", "f": y | {"act": "none"}}}],
          "record": {"fair": {"main": {"done": 1, "done_net": a["net"]}, "backup": {"done": 0}}}}
    mf["days"][1]["backup"] = {"s": "ZZ.CA", "f": {"act": "none"}}
    dst = {"today": {"date": d[-1], "on": False, "two": [{"s": "AA.CA"}, {"s": "BB.CA"}]},
           "book": [{"d": d[45], "s": "UP.CA", "role": "two", "f": dict(a), "pc": dict(pc, **{d[54]: .3})}, {"d": d[46], "s": "DN.CA", "role": "two", "f": dict(b), "pc": {x: .9 for x in d[47:]}},
                    {"d": d[57], "s": "AA.CA", "role": "two", "f": dict(y), "pc": {d[58]: .9}}]}
    fst = {"tonight": {"date": d[-1], "at": d[-1] + "T15:02+02:00", "preds": [{"s": s, "rank": k + 1} for k, s in enumerate(("AA.CA", "BB.CA", "UP.CA"))]}}
    return F, d, mf, dst, fst


LAB = {"age": {"sealed": {"net": [-1.4, -0.8, -0.4, 0, 0.2, 0.5, 0.8, 1, 1.3, 1.6, 2, 2.3, 2.7]}}}


def test_the_check_grades_the_picks_and_finds_nothing_wrong_in_a_true_book():
    F, d, mf, dst, fst = _world()
    r = pickcheck.update({}, d[-1], mf, dst, fst, F, LAB)
    p = r["picks"]
    assert (p["judged"], p["right"], p["wrong"], p["young"]) == (2, 1, 1, 1) and r["bad"] == 0, [c for c in r["checks"] if c["bad"]]
    assert [x["g"] for x in r["rows"]] == ["young", "wrong", "right"] and r["rows"][0]["usual"] == -0.8
    assert any("بدري" in x for x in r["notes"]) and any("للمتابعة" in x for x in r["notes"])
    assert r["told"][d[-1]]["مقارناتي"] == ["AA.CA", "BB.CA"] and len(r["checks"]) == 10


def test_the_check_names_what_is_not_so():
    F, d, mf, dst, fst = _world()
    ok = pickcheck.update({}, d[-1], mf, dst, fst, F, LAB)
    bad = lambda r: {c["k"] for c in r["checks"] if c["bad"]}
    x = json.loads(json.dumps(dst))
    x["today"]["two"][1]["s"] = "UP.CA"                                          # the night's answer changed after it was told
    assert bad(pickcheck.update(json.loads(json.dumps(ok)), d[-1], mf, x, fst, F, LAB)) == {"told", "first"}
    x = json.loads(json.dumps(dst))
    x["book"][1]["pc"][d[-2]] = .2                                               # it fell out of the better half and is still held
    assert bad(pickcheck.update({}, d[-1], mf, x, fst, F, LAB)) == {"rule"}
    y = json.loads(json.dumps(mf))
    y["days"][0]["main"]["f"].update(net=9.9)                                    # a finished trade whose number moved, and no longer follows from its prices
    assert bad(pickcheck.update(json.loads(json.dumps(ok)), d[-1], y, dst, fst, F, LAB)) >= {"net", "final", "sums"}
    y = json.loads(json.dumps(mf))
    y["today"]["date"] = d[-2]
    assert "fresh" in bad(pickcheck.update({}, d[-1], y, dst, fst, F, LAB))


def test_the_check_sees_the_picks_only_the_field_has():
    F, d, mf, dst, fst = _world()
    own = {"s": "BB.CA", "f": {"act": "sell", "why": "rank", "din": d[47], "cost": 1.0, "in": 20.0, "out": 20.0, "held": 12, "mk": 0.5, "net": -1.0}, "pc": {x: .9 for x in d[47:59]} | {d[59]: .2}}
    mf["days"].append({"date": d[46], "main": own})
    ok = pickcheck.update({}, d[-1], mf, dst, fst, F, LAB)
    rule = lambda r: next(c for c in r["checks"] if c["k"] == "rule")
    assert ok["told"][d[-1]]["البيع"] == ["BB.CA"] and ok["bad"] == 0 and rule(ok)["n"] == 4
    own["f"]["act"] = "hold"                                                     # the sale was told, and then taken back
    r = pickcheck.update(json.loads(json.dumps(ok)), d[-1], mf, dst, fst, F, LAB)
    assert {c["k"] for c in r["checks"] if c["bad"]} == {"told", "rule"}


def _tab(effect=0.0, last=True, n=1600):
    r = np.random.default_rng(3)
    day = pd.bdate_range("2019-01-01", periods=n)
    feats = [k for k in pickstudy.Q if k != "lead"]
    X = r.uniform(-.5, .5, (n, len(feats) + 1))
    x = r.normal(1, 8, n)
    hit = X[:, feats.index("liq")] > 1 / 6
    x[hit & (np.ones(n, bool) if last else np.arange(n) < 1000)] += effect
    return {"cols": ["d", "net", "x", *feats, "lead", "again", "second"], "seal": str(day[1000].date()), "made": "2026-12-27",
            "rows": [[str(day[i].date()), round(x[i] + .5, 2), round(x[i], 2), *map(float, X[i]), int(i % 7 == 0), i % 2] for i in range(n)]}


def test_a_question_is_opened_on_the_sealed_nights_only_after_it_passed():
    none = [pickstudy.ask(_tab(), q) for q in pickstudy.ASK]
    assert sum(r["res"] != "no" for r in none) <= 1 and all("sealed" not in r for r in none if r["res"] == "no") and pickstudy.BAR > 3.2
    yes, gone = pickstudy.ask(_tab(4), "liq:hi"), pickstudy.ask(_tab(5, last=False), "liq:hi")
    assert yes["res"] == "yes" and yes["sealed"]["diff"] > 2 and gone["res"] == "gone"
    assert "أحسن" in pickstudy.say(yes) and "ما ثبتش" in pickstudy.say(gone) and "ما بيفرقش" in pickstudy.say(none[0])
    st, tab, seen = None, _tab(4), []
    while pickstudy.left(st):
        st, new = pickstudy.step(st, tab, "2026-12-29T12:00+00:00")
        seen += [r["q"] for r in new]
    assert seen == pickstudy.ASK and len(set(seen)) == len(seen) and pickstudy.step(st, tab, "x")[1] == [] and all(r["w"] for r in st["rows"])


def test_the_table_holds_only_what_was_known_on_the_night(tmp_path):
    from engine import nextday
    r, idx, F = np.random.default_rng(5), pd.bdate_range(end="2026-12-28", periods=420), {}
    for k in range(40):
        c = 50 * np.exp(np.cumsum(r.normal(0, .015, 420)))
        F[f"S{k}.CA"] = pd.DataFrame({"open": c, "high": c * 1.004, "low": c * .996, "close": c, "volume": 1e6 * (1 + k % 5)}, index=idx)
    X = nextday.features(F)
    score = pd.Series(r.normal(size=len(X)), index=X.index)
    a = pickstudy.pack(F, score, X)
    cut = {s: f.iloc[:-20] for s, f in F.items()}
    Xc = nextday.features(cut)
    b = pickstudy.pack(cut, score[score.index.isin(Xc.index)], Xc)
    A, B = {(x[0], x[-1]): x for x in a["rows"]}, {(x[0], x[-1]): x for x in b["rows"]}
    both = [k for k in B if k in A]
    assert len(both) > 100 and all(np.allclose([z or 0 for z in A[k][3:]], [z or 0 for z in B[k][3:]], atol=2e-3) for k in both)
    p = str(tmp_path / "h.gz")
    pickstudy.save(p, a)
    assert pickstudy.load(p) == json.loads(json.dumps(a)) and not pickstudy.stale(p, a["made"]) and pickstudy.stale(p, "2027-03-01") and pickstudy.load(str(tmp_path / "x")) is None


def test_the_owners_switch_moves_the_team(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    (tmp_path / "data").mkdir()
    docs.mkdir()
    (docs / "employee.json").write_text(json.dumps({"xp": 1, "taught_ids": []}), encoding="utf-8")
    pickstudy.save(str(tmp_path / "data/pick_history.json.gz"), _tab())
    box = []
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setattr(shady_mind, "inbox", lambda *a, **k: list(box))
    monkeypatch.setattr(shady_mind, "issue_inbox", lambda: [])
    now = dt.datetime(2026, 12, 29, 10, 0, tzinfo=dt.timezone.utc)
    st = employee_life.track_round(str(docs), now=now)                             # he asked for the second track in the chat
    assert st["track"]["k"] == 2 and len(json.loads((docs / "pickstudy.json").read_text())["rows"]) == pickstudy.PER_ROUND and st["shift"]["last_round"]
    box.append({"id": "a", "text": "[الفريق] مسار 1"})
    assert employee_life.track_round(str(docs), now=now) is None                   # the usual round follows
    e = json.loads((docs / "employee.json").read_text())
    assert e["track"] == {"k": 1, "at": "2026-12-29", "by": "app"} and "المسار العادي" in e["today"]["log"][-1]["text"] and not e.get("curiosity")
    assert employee_life.track_round(str(docs), now=now) is None and len(json.loads((docs / "pickstudy.json").read_text())["rows"]) == pickstudy.PER_ROUND
    box.append({"id": "b", "text": "[الفريق] مسار 2"})
    for _ in range(40):
        if employee_life.track_round(str(docs), now=now) is None:
            break
    assert not pickstudy.left(json.loads((docs / "pickstudy.json").read_text()))   # all asked: the usual rounds come back by themselves
    e = json.loads((docs / "employee.json").read_text())
    assert e["track"]["k"] == 2 and "خلصنا" in e["today"]["log"][-1]["text"]
    assert not shady_mind.TRACK_RE.match("[الفريق] مسار 3") and not shady_mind.TRACK_RE.match("مسار 1 احسن")
    s = (ROOT / "shady_round.py").read_text(encoding="utf-8")
    assert s.index("track_round(") < s.index("fetch_universe(") and "docs/pickstudy.json" in (ROOT / ".github/workflows/shady.yml").read_text()
    assert "docs/pickcheck.json" in (ROOT / ".github/workflows/signals.yml").read_text() and "data/pick_history.json.gz" in (ROOT / ".github/workflows/research.yml").read_text()


def test_nothing_that_picks_reads_the_check_or_the_study():
    for f in (ROOT / "engine").glob("*.py"):
        if f.name not in ("pickcheck.py", "pickstudy.py", "employee_life.py"):
            assert not re.search(r"import .*\b(pickcheck|pickstudy)\b", f.read_text(encoding="utf-8")), f.name
    assert RUN.index("pickcheck.update(") > RUN.index("world.update(") and len(re.findall(r"\bpst_\b", RUN)) == 2


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_the_page_shows_the_choice_as_his():
    i = PAGE.index("let PK=null")
    src = PAGE[i:PAGE.index("function duDot()", i)]
    F, d, mf, dst, fst = _world()
    pk = pickcheck.update({}, d[-1], mf, dst, fst, F, LAB, at="2026-12-29T15:05+00:00")
    js = ("const L=x=>String(x),num=x=>String(x),esc=x=>String(x),sgp=(v,d)=>v==null?'—':(v>0?'+':'')+v.toFixed(d)+'%',symB=s=>s,fcShort=x=>x,buzz=()=>{},CURV='home',getJSON=()=>new Promise(()=>{});let M={},SENT=[],BTN=[];"
          "const store={get:(k,x)=>k in M?M[k]:x,set:(k,v)=>{M[k]=v}},jlist=k=>JSON.parse(store.get(k,'[]')),sendTask=t=>SENT.push(t),renderDuo=()=>{};let EMP={track:{k:2},team:{goal:{pct:18}},today:{log:[{text:'فحص فكرة'}]}};"
          "const box={innerHTML:'',querySelectorAll:()=>BTN},$=()=>box;" + src + "const P=" + json.dumps(pk, ensure_ascii=False) + """;
const o=[teamTracks()];PK=P;PKR={date:'2026-12-30',right:['أ'],wrong:['ب'],fixed:['ج'],notes:[]};PKS={rows:[{q:'liq:hi',w:'تداوله أكبر',res:'yes',sealed:{up:60,up0:50}},{q:'x',res:'no'}],of:47,n:1568,from:'2019-01-02'};o.push(teamTracks(),duCheck());
BTN=[{dataset:{track:'1'}},{dataset:{track:'2'}}];pkBind();M.pending_sends=JSON.stringify([{text:'[الفريق] مسار 2'},{text:'[نادر] x'}]);BTN[0].onclick({stopPropagation(){}});o.push(box.innerHTML,JSON.stringify(SENT),M.pending_sends);
EMP.track.k=1;o.push(teamTracks(),M.trk_want);console.log(JSON.stringify(o))""")
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    assert o[0].count("دوس تختاره") == 1 and "✓ شغال دلوقتي" in o[0] and "6" in o[0]
    assert "مراجعة الصبح" in o[1] and "🔧 اتصلّح" in o[1] and "ثبت منهم 1" in o[1] and "تداوله أكبر" in o[1] and "فحوصات سليمة" in o[1] and "صح" in o[2]
    assert "⏳ مستني الفريق يستلم" in o[3] and "واقفة في المسار ده" in o[3] and o[4] == '["[الفريق] مسار 1"]' and "مسار 2" not in o[5] and "[نادر] x" in o[5]
    assert "⏳" not in o[6].split("radiogroup")[1][:900] and o[7] == "0" and not re.search(r"undefined|NaN|null", "".join(o[:4] + o[6:7]))

"""2.64.0: the page's charts: honest curves, correct indicators, and candles that line up with the closes."""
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
from engine import stock_view  # noqa: E402

PAGE = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
need_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def _cut(a, b):
    i = PAGE.index(a)
    return PAGE[i:PAGE.index(b, i)]


def _node(js):
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@need_node
def test_smooth_curve_passes_through_every_point_and_never_overshoots():
    """A smooth line that bulges past a high or a low would show a price that never traded."""
    rng = np.random.default_rng(3)
    ys = [round(float(v), 1) for v in 50 + np.cumsum(rng.normal(0, 6, 60))]
    xs = [i * 5 for i in range(60)]
    d = _node(_cut("function mcCurve(", "/* a line with holes") + f"console.log(JSON.stringify(mcCurve({xs},{ys})))")
    import re
    pts = [tuple(map(float, p.split(","))) for p in re.findall(r"-?\d+\.\d,-?\d+\.\d", d)]
    assert len(pts) == 1 + 3 * 59
    P0 = pts[0]
    for i in range(59):
        c1, c2, P1 = pts[1 + 3 * i:4 + 3 * i]
        assert P1 == (xs[i + 1], ys[i + 1])
        lo, hi = min(P0[1], P1[1]) - .11, max(P0[1], P1[1]) + .11
        assert lo <= c1[1] <= hi and lo <= c2[1] <= hi                     # control points inside, so the curve is inside
        P0 = P1


@need_node
def test_a_missing_day_breaks_the_line():
    r = _node(_cut("function mcRuns(", "function mcNew(") + "console.log(JSON.stringify(mcRuns([1,2,null,4,5,null,7],i=>i,y=>y)))")
    assert r == [[[0, 1], [1, 2]], [[3, 4], [4, 5]]]


@need_node
def test_indicators_match_the_textbook_formulas():
    rng = np.random.default_rng(7)
    c = pd.Series(np.round(100 * np.exp(np.cumsum(rng.normal(0, .02, 140))), 3))
    r = _node(_cut("function inSma(", "function drawPx(s){") + f"const a={c.tolist()};console.log(JSON.stringify({{s:inSma(a,20),r:inRsi(a,14),m:inMacd(a),b:inBoll(a,20)}}))")
    sma = c.rolling(20).mean()
    assert r["s"][:19] == [None] * 19 and np.allclose(r["s"][19:], sma[19:])
    d = c.diff().fillna(0)
    g, ls = d.clip(lower=0), (-d).clip(lower=0)
    ag, al = g[1:15].mean(), ls[1:15].mean()
    want = [100 - 100 / (1 + ag / al)]
    for i in range(15, 140):                                              # Wilder's smoothing
        ag, al = (ag * 13 + g[i]) / 14, (al * 13 + ls[i]) / 14
        want.append(100 - 100 / (1 + ag / al))
    assert r["r"][13] is None and np.allclose(r["r"][14:], want)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    assert np.allclose(r["m"]["m"][25:], macd[25:])
    sd = c.rolling(20).std(ddof=0)
    assert np.allclose([x[0] for x in r["b"][19:]], (sma - 2 * sd)[19:]) and np.allclose([x[1] for x in r["b"][19:]], (sma + 2 * sd)[19:])


@need_node
def test_treemap_fills_the_box_with_areas_in_proportion():
    v = [40, 22, 17, 9, 6, 3, 2, 1]
    r = _node(_cut("function treemap(", "function heatMap(") + f"console.log(JSON.stringify(treemap({json.dumps([{'v': x} for x in v])},340,400)))")
    area = [q["w"] * q["h"] for q in r]
    assert sum(area) == pytest.approx(340 * 400)
    assert [a / sum(area) for a in area] == pytest.approx([x / sum(v) for x in v])
    assert all(q["l"] >= -1e-6 and q["t"] >= -1e-6 and q["l"] + q["w"] <= 340.001 and q["t"] + q["h"] <= 400.001 for q in r)
    for i, a in enumerate(r):
        for b in r[i + 1:]:
            ox = min(a["l"] + a["w"], b["l"] + b["w"]) - max(a["l"], b["l"])
            oy = min(a["t"] + a["h"], b["t"] + b["h"]) - max(a["t"], b["t"])
            assert ox < 1e-6 or oy < 1e-6                                  # no tile hides another


@need_node
def test_money_chart_starts_at_zero_and_ends_on_the_card_number():
    days = [str(x.date()) for x in pd.bdate_range("2026-12-01", periods=8)]
    js = f"""const D={json.dumps(days)}.map(d=>Date.parse(d+'T12:00:00Z'));let HIST={{x:1}};
      const mktIdx=()=>new Map(D.map((t,i)=>[t,100+i])),startCap=()=>1000,fundSince=(a,b)=>1;
      const fills=()=>[{{sym:'AAA',buy:10,q:50,start:'{days[2]}'}}],pxSeries=()=>D.map((t,i)=>[t,10+i*.1]),netAt=(q,b,p)=>q*(p-b),openEGP=(x,p)=>netAt(x.q,x.buy,p),fillEGP=()=>0;
      """ + _cut("function moneySeries(", "function moneyChart(") + "const r=moneySeries(1030),z=moneySeries(null);HIST=null;console.log(JSON.stringify({r,z,none:moneySeries(1)}))"
    o = _node(js)
    r = o["r"]
    assert o["none"] is None and len(r["t"]) == 7                          # one close before the first buy, then every session
    assert r["me"][0] == r["mk"][0] == r["fu"][0] == 0
    assert r["me"][-1] == pytest.approx(3)                                 # the same total the card shows
    assert o["z"]["me"][1] == pytest.approx(50 * .2 / 1000 * 100)          # 50 shares, 0.20 up on the day


def test_candles_line_up_with_the_closes():
    ix = pd.bdate_range("2026-01-01", periods=200)
    c = np.linspace(5, 25, 200)
    df = pd.DataFrame({"open": c - .1, "high": c + .5, "low": c - .5, "close": c, "volume": np.arange(200) * 1234.0}, index=ix)
    df.iloc[150, df.columns.get_loc("close")] = np.nan                    # a day with no close is in neither file
    h, o = stock_view.history({"X.CA": df})["X.CA"], stock_view.ohlc({"X.CA": df})["X.CA"]
    assert {len(o[k]) for k in "ohlv"} == {130}
    for hi, lo, cl in zip(o["h"], o["l"], h["c"][-130:]):
        assert lo <= cl <= hi and hi - lo == pytest.approx(1, abs=.02)
    json.dumps(o, allow_nan=False)
    assert stock_view.ohlc({"Y.CA": df.iloc[:3], "Z.CA": None}) == {} and stock_view.ohlc(None) == {}


@need_node
def test_during_the_session_each_candle_stays_on_its_own_day():
    """hist.json gets today's unfinished bar, ohlc.json is written after the close: they are joined by date, not by position."""
    ix = pd.bdate_range("2026-11-01", periods=21)
    c = np.arange(10, 31, dtype=float)
    df = pd.DataFrame({"open": c, "high": c + .5, "low": c - .5, "close": c, "volume": c * 100}, index=ix)
    H, O = stock_view.history({"X.CA": df}), stock_view.ohlc({"X.CA": df.iloc[:-1]})
    js = f"const HIST={json.dumps(H)},OHL={json.dumps(O)},Q=()=>null;" + _cut("function pxBars(", "\nfunction inSma(").split("\nconst volTxt")[0] + """
      const h=HIST['X.CA'],t0=Date.parse(h.d0+'T12:00:00Z'),B=pxBars('X.CA');console.log(JSON.stringify(h.c.map((c,i)=>[c,B.get(t0+h.o[i]*864e5)||null])))"""
    r = _node(js)
    assert r[-1] == [30, None] and all(b[2] <= c <= b[1] and b[1] - b[2] == 1 for c, b in r[:-1])


def test_candle_file_is_published_and_the_page_survives_without_it():
    wf = (ROOT / ".github" / "workflows" / "signals.yml").read_text(encoding="utf-8")
    assert "docs/ohlc.json" in wf and "ohlc.json" in (ROOT / "run.py").read_text(encoding="utf-8")
    body = _cut("function drawPx(s){", "\n/* 2.5.0")
    assert "canC" in body and "?." not in body


def test_dragging_a_chart_does_not_change_the_tab():
    sw = _cut("/* swipe between tabs like a modern app", "let drag=false")
    assert ".mcw,.pxw" in sw

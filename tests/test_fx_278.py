"""2.78.0 effects that say something: the sky over الرئيسية is the market's distance from its average, and each of the thousand dots is a case."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from engine import think

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "docs/index.html").read_text(encoding="utf-8")


def test_the_dots_are_the_same_cases_as_the_numbers():
    r = np.random.default_rng(3)
    y = np.round(r.normal(0, 9, (think.N, 3)) / think.Q_OUT) * think.Q_OUT      # half-percent steps: many land exactly on 0 and on -5
    t = think.tell(y)["10"]
    d = t["d"]
    assert len(d) == len(think.EDGES) + 1 == 18 and sum(d) == think.N
    assert round(sum(d[:7]) / 10) == t["bad"] and round(sum(d[9:]) / 10) == t["up"]
    assert sum(d[:7]) == int((y[:, 1] <= -5).sum()) and sum(d[9:]) == int((y[:, 1] > 0).sum())


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_the_page_draws_every_case_once_and_the_sun_follows_the_market():
    i = PAGE.index("function mfDots(")
    src = PAGE[i:PAGE.index("function mfDotsDraw(", i)]
    i = PAGE.index("const skySun=")
    src += PAGE[i:PAGE.index("const SKYF=", i)]
    js = "const L=x=>String(x);" + src + """
const D=[40,11,13,26,53,56,89,131,142,125,107,71,43,25,20,10,7,31],o=[];
for(const [w,h] of [[278,128],[330,128],[200,128],[700,128]]){const m=mfDots(D,w,h);o.push([m.dots.length,Math.min(...m.dots.map(d=>d[0])),Math.max(...m.dots.map(d=>d[0]))-w,Math.min(...m.dots.map(d=>d[1])),Math.max(...m.dots.map(d=>d[1]))-h,[0,1,2].map(c=>m.dots.filter(d=>d[2]===c).length).join()])}
const one=mfDots(D.map((_,i)=>i===8?1000:0),278,128);
console.log(JSON.stringify({o,one:[one.dots.length,Math.min(...one.dots.map(d=>d[1]))],sun:[-30,-9,-3.4,-1,0,1,3,8,40].map(skySun),w:[skyWord(-3.4),skyWord(2)]}))"""
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    for n, x0, x1, y0, y1, k in o["o"]:
        assert n == 1000 and x0 > 0 and x1 < 0 and y0 > 0 and y1 < 0 and k == "288,273,439"
    assert o["one"][0] == 1000
    assert o["sun"] == sorted(o["sun"]) and o["sun"][0] == -3 and o["sun"][-1] == 18 and o["sun"][2] < 2 < o["sun"][5]     # low when under, up when over
    assert o["w"] == ["تحت متوسط 50 يوم بـ 3.4%", "فوق متوسط 50 يوم بـ 2.0%"]


def test_the_effects_stop_and_have_a_plain_fallback():
    i = PAGE.index("function skyShow(){")
    sky = PAGE[i:PAGE.index("function subTitle(v){", i)]
    assert "BOOK.tonight.ma_pct" in sky and "prefers-reduced-motion" in sky and "W.end()" in sky and "'flat'" in sky and "setInterval" not in sky
    i = PAGE.index("function mfDotsDraw(")
    dots = PAGE[i:PAGE.index("const MFRISK=", i)]
    assert "prefers-reduced-motion" in dots and "unobserve" in dots and "setInterval" not in dots
    assert 'class="mfcb" role="img"' in PAGE                                      # old data without the columns still draws the bar

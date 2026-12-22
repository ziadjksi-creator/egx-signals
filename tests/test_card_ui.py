"""2.12.0: forecast cards read clearly and section icons sit in one tile style (run on the real page source)."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text(encoding="utf-8")


def _grab(start, end):
    i = PAGE.index(start)
    return PAGE[i:PAGE.index(end, i)]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_heading_icon_regex_takes_whole_emoji_only():
    src = _grab("const EMO=", "function iconTiles(")
    js = src + """
const t=['🔮 أعلى 5','🧑‍💼 مكتب','⚔️ الخلافات','📰إيه','قرار اليوم','5 أسهم 🔥'];
console.log(JSON.stringify(t.map(s=>{const m=s.match(EMO);return m?[m[1],s.slice(m[0].length)]:null})));
"""
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    r = json.loads(out.stdout)
    assert r[0] == ["🔮", "أعلى 5"]
    assert r[1] == ["🧑‍💼", "مكتب"]          # a joined emoji stays one icon
    assert r[2] == ["⚔️", "الخلافات"]          # the variation selector goes with it
    assert r[3] == ["📰", "إيه"]
    assert r[4] is None and r[5] is None       # no leading emoji: the heading is left alone


def test_card_rank_badge_not_hit_by_old_rk_box():
    """the page has a global .rk box (padding, red tint); the card's rank must override every part of it."""
    css = re.search(r"\.fcr \.rk\{([^}]*)\}", PAGE[PAGE.index("2.12.0: card readability"):]).group(1)
    for k in ("margin:0", "padding:0", "border:0", "background:"):
        assert k in css
    assert 'class="mid"' not in _grab("function fcRow(", "const t10=")   # .mid is a flex row elsewhere


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_card_axis_low_left_high_right():
    src = ("const L=v=>`<span class=\"ltr\">${v}</span>`;const esc=s=>String(s);const tk=s=>s.replace('.CA','');"
           "const arName=()=> 'اسم';const name=()=>'';const newsChip=()=>'';const fcRiskChip=()=>'';const fcBrkChip=()=>'';"
           "const fcBar=()=>'<div class=\"fbar\"></div>';const sgp=(v,d=1)=>(v>0?'+':v<0?'−':'')+Math.abs(v).toFixed(d)+'%';\n"
           + _grab("const ICO=", "const sgp=") + _grab("function fcRow(", "/* 2.10.0: is"))
    js = src + "console.log(fcRow({s:'AAA.CA',rank:1,h5:{avg:1.2,lo:-6,hi:8,lo50:-2,hi50:3,up:61,big:28}},'5'));"
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    h = out.stdout
    fax = re.search(r'<span class="fax ltr"[^>]*>(.*?)</span></span>', h).group(1)
    assert fax.index("−6.0%") < fax.index("+8.0%")          # same order as the bar: loss left, gain right
    assert 'class="dn">−6.0%' in fax and 'class="up">+8.0%' in fax
    assert "متوسط 5 جلسات" in h and "يطلع <b>" in h and "في <b>" in h

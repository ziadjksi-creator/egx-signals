"""The page's own money maths (win-rate interval, portfolio exposure), run in node on the real source text."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text(encoding="utf-8")


def _grab(start, end):
    i = PAGE.index(start)
    return PAGE[i:PAGE.index(end, i)]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_wilson_interval_and_exposure_warnings():
    src = _grab("function wilson(", "function perfBox(") + _grab("const SEC_AR=", "function exposureHTML(")
    js = src + """
const UNI={profiles:{'AAA.CA':{sector:'Finance'},'BBB.CA':{sector:'Finance'},'CCC.CA':{sector:'Utilities'}}};
const w=wilson(3,5), z=wilson(0,0);
const X=exposureOf([{sym:'AAA',value:3000,risk:150},{sym:'BBB',value:3000,risk:150},{sym:'CCC',value:1000,risk:null}],5000);
console.log(JSON.stringify({w,z,rows:X.rows,risk:X.risk,warn:X.warn.length,invPct:X.invPct}));
"""
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    r = json.loads(out.stdout)
    assert 0.23 < r["w"][0] < 0.24 and 0.88 < r["w"][1] < 0.90   # 3 wins out of 5: the textbook Wilson 95% interval
    assert r["z"] == [0, 1]
    assert r["rows"][0][0] == "مالي وبنوك" and r["rows"][0][1] == 6000
    assert r["risk"] == 300 and r["invPct"] == 140
    assert r["warn"] == 3   # a 6% heat breach is 300/5000 = 6.0 (not over), so: sector concentration, over-invested, no-stop


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_chances_read_as_natural_frequencies():
    """2.8.0: chances show as "k من 10" (Gigerenzer & Hoffrage 2000), never a bare 0 out of 10 for a small chance."""
    src = "const L=v=>`<span class=\"ltr\">${v}</span>`;\n" + _grab("const nf=", "const sgp=")
    js = src + "console.log(JSON.stringify([57,64,44,4,12,97,null].map(p=>nf(p).replace(/<[^>]+>/g,''))));"
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == ["6 من 10", "6 من 10", "4 من 10", "أقل من 1 من 10", "1 من 10", "أكتر من 9 من 10", "—"]


def test_forecast_tab_reads_in_plain_words():
    """No bare jargon on the forecast tab's main readings: the range check is "k من 100", IC has a plain name."""
    assert "المدى 80% صدق" not in PAGE
    assert "(IC)" not in PAGE and "<th>IC</th>" not in PAGE
    assert "function fcHow(" in PAGE and "${fcHow(dm)}" in PAGE
    row = _grab("function fcRow(", "function fcTruth(")
    assert "nf(v.up)" in row and "Math.round(v.up)+'%'" not in row

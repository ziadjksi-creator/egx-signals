"""2.23.0: the all-signals book is compared with the backtest for the SAME kind of day (gate open vs closed)."""
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text(encoding="utf-8")


def _grab(start, end):
    i = PAGE.index(start)
    return PAGE[i:PAGE.index(end, i)]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_gate_split_compares_like_with_like():
    src = "const L=v=>`<span class=\"ltr\">${v}</span>`;\n" + _grab("const pc=", "\n") + "\n" + _grab("function gateSplit(", "function todayBanner(")
    js = src + """
const strip=x=>x.replace(/<[^>]+>/g,'');
const S={closed:17,gate_closed:{closed:17,avg_gross_pct:-5.42},gate_open:{closed:0},
  bench:{avg_gross_pct:1.049,gate_closed:{n:713,avg_gross_pct:-1.272},gate_open:{n:24310,avg_gross_pct:1.117}}};
const S2=JSON.parse(JSON.stringify(S));S2.gate_open={closed:4,avg_gross_pct:0.5};
console.log(JSON.stringify([strip(gateSplit(S)),strip(gateSplit(S2)),gateSplit({closed:3}),gateSplit(null)]));
"""
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    a, b, c, d = __import__("json").loads(out.stdout)
    assert "17 في أيام السوق المقفول" in a and "-5.42%" in a and "-1.27%" in a and "+1.05%" not in a
    assert "لسه مفيش ولا إشارة" in a
    assert "4 في أيام مفتوحة" in b and "+0.50%" in b and "+1.12%" in b
    assert c == "" and d == ""


def test_banner_uses_split_and_versions_match():
    assert "${gateSplit(S)}" in _grab("function todayBanner(", "function renderOps(")
    ver = (Path(__file__).resolve().parent.parent / "VERSION").read_text().strip()
    # the page's version, and the newest entry of its change list is this version (older ones move to changes.json)
    assert f"const UI_VERSION='{ver}'" in PAGE and f'const CHANGES=[["{ver}",' in PAGE

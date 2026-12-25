"""2.25.0: the live gap of «يطلع X من 10» is shown with the study's context, only when it is real enough to matter."""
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
def test_live_gap_line():
    js = ("const L=v=>`<span class=\"ltr\">${v}</span>`;const num=n=>String(n);"
          + _grab("const t10=p", "function fcUpRel(") + _grab("const UPCAL=", "/* 2.12.0: when the real record") + """
let FC={live:{up1_said:43.7,up1_real:31.0,up1_n:213},day:{mkt:{vs_ma_pct:-6.5,ma:50}}};
const a=fcUpLive('1');FC.live.up1_n=30;const b=fcUpLive('1');FC.live={up1_said:42,up1_real:40,up1_n:900};const c=fcUpLive('1');
FC.live={up1_said:30,up1_real:40,up1_n:300};FC.day.mkt.vs_ma_pct=2;const d=fcUpLive('1');
console.log(JSON.stringify([a,b,c,d]));""")
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    a, b, c, d = json.loads(out.stdout)
    assert "متفائل" in a and "2020" in a and "4.4" in a and "3.1" in a and "والسوق تحت متوسط" in a and "4.1" in a and "4.2" in a
    assert b == "" and c == ""            # too few stocks, or a small gap: nothing to say
    assert "متشائم" in d and "والسوق تحت متوسط" not in d

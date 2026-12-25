"""2.60.0: the number beside a stock is the middle case after costs, and a forecast that broke its promise is stopped."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engine import costs  # noqa: E402

PAGE = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")


def _grab(a, b):
    i = PAGE.index(a)
    return PAGE[i:PAGE.index(b, i)]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_net_number_and_stop_rule():
    fee = "\n".join(_grab(x, "\n") for x in ("const FEE=", "function orderCost(", "function rtPct("))
    js = (fee + "\nlet DATA={money:{slots:2}};const cap=()=>5000;\n" + _grab("const slotPos=", "function fcRow(")
          + _grab("const jcOff=", "async function renderCast(")
          + """console.log(JSON.stringify([fcNet({mid:1.35,avg:2.26}),fcNet({avg:1}),
          jcOff({picks:80,hit_pct:5,expected_pct:11.3,p_low_pct:4.4}),jcOff({picks:30,hit_pct:0,expected_pct:11,p_low_pct:2}),
          jcOff({picks:200,hit_pct:12,expected_pct:11,p_low_pct:70}),jcOff({}),jcOff(null)]))""")
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    r = json.loads(out.stdout)
    assert r[0] == pytest.approx(1.35 - costs.round_trip_pct(2500) - 2 * costs.SLIPPAGE_PCT)
    assert r[1] is None and r[2:] == [True, False, False, False, False]

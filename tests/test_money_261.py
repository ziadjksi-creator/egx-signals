"""2.61.0: your money and the system against a money-market fund and the whole market over the SAME days and years."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engine import overfit  # noqa: E402

PAGE = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_fund_market_and_years():
    src = PAGE[PAGE.index("const CBE=["):PAGE.index("function moneyCard(")]
    W = [{"year": 2017, "trades": 0, "account_pct": None}, {"year": 2023, "trades": 9, "account_pct": 100, "index_pct": 50, "max_drawdown_pct": -8},
         {"year": 2024, "trades": 9, "account_pct": -50, "index_pct": 20, "max_drawdown_pct": -55},
         {"year": 2025, "trades": 9, "account_pct": 0, "index_pct": 10, "max_drawdown_pct": -5},
         {"year": 2026, "trades": 9, "partial": True, "account_pct": 90, "index_pct": 1}]
    js = src + f"""const H={{}};for(let i=0;i<60;i++)H['S'+i]={{d0:'2026-12-01',o:[0,1,2,5],c:[10,10,20,22]}};
      console.log(JSON.stringify({{t:CBE,y:[2019,2020,2024].map(fundYear),b:yearsBoard({json.dumps(W)}),m:mktSince(H,'2026-12-03'),none:mktSince(H,'2025-01-01'),f:fundSince('2026-11-01','2027-11-01')}}))"""
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    r = json.loads(out.stdout)
    assert [tuple(x) for x in r["t"]] == overfit.CBE_DEPOSIT               # the page and the engine use one rate table
    for y, v in zip((2019, 2020, 2024), r["y"]):
        assert v == pytest.approx(((1 + overfit.cash_monthly([f"{y}-{m:02d}" for m in range(1, 13)])).prod() - 1) * 100)
    b = r["b"]
    assert b["n"] == 3 and b["sys"] == pytest.approx(0, abs=1e-9) and b["win"] == 1 and b["dd"] == -55 and b["worst"]["year"] == 2024
    assert r["m"] == pytest.approx(10) and r["none"] is None               # from the first close on or after the date
    assert r["f"] == pytest.approx(18, abs=0.01)


def test_reading_blocks_fold_and_say_when_buying_is_closed():
    for k in ("mf", "fc", "stk", "nws"):
        i = PAGE.index("${hFold('" + k + "'")
        assert "ex.gate_closed)}" in PAGE[i:i + 220], k
    f = PAGE[PAGE.index("function hFold("):PAGE.index("/* the trust page's first screen")]
    assert "الدخول مقفول" in f and "!closed&&" in f
    m = PAGE[PAGE.index("function moneyCard("):PAGE.index("const HFS={}")]
    assert "تقدير" in m and "بدري على الحكم" in m and "rtPct(pos)+0.2" in m

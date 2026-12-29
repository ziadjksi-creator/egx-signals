"""2.90.0: تنبؤ is graded against any stock of the pool in the same judged sessions, and the analyst desk says when
its next verdict lands. Both are information only: no list, pick or rule changes."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine import desk
from engine import jumpcast as jc

PAGE = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text(encoding="utf-8")


def _frames(nexts, idx):
    """One stock per next-session move (in %), all closing at 10 on idx[-2]."""
    out = {}
    for k, m in enumerate(nexts):
        c = np.full(len(idx), 10.0)
        c[-1] = 10.0 * (1 + m / 100)
        out[f"S{k}.CA"] = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1e5}, index=idx)
    return out


def test_pool_day_counts_jumps_and_drops_odd_prices_and_cheap_stocks():
    idx = pd.bdate_range("2026-03-01", periods=5)
    fr = _frames([6, 5.2, 1, -2, 40], idx)          # the +40% one is an unadjusted price, left out
    cheap = fr["S0.CA"].copy() * 0.05               # under MIN_PRICE
    fr["CHEAP.CA"] = cheap
    day = str(idx[-2].date())
    assert jc.pool_day(fr, day) == (4, 2)
    assert jc.pool_day(fr, str(idx[-1].date())) is None   # its next session isn't in the data yet


def test_log_adds_the_same_day_yardstick_once_and_never_rejudges():
    idx = pd.bdate_range("2026-03-01", periods=5)
    fr = _frames([6, 1, 1, 1], idx)
    day = str(idx[-2].date())
    st = jc.log({}, day, [{"s": "S1.CA", "chance_pct": 10}], fr)
    d = st["days"][0]
    assert d["done"] and d["hits"] == 0 and (d["pool_n"], d["pool_hits"]) == (4, 1)
    assert st["live"]["pool_pct"] == 25.0 and st["live"]["pool_picks_pct"] == 0.0 and st["live"]["pool_days"] == 1
    fr2 = _frames([1, 9, 9, 9], idx)                # data changes later: the judged day stays as judged
    st = jc.log(st, None, [], fr2)
    assert st["days"][0]["hits"] == 0 and st["days"][0]["pool_hits"] == 1 and len(st["days"]) == 1


def test_void_and_unjudged_days_get_no_yardstick():
    idx = pd.bdate_range("2026-03-01", periods=5)
    fr = _frames([6, 1], idx)
    st = {"days": [{"date": str(idx[-2].date()), "picks": [{"s": "S0.CA", "chance_pct": 9}], "void": "x"}]}
    st = jc.log(st, str(idx[-1].date()), [{"s": "S0.CA", "chance_pct": 9}], fr)
    assert all("pool_n" not in d for d in st["days"]) and "pool_pct" not in st["live"]


def test_desk_next_due_counts_ten_egx_sessions():
    st = {"hold": 10, "days": [
        {"date": "2026-12-13", "picks": [], "asked": True},
        {"date": "2026-12-21", "picks": [{"s": "CCAP.CA"}], "asked": True},
        {"date": "2026-12-23", "picks": [{"s": "A.CA"}, {"s": "B.CA"}], "asked": True},
        {"date": "2026-12-10", "picks": [{"s": "Z.CA"}], "done": True}]}
    nx = desk.next_due(st)
    # 22,23,24 Dec, then 27-31 Dec, then 3 and 4 Jan: Fridays and Saturdays are skipped
    assert nx == {"date": "2026-12-21", "due": "2027-01-04", "picks": ["CCAP.CA"], "waiting_days": 2, "waiting_picks": 3}
    assert desk.summary(st)["next"]["due"] == "2027-01-04"
    assert desk.next_due({"days": [{"date": "2026-12-21", "picks": []}]}) is None


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_page_draws_the_yardstick_and_says_early():
    i = PAGE.index("function castSame(")
    src = PAGE[i:PAGE.index("function castLuck(", i)]
    js = "const L=x=>String(x);" + src + """
const a=castSame({pool_days:12,pool_pct:7.4,pool_picks_pct:6.2,hit_pct:6.2});
const b=castSame({pool_days:25,pool_pct:5.0,pool_picks_pct:9.0});
const c=castSame({hits:3});
console.log(JSON.stringify([a,b,c]));"""
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert "7.4%" in out[0] and "لسه مش أحسن" in out[0] and "العينة صغيرة" in out[0]
    assert "أحسن من الاختيار العشوائي" in out[1] and "لسه مش" not in out[1] and "العينة صغيرة" not in out[1]
    assert out[2] == ""
    assert "${castSame(live)}" in PAGE and "S.next&&S.next.due" in PAGE

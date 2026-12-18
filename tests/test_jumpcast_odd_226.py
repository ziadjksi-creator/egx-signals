"""2.26.0: تنبؤ's data-sanity voice. A one-day move past EGX's 20% daily limit (e.g. RUBX -35% on a rights issue)
is almost always an unadjusted corporate action, so the pick gets a plain warning. Information only: the list,
its order and its chances never change."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from engine import jumpcast

PAGE = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text(encoding="utf-8")


def test_odd_move_flags_only_moves_past_the_daily_limit():
    assert jumpcast.odd_move(-35.0) and "-35.0%" in jumpcast.odd_move(-35.0)
    assert jumpcast.odd_move(48.2)
    for ok in (0, 9.7, -19.9, 20.0, -20.4, None, "x", float("nan")):
        assert jumpcast.odd_move(ok) is None


def _grab(start, end):
    i = PAGE.index(start)
    return PAGE[i:PAGE.index(end, i)]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_page_warns_on_odd_moves_and_names_the_close_day():
    js = _grab("function dayAr(", "async function renderCast(){") + """
console.log(JSON.stringify([dayAr('2026-12-17'), dayAr(''), oddMove({why:{r1:-35}}), oddMove({why:{r1:9.7}}),
  oddMove({why:{r1:null}}), oddMove({odd_ar:'x',why:{r1:1}})]));"""
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert "17" in out[0] and "ديسمبر" in out[0] and "2026-12-17" not in out[0]
    assert out[1] == ""
    assert "-35%" in out[2] and "20%" in out[2]
    assert out[3] == "" and out[4] == "" and out[5] == "x"
    # the warning is drawn on the pick card and the base chance never splits from its brackets
    card = _grab("async function renderCast(){", "/* ---------- 1.5")
    assert "oddMove(x)" in card and '<span class="nw">(${pc(b)})</span>' in card
    assert "esc(t.date)" not in card

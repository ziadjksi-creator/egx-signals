"""2.44.0: the teal look (زياد's reference picture): five tabs with السوق, a market ring and one tabbed stock list."""
import re
from pathlib import Path

HTML = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text(encoding="utf-8")


def test_the_tabs_with_the_market_page():
    nav = re.search(r"<nav[^>]*>(.*?)</nav>", HTML, re.S).group(1)
    assert re.findall(r'data-v="(\w+)"', nav) == ["dash", "duo", "fc", "mkt", "mine", "more"]      # 2.83.0: مقارناتي
    assert "mkt:['mkt']" in HTML and "'more','ops','plan','next'" in HTML


def test_teal_palette_replaces_brass():
    root = re.search(r":root\{--bg:([^;]+);", HTML).group(1)
    assert root == "#061819" and "--au:#19c39a" in HTML
    ui = [ln for ln in HTML.split("\n") if "#e3b04b" in ln]
    assert all(("ofig" in ln or "wallR" in ln or "ISO(" in ln) for ln in ui), "brass left outside the office art"


def test_home_has_ring_quick_buttons_and_stock_tabs():
    for k in ("function mktRing(", "function stkTabs(", "function bindStkTabs(", 'class="qa"', ",stkTabs(),"):
        assert k in HTML, k
    # the tab switch redraws only the list, never the whole home page (no freeze on tap)
    b = HTML[HTML.index("function bindStkTabs("):]
    b = b[: b.index("\n/*")]
    assert "renderDash" not in b


def test_history_export_is_compact_and_ordered():
    import numpy as np
    import pandas as pd

    from engine import stock_view as sv
    idx = pd.bdate_range("2026-01-01", periods=300)
    df = pd.DataFrame({"close": np.linspace(5, 20, 300)}, index=idx)
    h = sv.history({"X.CA": df, "Y.CA": df.iloc[:3]})
    assert list(h) == ["X.CA"]
    x = h["X.CA"]
    assert len(x["c"]) == len(x["o"]) == 250 and x["o"][0] == 0 and x["o"] == sorted(x["o"])
    assert x["d0"] == str(idx[50].date()) and x["c"][-1] == 20.0


def test_stock_sheet_has_price_chart_with_time_frames():
    for k in ("function drawPx(", "function loadHist(", "getJSON('hist.json')", 'id="pxc"', "[250,'سنة']", "drawPx(s);"):
        assert k in HTML, k
    b = HTML[HTML.index("function drawPx("):]
    b = b[: b.index("\n/*")]
    tf = next(ln for ln in b.split("\n") if "[data-tf]" in ln and "onclick" in ln)
    assert "renderDash" not in b and "openStock" not in tf   # a time chip redraws only the chart (2.45: a similar stock opens its own page)
    assert "?." not in b   # older Android web views


def test_myfield_shows_the_forecast_card_and_one_tap_opens_once():
    b = HTML[HTML.index("function mfCard("):]
    b = b[: b.index("\nfunction ")]
    assert 'class="fcl mffc"' in b and "fcRow(fx,'5'" in b
    assert "e.target.closest('.fcr'))return;" in HTML
    assert '<g class="pxh" style="display:none">' in HTML   # svg ignores the hidden attribute


def test_every_stock_has_a_follow_switch_2445():
    for k in ("function followBtn(", "function isFav(", "function followCount(", "${followBtn(s,'big')}"):
        assert k in HTML, k
    rows = HTML[HTML.index("function stkList("):]
    rows = rows[: rows.index("\nfunction ")]
    assert "${followBtn(s)}" in rows and '<div class="str stl" role="button"' in rows   # no button inside a button
    assert 'class="srow" data-stk="${s}"><div>${followBtn(s)}' in HTML
    mine = HTML[HTML.index("function stkRows("):]
    assert "favList()" in mine[: mine.index("\nfunction ")]   # followed stocks show in «بتتابعها»
    assert 'id="favB"' not in HTML


def test_follow_count_is_markup_not_text_2446():
    assert "qc.textContent=L(" not in HTML and "qc.innerHTML=L(followCount())" in HTML

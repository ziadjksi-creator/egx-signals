"""2.44.0: the teal look (زياد's reference picture): five tabs with السوق, a market ring and one tabbed stock list."""
import re
from pathlib import Path

HTML = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text(encoding="utf-8")


def test_five_tabs_with_the_market_page():
    nav = re.search(r"<nav[^>]*>(.*?)</nav>", HTML, re.S).group(1)
    assert re.findall(r'data-v="(\w+)"', nav) == ["dash", "fc", "mkt", "mine", "more"]
    assert "mkt:['mkt']" in HTML and "'more','ops','plan','next'" in HTML


def test_teal_palette_replaces_brass():
    root = re.search(r":root\{--bg:([^;]+);", HTML).group(1)
    assert root == "#061819" and "--au:#19c39a" in HTML
    ui = [ln for ln in HTML.split("\n") if "#e3b04b" in ln]
    assert all(("ofig" in ln or "wallR" in ln or "ISO(" in ln) for ln in ui), "brass left outside the office art"


def test_home_has_ring_quick_buttons_and_stock_tabs():
    for k in ("function mktRing(", "function stkTabs(", "function bindStkTabs(", 'class="qa"', "${stkTabs()}"):
        assert k in HTML, k
    # the tab switch redraws only the list, never the whole home page (no freeze on tap)
    b = HTML[HTML.index("function bindStkTabs("):]
    b = b[: b.index("\n/*")]
    assert "renderDash" not in b

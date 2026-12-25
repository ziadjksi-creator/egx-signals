"""2.58.0: every place a stock shows opens the stock page (the user found taps that did nothing)."""
import re
from pathlib import Path

H = Path(__file__).resolve().parents[1].joinpath("docs/index.html").read_text(encoding="utf-8")


def test_stock_outside_the_followed_list_opens_a_short_sheet():
    assert "return liteStock(s)}" in H
    assert "toast('مفيش بيانات كفاية عن السهم ده')" not in H
    assert "السهم ده برا الأسهم اللي النظام بيتابعها يوم بيوم" in H


def test_ticker_buttons_open_from_anywhere():
    assert "function symB(s,quiet)" in H
    assert "closest('[data-open]')" in H and "openStock(b.dataset.open)},true)" in H
    # tickers in lists that used to be plain bold text
    assert H.count("${symB(") >= 14


def test_market_rows_open_on_the_whole_row():
    assert 'rw=s=>`<div class="row tap" data-sym=' in H
    assert '<b data-sym="${esc(s)}" style="cursor:pointer">' not in H
    assert "window.open('https://www.tradingview.com/chart/?symbol=EGX%3A'+tk(e.dataset.sym)" not in H


def test_peer_box_is_information_only():
    m = re.search(r"function peerBox\(s,S\)\{.*?\n\}?", H, re.S)
    assert m and "مش داخلة في القرار ولا في التوقع" in H
    assert '<div id="peerw">${peerBox(s,S)}</div>' in H


def test_chat_tickers_link_to_the_stock():
    assert "symB(t+'.CA',1):m" in H


def test_stock_link_opens_the_stock():
    assert "new URLSearchParams(location.search).get('s')" in H
    assert 'data-share="${esc(tk(s))}"' in H and "'?s='+b.dataset.share" in H

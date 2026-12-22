"""2.38.1: after Cairo midnight the last session's bar still comes from TradingView until Yahoo publishes it."""
import datetime as dt
from zoneinfo import ZoneInfo

import run

C = ZoneInfo("Africa/Cairo")


def at(y, m, d, h, mi=0):
    return dt.datetime(y, m, d, h, mi, tzinfo=C)


def test_after_close_same_day():
    assert run.close_bar_day(at(2026, 12, 21, 15, 0)) == dt.date(2026, 12, 21)   # Monday after the close


def test_after_midnight_is_last_session():
    assert run.close_bar_day(at(2026, 12, 22, 0, 30)) == dt.date(2026, 12, 21)   # Tuesday 00:30 -> Monday
    assert run.close_bar_day(at(2026, 12, 22, 12, 0)) == dt.date(2026, 12, 21)   # in session: yesterday only


def test_weekend_goes_back_to_thursday():
    assert run.close_bar_day(at(2026, 12, 26, 9, 0)) == dt.date(2026, 12, 24)    # Saturday -> Thursday
    assert run.close_bar_day(at(2026, 12, 27, 9, 0)) == dt.date(2026, 12, 24)    # Sunday before the open


def test_block_uses_it():
    src = open(run.__file__, encoding="utf-8").read()
    assert "data.tradingview_live(missing, sday)" in src and "with_live_bar(dfs[s_], sday, b_)" in src

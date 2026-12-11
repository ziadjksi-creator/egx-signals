"""The pre-registered live test (v0.70): its verdicts follow the rules written before the results."""
from engine import livetest


def _book(rets, gated=False, date="2026-12-10"):
    return {"signals": {"positions": [{"status": "win" if r > 0 else "loss", "ret": r, "gated": gated,
                                       "signal_date": date, "exit_date": f"2027-01-{i % 28 + 1:02d}"}
                                      for i, r in enumerate(rets)]}}


def test_early_until_thirty_trades_and_gated_or_old_trades_dont_count():
    r = livetest.evaluate(_book([2.0] * 29))
    assert r["status"] == "early" and r["n"] == 29
    assert livetest.evaluate(_book([2.0] * 50, gated=True))["n"] == 0          # gate closed: not a system trade
    assert livetest.evaluate(_book([2.0] * 50, date="2026-12-01"))["n"] == 0   # before the test started


def test_on_track_behind_and_early_stop_on_a_clear_loss():
    assert livetest.evaluate(_book([3.0, -1.0] * 20))["status"] == "on_track"   # avg 1.0
    assert livetest.evaluate(_book([2.0, -1.8] * 20))["status"] == "behind"     # avg 0.1, not clearly negative
    r = livetest.evaluate(_book([1.0, -3.0, -2.0] * 12))                       # avg -1.33, t << -1.65
    assert r["status"] == "fail" and r["n"] == 36


def test_verdict_at_one_hundred_trades():
    good = livetest.evaluate(_book([3.0, -1.5] * 50), {"avg_ret_pct": 1.19, "win_rate_pct": 54, "trades": 371})
    assert good["status"] == "pass" and good["t"] > livetest.PASS_T and good["backtest"]["avg_net_pct"] == 1.19
    thin = livetest.evaluate(_book([2.0, -1.5] * 50))      # avg 0.25: positive but below the 0.40% bar
    assert thin["status"] == "fail" and thin["progress_pct"] == 100.0


def test_earnings_flag_is_recorded_and_judged_live():
    from engine import journal as jr
    assert jr.earnings_soon({"warn": ["نتائج أعمال الشركة متوقعة يوم 2026-12-14: السهم ممكن يتحرك"]}) is True
    assert jr.earnings_soon({"warn": ["الشركة خسرانة في آخر 12 شهر"]}) is False and jr.earnings_soon({}) is False
    pos = lambda r, soon: {"status": "win" if r > 0 else "loss", "ret": r, "at_entry": {"earnings_soon": soon}}
    j = {"positions": [pos(2.0, False), pos(-1.0, False), pos(-3.0, True), pos(1.0, None)]}
    e = jr.by_factor(j)["earnings"]
    assert e["clear"] == {"n": 2, "avg_ret_pct": 0.5, "win_pct": 50} and e["soon"]["n"] == 1   # old trades (None) left out

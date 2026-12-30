"""2.99.1: a price the feed moved for a capital increase is not a loss (ELEC, 29 Dec 2026)."""
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from engine import desk, journal as jr, myfield  # noqa: E402

D = pd.bdate_range("2026-12-14", periods=9)


def bars(c):
    return pd.DataFrame({"open": c, "high": [x * 1.01 for x in c], "low": [x * 0.99 for x in c], "close": c, "volume": 1e7}, D[:len(c)])


def pos(**k):
    return dict({"id": "a", "symbol": "E.CA", "signal_date": str(D[2].date()), "entry_ref": 1.5, "entry_max": 1.6, "risk_pct": 5, "gain_pct": 9, "status": "pending"}, **k)


RIGHTS = [1.5, 1.5, 1.5, 1.5, 1.52, 0.88, 0.9]


def test_no_paper_loss_over_a_capital_increase():
    p = pos()
    assert jr.evaluate(p, bars(RIGHTS)) == "corp" and p["status"] == "skipped" and "ret" not in p and p["corp_day"] == str(D[5].date())
    assert jr.evaluate(p, bars(RIGHTS)) is None
    q = pos()                       # its stop was hit before that session: the loss is real and stays
    assert jr.evaluate(q, bars([1.5, 1.5, 1.5, 1.5, 1.38, 0.8, 0.8])) == "stop" and q["ret"] > -10
    r = pos()                       # the worst a session can do is still a loss
    assert jr.evaluate(r, bars([1.5, 1.5, 1.5, 1.5, 1.2, 1.2])) == "stop" and r["status"] == "loss"


def test_one_already_booked_is_set_aside_and_only_that_one():
    p = pos(status="loss", ret=-42.3, exit_date=str(D[5].date()), entry_date=str(D[3].date()))
    assert jr.uncorp(p, bars(RIGHTS)) and p["status"] == "skipped" and "ret" not in p and p["id"] == "a"
    q = pos(status="loss", ret=-5.0, exit_date=str(D[4].date()), entry_date=str(D[3].date()))
    assert not jr.uncorp(q, bars(RIGHTS)) and q["ret"] == -5.0
    assert jr.recent_exits({"positions": [p]}, str(D[6].date()))[0]["reason_ar"]


def test_it_is_still_seen_after_the_feed_rescaled_its_history():
    new = bars([0.86, 0.86, 0.86, 0.86, 0.87, 0.88, 0.9])            # ELEC as Yahoo served it an hour later
    p = pos(status="loss", ret=-42.3, entry_price=1.5, exit_price=0.88, exit_date=str(D[5].date()), entry_date=str(D[3].date()))
    assert jr.uncorp(p, new) and p["status"] == "skipped" and "ret" not in p
    q = pos(status="loss", ret=-5.6, entry_price=1.5, exit_price=1.425, exit_date=str(D[4].date()), entry_date=str(D[3].date()))
    assert not jr.uncorp(q, new) and q["ret"] == -5.6                 # bought and sold on the old scale: a real result


def test_the_desk_and_feeldy_do_not_judge_over_it():
    c = {"E.CA": bars(RIGHTS)["close"]}
    assert desk._ret(c, "E.CA", str(D[2].date()), 4) is None and desk._ret(c, "E.CA", str(D[0].date()), 4) is not None
    F = {"E.CA": bars(RIGHTS), "Z.CA": bars([2.0] * 7)}
    a, b = {"s": "E.CA", "f": {"act": "hold", "net": 1.0}}, {"s": "Z.CA"}
    myfield.trace([(str(D[2].date()), a, 40), (str(D[2].date()), b, 40)], [], F)
    assert a["f"]["net"] == 1.0 and a["f"]["corp"] and b["f"]["act"] == "hold" and b["f"]["net"] < 0

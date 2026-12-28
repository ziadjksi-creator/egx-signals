"""2.40.0: فيلدي picks the forecast's first and second place, books them once and judges them against the market."""
import numpy as np
import pandas as pd

from engine import myfield


def _fp(n=30):
    return [{"s": f"S{i}.CA", "rank": i + 1, "px": 10.0 + i,
             "h5": {"mid": 0.5, "avg": 1, "lo": -8, "hi": 9, "lo50": -3, "hi50": 4, "up": 56 - i * 0.1, "big": 20, "drop": 15},
             "h1": {"mid": 0.1, "up": 52}} for i in range(n)]


def _frames(n=30, days=12):
    idx = pd.bdate_range("2026-12-01", periods=days)
    out = {}
    for i in range(n):
        c = 10.0 + i + np.arange(days) * (0.2 if i == 0 else 0.0)
        out[f"S{i}.CA"] = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1e5}, index=idx)
    return out, [str(d.date()) for d in idx]


def test_pick_is_first_and_second():
    pk = myfield.pick(list(reversed(_fp())), [{"s": "S0.CA", "beat": 57.5}])
    assert pk["main"]["s"] == "S0.CA" and pk["backup"]["s"] == "S1.CA" and pk["main"]["beat"] == 57.5
    assert any("الأول" in w for w in pk["main"]["why"]) and not any("مضمون" in w for w in pk["main"]["why"])


def test_book_once_and_judge():
    fr, days = _frames()
    st = myfield.update({}, days[2], _fp(), [], fr)
    st = myfield.update(st, days[2], _fp(), [], fr)
    assert len(st["days"]) == 1 and st["today"]["main"]["s"] == "S0.CA"
    d = st["days"][0]
    assert d["main"]["r1"] > 0 and d["main"]["r5"] > d["main"]["m5"] and d.get("done")
    assert st["record"]["main5"]["beat_pct"] == 100 and st["study"]["pos_years"] == 8


def test_page_shows_field_honestly():
    s = open("docs/index.html", encoding="utf-8").read()
    assert "function myField()" in s and "const h=myField()" in s and "تراكر فيلدي" in s
    assert "مش مضمون" in s and "myfield.json" in s
    assert "docs/myfield.json" in open(".github/workflows/signals.yml", encoding="utf-8").read()


def test_skips_locked_up():
    fp = _fp()
    fp[0]["lock"] = "up"
    pk = myfield.pick(fp)
    assert pk["main"]["s"] == "S1.CA" and pk["backup"]["s"] == "S2.CA"


def test_backfill_from_forecast_log():
    fdays = [{"date": "2026-12-14", "p": {"A.CA": [10, 0, 0, 0, 0, 2, 0], "B.CA": [5, 0, 0, 0, 0, 1, 0], "C.CA": [7, 0, 0, 0, 0, 3, 0]}}]
    st = myfield.update({}, "2026-12-21", _fp(), [], {}, fdays=fdays)
    d0 = st["days"][0]
    assert d0["date"] == "2026-12-14" and d0["main"]["s"] == "B.CA" and d0["backup"]["s"] == "A.CA" and d0["from_log"]
    assert st["days"][-1]["date"] == "2026-12-21" and st["backfilled"]
    st = myfield.update(st, "2026-12-21", _fp(), [], {}, fdays=fdays)
    assert len(st["days"]) == 2


def test_alert_once_after_close():
    import run
    mf = myfield.update({}, "2026-12-21", _fp(), [{"s": "S0.CA", "beat": 63.1}], {})
    a = run.myfield_alert(mf, "2026-12-21", "closed")
    assert len(a) == 1 and a[0]["id"] == "myfield:2026-12-21" and "مش مضمون" in a[0]["body"] and "S0" in a[0]["body"]
    assert run.myfield_alert(mf, "2026-12-21", "open") == [] and run.myfield_alert(mf, "2026-12-22", "closed") == []


def test_alert_never_at_night():
    import run
    mf = myfield.update({}, "2026-12-21", _fp(), [], {})
    assert run.myfield_alert(mf, "2026-12-21", "closed", hour=2) == [] and run.myfield_alert(mf, "2026-12-21", "closed", hour=16)

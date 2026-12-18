import datetime as dt
import json

from engine import whobuys as wb

CSV = """\ufeffتاريخ,أداة,مجموعة,جنسية,شراء,بيع,صافي,نسبة_من_التداول
2026-12-17,اسهم,اجمالي,اجانب,1083.0,933.0,150.0,19.79
2026-12-17,اسهم,اجمالي,عرب,95.0,115.0,-20.0,2.05
2026-12-17,اسهم,اجمالي,مصريين,3917.0,4047.0,-130.0,78.16
2026-12-17,اسهم,مؤسسات,اجانب,1081.0,919.0,162.0,19.79
2026-12-17,اسهم,افراد,مصريين,3050.0,3172.0,-122.0,78.16
2026-12-17,سندات,اجمالي,اجانب,5.0,1.0,4.0,1
2026-12-16,اسهم,اجمالي,اجانب,10.0,5.0,5.0,10
2026-12-16,اسهم,اجمالي,عرب,1.0,1.0,0.0,1
2026-12-16,اسهم,اجمالي,مصريين,5.0,1.0,4.0,89
"""
UNI = {"MASR.CA", "PHDC.CA", "ARCC.CA", "ODIN.CA", "MPCO.CA", "FWRY.CA", "EGTS.CA"}


def test_flows_checked_and_stocks_only():
    days = wb.parse_flows(CSV)
    assert list(days) == ["2026-12-17"]          # 16th: nets don't cancel out, dropped
    s = wb.flows_summary(days)[0]
    assert s["total_foreign"] == 0.0 and s["share_foreign"] == 19.79 and s["institutions_foreign"] == 0.0


def test_classify_events():
    c = wb.classify
    assert c("treasury", "مدينة مصر للإسكان تشتري 1.4 مليون سهم خزينة", UNI) == [("MASR.CA", "treasury")]
    assert c("treasury", "مدينة مصر للإسكان تقرر إعدام أسهم الخزينة", UNI) == []
    assert c("roundup", "صفقات الكبار: 3.3 مليون سهم شراء في العربية للأسمنت.. وبيع 400 ألف في بالم هيلز", UNI) == [
        ("ARCC.CA", "buy"), ("PHDC.CA", "sell")]
    assert c("stake_down", "مساهم يخفض حصته في «المنصورة للدواجن» مقابل 15 مليون جنيه", UNI) == [("MPCO.CA", "sell")]
    assert c("deal", "تنفيذ صفقة على أسهم فوري بـ194 مليون جنيه", UNI) == [("FWRY.CA", "deal")]


def test_run_writes_page_and_keeps_history(tmp_path):
    now = dt.datetime(2026, 12, 18, 15, tzinfo=dt.timezone.utc)

    def news(q, days=3):
        return [{"t": "مدينة مصر للإسكان تشتري 900 ألف سهم خزينة", "src": "x", "at": "2026-12-18T10:00+00:00"}] if "خزينة" in q else []
    page = wb.run(str(tmp_path), str(tmp_path / "d"), UNI, now, [], get=lambda u, timeout=0: CSV.encode(), news=news)
    assert page["flows"][0]["d"] == "2026-12-17"
    assert page["events"] == [{"s": "MASR.CA", "kind": "treasury", "t": "مدينة مصر للإسكان تشتري 900 ألف سهم خزينة",
                               "src": "x", "at": "2026-12-18T10:00+00:00"}]
    # a second run inside the TTL asks nothing and keeps everything
    page2 = wb.run(str(tmp_path), str(tmp_path / "d"), UNI, now + dt.timedelta(minutes=10), [],
                   get=lambda *a, **k: 1 / 0, news=lambda *a, **k: 1 / 0)
    assert page2["events"] == page["events"] and page2["flows"] == page["flows"]
    assert len((tmp_path / "d" / "whobuys_events.jsonl").read_text().splitlines()) == 1
    assert json.loads((tmp_path / "whobuys.json").read_text())["events"][0]["s"] == "MASR.CA"


def test_errors_never_raise(tmp_path):
    errs = []
    now = dt.datetime(2026, 12, 18, 15, tzinfo=dt.timezone.utc)
    page = wb.run(str(tmp_path), str(tmp_path / "d"), UNI, now, errs, get=lambda *a, **k: 1 / 0, news=lambda *a, **k: 1 / 0)
    assert page["flows"] == [] and page["events"] == [] and errs


def test_snapshot_has_todays_value_vs_usual():
    import numpy as np
    import pandas as pd
    from engine import stock_view
    idx = pd.bdate_range("2026-01-01", periods=80)
    vol = np.full(80, 1000.0)
    vol[-1] = 5000.0
    df = pd.DataFrame({"open": 10.0, "high": 10.5, "low": 9.5, "close": 10.0, "volume": vol}, index=idx)
    snap = stock_view.snapshot("X.CA", df, {}, {})
    assert snap["vx"] == 5.0 and snap["tv"] == 50000

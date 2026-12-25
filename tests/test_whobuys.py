import datetime as dt
import json

from engine import agency, whobuys as wb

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


def test_who_bought_reads_the_headline_as_a_person_would():
    """2.69.1: headlines that were on the page with the wrong direction or the wrong company."""
    uni = set(agency.AR)
    c = lambda t, fam="insider": wb.classify(fam, t, uni)
    assert c("كبار المستثمرين يبيعون أسهم في CIB وكليوباترا.. ويشترون في النساجون الشرقيون") == [("CLHO.CA", "sell"), ("ORWE.CA", "buy")]
    assert c("السويدي للأسمنت تشتري 10ملايين حق اكتتاب في القلعة وترفع حصتها إلى 5.823%") == [("CCAP.CA", "buy")]     # not Elsewedy Electric
    assert c("الماظة للتنمية العقارية تتخارج بالكامل من بنك البركة مصر بصفقة قيمتها 623.3 مليون جنيه") == [("SAUD.CA", "sell")]
    assert c("Electra investment holding تقلص حصتها بالسويدي إليكتريك") == [("SWDY.CA", "sell")]
    assert c("الكبار اشتروا في جهينة 3 مرات وباعوا في التجاري الدولي مرتين في نفس الجلسة", "roundup") == [("JUFO.CA", "buy"), ("COMI.CA", "sell")]
    for t in ("الرئيس التنفيذي والعضو المنتدب لشركة «مدينة مصر»: ارتفاع سعر السهم من 4.23 إلى 7.40 جنيه خلال 6 أشهر بزيادة 75%",
              "سبيد ميديكال تقترح زيادة رأس المال المصدر 600 مليون جنيه عبر إصدار 3 مليارات سهم",
              "بالم هيلز تعدم 17مليون سهم من أسهمها.. وتخفض رأسمالها 33.8 مليون جنيه",
              "سعر سهم الغربية الاسلامية للتنمية العمرانية - معلومات مباشر",
              "باع واشترى نفس الكمية.. 5.16 مليون سهم في المصرية للمنتجعات",
              'تابعة لـ "القلعة" ترفع حصتها بالمصرية للتكرير إلى 27.1%',
              "رئيس مجلس إدارة بالم هيلز: شراء أراضي جديدة في الساحل"):
        assert c(t) == [], t
    assert agency.match("Elsewedy wins tower deal, shares of the company up سهم", agency.name_index({}), uni) != "ETEL.CA"


def test_stored_events_are_read_again_when_the_rules_change():
    now = dt.datetime(2026, 12, 25, 12, tzinfo=dt.timezone.utc)
    at = "2026-12-25T10:00+00:00"
    st = {"events_at": now.isoformat(), "events": [
        {"k": "1", "s": "ORWE.CA", "kind": "sell", "t": "كبار المستثمرين يبيعون أسهم في CIB وكليوباترا.. ويشترون في النساجون الشرقيون", "at": at},
        {"k": "2", "s": "SPMD.CA", "kind": "buy", "t": "سبيد ميديكال تقترح زيادة رأس المال المصدر 600 مليون جنيه", "at": at}]}
    wb.refresh_events(st, set(agency.AR), now, news=lambda *a, **k: [])
    assert [(e["s"], e["kind"]) for e in st["events"]] == [("ORWE.CA", "buy")] and st["rules"] == wb.RULES

import datetime as dt
import gzip
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pytest  # noqa: E402

import autopilot as ap  # noqa: E402
from engine import data  # noqa: E402

TODAY = dt.date(2026, 12, 10)


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Point every path autopilot writes to at a temp dir, so tests never touch the repository's data."""
    for d in ("docs", "data/library", ".cache/prices"):
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / "VERSION").write_text("9.9.9\n")
    monkeypatch.setattr(ap, "ROOT", str(tmp_path))
    monkeypatch.setattr(ap, "DOCS", str(tmp_path / "docs"))
    monkeypatch.setattr(ap, "LIB", str(tmp_path / "data" / "library"))
    monkeypatch.setattr(ap, "CACHE", str(tmp_path / ".cache" / "prices"))
    monkeypatch.setattr(ap.jr, "cairo_today", lambda: TODAY)
    return tmp_path


def _sig(**kw):
    s = {"generated_at": "2026-12-10T12:00:00Z", "health": {"asked": 200, "failed": 2, "stale_days": 0}, "errors": []}
    s.update(kw)
    return s


# ---------- check ----------
def test_check_missing_and_healthy(sandbox):
    probs, h = ap.check(None, None)
    assert probs[0]["what"] == "ملف الإشارات مش موجود" and h == {}
    probs, h = ap.check(_sig(), None)
    assert probs == [] and h["asked"] == 200


def test_check_flags_each_problem(sandbox):
    errs = [f"X{i}.CA: boom" for i in range(11)] + ["Y.CA: from TradingView (300 bars)"]
    sig = _sig(generated_at="2026-12-07T12:00:00Z", health={"asked": 200, "failed": 40, "stale_days": 4}, errors=errs)
    bt = {"run_check": {"alarm": True}}
    json.dump({"fetched_at": "2026-12-08T00:00:00+00:00"}, open(sandbox / "docs" / "news_feed.json", "w"))
    whats = [p["what"] for p in ap.check(sig, bt)[0]]
    assert any("آخر تشغيلة للإشارات من 3 يوم" in w for w in whats)
    assert any("آخر أسعار من 4 يوم" in w for w in whats)
    assert any("40 سهم من 200" in w for w in whats)
    assert "أخطاء كتير في تشغيلة الإشارات" in whats
    assert "نتيجة الاختبار اتحركت من غير سبب واضح" in whats
    assert any(w.startswith("الأخبار واقفة") for w in whats)
    fixable = [p for p in ap.check(sig, bt)[0] if p["fix"] == "cache"]
    assert len(fixable) == 1


def test_check_ignores_harmless_source_notes(sandbox):
    errs = [f"S{i}.CA: from TradingView (1 bars)" for i in range(30)] + [f"A{i}.CA: adjusted x" for i in range(30)]
    assert ap.check(_sig(errors=errs), None)[0] == []


# ---------- repair ----------
def test_repair_drops_only_old_cache_files(sandbox):
    cache = sandbox / ".cache" / "prices"
    old, new, meta = cache / "OLD_CA.csv.gz", cache / "NEW_CA.csv.gz", cache / "_meta.csv.gz"      # the names engine/data.py really writes
    for f in (old, new, meta):
        f.write_text("{}")
    past = dt.datetime.now().timestamp() - (ap.STALE_CACHE_DAYS + 5) * 86400
    os.utime(old, (past, past))
    os.utime(meta, (past, past))
    assert ap.repair([{"fix": "no"}]) == [] and old.exists()
    done = ap.repair([{"fix": "cache"}])
    assert not old.exists() and new.exists() and meta.exists() and "1" in done[0]


# ---------- news library ----------
def test_roll_up_and_library_dedupe(sandbox):
    lib = sandbox / "data" / "library"
    (lib / "2026" / "11").mkdir(parents=True)
    (lib / "2026" / "12").mkdir(parents=True)
    a = {"k": "a", "t": "خبر أ", "at": "2026-11-05T10:00:00+02:00"}
    b = {"k": "b", "t": "خبر ب", "at": "2026-12-09T10:00:00+02:00"}
    (lib / "2026" / "11" / "05.jsonl").write_text(json.dumps(a) + "\n" + json.dumps(a) + "\nnot json\n")
    (lib / "2026" / "12" / "09.jsonl").write_text(json.dumps(b) + "\n" + json.dumps(a) + "\n")
    assert ap.roll_up_library(TODAY) == 1                                # only the finished month is gzipped
    assert (lib / "2026" / "11" / "05.jsonl.gz").exists() and not (lib / "2026" / "11" / "05.jsonl").exists()
    assert (lib / "2026" / "12" / "09.jsonl").exists()
    with gzip.open(lib / "2026" / "11" / "05.jsonl.gz", "rt", encoding="utf-8") as f:
        assert f.read().count('"k": "a"') == 2
    rows = ap._library()
    assert sorted(r["k"] for r in rows) == ["a", "b"]


# ---------- diary ----------
def _out(**kw):
    o = {"at": "2026-12-10T20:00:00+00:00", "version": "9.9.9", "problems": [], "repaired": [],
         "events": {"events": [], "headlines": 5, "min_n": 20}, "name_candidates": [{"name": "شركة جديدة", "seen": 3}],
         "calibration": {"closed": 2, "min_n": 20}}
    o.update(kw)
    return o


def test_diary_writes_header_once_and_reports_changes(sandbox):
    bt = {"system": {"cagr_pct": 40, "max_drawdown_pct": -20}, "luck": {"cagr_median": 45.0, "cagr_p10": 30, "cagr_p90": 60,
                                                                       "dd_median": -22}, "trust_score": "12/13"}
    sig = {"journal": {"shadow": {"open": 1, "closed": 4, "win_rate_pct": 50.0}}}
    out = _out()
    L = ap.diary(out, {"bt_cagr": 40.0}, sig, bt, ["ABC.CA 2026-01-01 x1/2"])
    text = "\n".join(L)
    assert "فحص البيانات والتشغيل: سليم" in text and "شركة جديدة" in text and "عائد سنوي واقعي 45.0%" in text
    assert "(اتغيّر من 40.0%)" in text and "دفتر الظل: 1 مفتوحة، 4 مقفولة" in text and "ABC.CA" in text
    assert out["bt_cagr"] == 45.0
    out2 = _out(problems=[{"what": "مشكلة"}], repaired=["صلّح"], name_candidates=[{"name": "شركة جديدة", "seen": 3}])
    L2 = "\n".join(ap.diary(out2, {"name_candidates": [{"name": "شركة جديدة"}]}, None, None, []))
    assert "مشاكل لقاها: مشكلة" in L2 and "صلّح لوحده" in L2 and "أسماء شركات جديدة" not in L2
    log = (sandbox / "data" / "learning_log.md").read_text(encoding="utf-8")
    assert log.count("# سجل تعلّم البرنامج") == 1 and log.count("## 2026-12-10") == 2


# ---------- main end to end (offline) ----------
def test_main_offline_writes_learned_and_history(sandbox, monkeypatch):
    docs = sandbox / "docs"
    json.dump(_sig(quotes={"AAA.CA": {}, "BBB.CA": {}}), open(docs / "signals.json", "w"))
    json.dump({"profiles": {}}, open(docs / "universe.json", "w"))
    monkeypatch.setattr(ap.data, "fetch_universe",
                        lambda *a, **k: ({s: data.synthetic(s, n=120) for s in ("AAA.CA", "BBB.CA")}, None, "none",
                                         ["AAA.CA: adjusted 2026-01-01 x1/2"]))
    monkeypatch.setattr(ap.employee, "write", lambda *a, **k: {"model": "template"})
    monkeypatch.setattr(ap.employee_life, "live", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("skip")))
    out = ap.main(out_dir=str(docs), provider="synthetic")
    assert out["version"] == "9.9.9" and out["adjusted"] == ["AAA.CA 2026-01-01 x1/2"]
    saved = json.load(open(docs / "learned.json", encoding="utf-8"))
    assert saved["calibration"]["closed"] == 0 and saved["problems"] == []
    hist = (sandbox / "data" / "autopilot.jsonl").read_text().strip().splitlines()
    assert len(hist) == 1 and json.loads(hist[0])["problems"] == 0

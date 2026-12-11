import datetime as dt
import io
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from engine import news  # noqa: E402

NOW = dt.datetime(2026, 12, 10, 12, 0, tzinfo=dt.timezone.utc)


def test_parse_clamps_scores_and_normalises_symbols():
    out = news._parse('هنا {"EGX:hrho": {"score": 5, "summary": "خبر", "date": "2026-12-01"},'
                      ' "SNFC.CA": {"score": "x"}, "BAD": 3} تمام')
    assert out["HRHO.CA"]["score"] == 1.0 and out["SNFC.CA"]["score"] == 0.0 and "BAD.CA" not in out
    assert news._parse("no json") == {} and news._parse("{broken") == {}
    assert len(news._parse('{"A": {"score": 0, "summary": "' + "ن" * 500 + '"}}')["A.CA"]["summary"]) == 200


def test_prompts_name_every_symbol():
    p = news._prompt(["HRHO.CA", "SNFC.CA"], {"HRHO.CA": "هيرميس"})
    assert "HRHO (هيرميس)" in p and "SNFC" in p
    ph = news._prompt_headlines({"HRHO.CA": ["a"], "SNFC.CA": []}, {})
    assert "* a" in ph and "مفيش عناوين" in ph


def test_headlines_parses_rss_and_survives_errors(monkeypatch):
    rss = b"<rss><channel><item><title>T1</title><pubDate>Wed, 09 Dec 2026 10:00</pubDate></item></channel></rss>"
    calls = iter([io.BytesIO(rss), OSError("down")])

    def fake(req, timeout=0):
        r = next(calls)
        if isinstance(r, Exception):
            raise r
        return r
    monkeypatch.setattr("urllib.request.urlopen", fake)
    out = news.headlines(["A.CA", "B.CA"], {})
    assert out["A.CA"] == ["Wed, 09 Dec 2026: T1"] and out["B.CA"] == []


def test_check_without_key_reports_no_key_and_writes_cache(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    p = tmp_path / "news.json"
    got, status = news.check(["A.CA"], str(p), now=NOW)
    assert got == {} and status == "no_key" and json.load(open(p, encoding="utf-8"))["status"] == "no_key"


def test_check_uses_fresh_cache_and_asks_only_for_stale(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret")
    p = tmp_path / "news.json"
    fresh = (NOW - dt.timedelta(hours=1)).isoformat()
    stale = (NOW - dt.timedelta(hours=9)).isoformat()
    json.dump({"items": {"A.CA": {"score": 0.5, "summary": "x", "date": None, "at": fresh},
                         "B.CA": {"score": 0.1, "summary": "y", "date": None, "at": stale}}}, open(p, "w"))
    asked = []

    def fake_call(key, prompt, search=True):
        asked.append(prompt)
        return '{"B": {"score": -0.4, "summary": "جديد", "date": null}}', "m1"
    monkeypatch.setattr(news, "_call", fake_call)
    got, status = news.check(["A.CA", "B.CA", "C.CA"], str(p), now=NOW)
    assert status == "ok" and len(asked) == 1 and "A (" not in asked[0].replace("- A.CA", "")
    assert got["A.CA"]["score"] == 0.5 and got["B.CA"]["score"] == -0.4
    assert got["C.CA"]["summary"] == "مفيش أخبار مهمة"  # asked, nothing returned: neutral, not invented


def test_check_falls_back_to_headlines_and_never_leaks_key(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret")
    p = tmp_path / "news.json"
    seq = []

    def fake_call(key, prompt, search=True):
        seq.append(search)
        if search:
            raise RuntimeError("quota secret exhausted")
        return '{"A": {"score": 0.3, "summary": "ok", "date": null}}', "m2"
    monkeypatch.setattr(news, "_call", fake_call)
    monkeypatch.setattr(news, "headlines", lambda *a, **k: {"A.CA": ["h"]})
    got, status = news.check(["A.CA"], str(p), now=NOW)
    assert seq == [True, False] and got["A.CA"]["score"] == 0.3
    saved = json.load(open(p, encoding="utf-8"))
    assert "secret" not in saved["grounding_error"] and "عناوين Google News" in saved["model"]

    def boom(key, prompt, search=True):
        raise RuntimeError("all down secret")
    monkeypatch.setattr(news, "_call", boom)
    errs = []
    got, status = news.check(["Z.CA"], str(p), now=NOW, errors=errs)
    assert status.startswith("error") and "secret" not in status and errs and "secret" not in errs[0]

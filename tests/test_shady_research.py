import io
import json
import os
import sys
import urllib.error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pytest  # noqa: E402

from engine import news, shady_mind as sm  # noqa: E402

WIKI_SEARCH = json.dumps({"query": {"search": [{"title": "Candlestick chart"}]}}).encode()
WIKI_SUMMARY = json.dumps({"extract": "نص عن الشموع", "content_urls": {"desktop": {"page": "https://w/x"}}}).encode()
RSS = b"<rss><channel><item><title>\xd8\xae\xd8\xa8\xd8\xb1 1</title></item></channel></rss>"
ARXIV = (b'<feed xmlns="http://www.w3.org/2005/Atom"><entry><title> A  paper </title><summary>abs  tract</summary>'
         b"<id>http://arxiv.org/abs/1</id></entry></feed>")


def _fake_get(url, timeout=20):
    if "wikipedia.org/w/api.php" in url:
        return WIKI_SEARCH
    if "wikipedia.org/api/rest_v1" in url:
        return WIKI_SUMMARY
    if "arxiv.org" in url:
        return ARXIV
    if "news.google.com" in url:
        return RSS
    raise OSError(url)


def test_json_extracts_object_fences_and_truncated_summary():
    assert sm._json('```json\n{"a": 1}\n```') == {"a": 1}
    assert sm._json('كلام {"summary": "x"} كلام') == {"summary": "x"}
    assert sm._json('{"summary": "مقطوع ولسه') == {"summary": "مقطوع ولسه"}
    assert sm._json("{broken json") == {} and sm._json(None) == {} and sm._json("nothing") == {}
    assert sm._json('{"summary": "a\\"b", oops') == {"summary": 'a\\"b'}


def test_open_sources_collects_wikipedia_arxiv_and_news(monkeypatch):
    monkeypatch.setattr(sm, "_get", _fake_get)
    out = sm.open_sources("ما هي الشموع", kw={"ar": "شموع", "en": "candlestick"})
    titles = [t for t, _, _ in out]
    assert titles[0].startswith("ويكيبيديا: Candlestick chart") and out[0][1] == "https://w/x"
    assert any(t.startswith("بحث (arXiv): A paper") for t in titles) and out[[t for t in titles].index("بحث (arXiv): A paper")][2] == "abs tract"
    assert titles[-1].startswith("أخبار جوجل") and "خبر 1" in out[-1][2]


def test_open_sources_survives_every_source_failing(monkeypatch):
    monkeypatch.setattr(sm, "_get", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    assert sm.open_sources("سؤال") == []


def test_research_open_keeps_only_sources_the_model_used(monkeypatch):
    monkeypatch.setattr(sm, "_get", _fake_get)
    calls = []

    def fake_call(key, prompt, search=True):
        calls.append(prompt)
        if len(calls) == 1:
            return '{"ar": "شموع", "en": "candlestick"}', "m"
        return '{"summary": "ملخص", "used": [3]}', "m2"
    monkeypatch.setattr(news, "_call", fake_call)
    text, srcs, model = sm.research_open("k", "سؤال", 'رد بـ JSON {"summary": ""}')
    assert len(srcs) == 1 and srcs[0]["title"].startswith("بحث (arXiv)") and model.endswith("(مصادر مفتوحة)")
    assert "[1] ويكيبيديا" in calls[1] and "[3] بحث" in calls[1]


def test_research_open_without_any_source_raises(monkeypatch):
    monkeypatch.setattr(sm, "_get", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    monkeypatch.setattr(news, "_call", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no")))
    with pytest.raises(RuntimeError, match="no open source answered"):
        sm.research_open("k", "سؤال", "tail")


def _resp(obj):
    return io.BytesIO(json.dumps(obj).encode())


def test_research_uses_grounded_search_and_reports_sources(monkeypatch):
    seen = {}

    def fake(req, timeout=0):
        seen["headers"] = dict(req.header_items())
        seen["body"] = json.loads(req.data)
        return _resp({"candidates": [{"content": {"parts": [{"text": "thinking", "thought": True}, {"text": '{"summary":"s"}'}]},
                                      "groundingMetadata": {"groundingChunks": [{"web": {"uri": "https://a", "title": "T" * 200}},
                                                                                {"web": {}}]}}]})
    monkeypatch.setattr("urllib.request.urlopen", fake)
    before = news.USED["gemini"]
    text, srcs, model = sm.research("KEY", "ما هو RSI؟", lesson="درس")
    assert text == '{"summary":"s"}' and srcs == [{"title": "T" * 90, "uri": "https://a"}] and model == news.MODELS[0]
    assert news.USED["gemini"] == before + 1
    assert seen["headers"]["X-goog-api-key"] == "KEY" and "درس" in seen["body"]["contents"][0]["parts"][0]["text"]
    assert "KEY" not in json.dumps(seen["body"])           # the key travels in a header, never in the prompt/body


def test_research_tries_next_model_then_open_sources_then_raises(monkeypatch):
    calls = []

    def fake(req, timeout=0):
        calls.append(req.full_url)
        if len(calls) == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "quota", {}, None)
        return _resp({"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})
    monkeypatch.setattr("urllib.request.urlopen", fake)
    text, srcs, model = sm.research("K", "سؤال")
    assert text == "ok" and srcs == [] and model == news.MODELS[1] and len(calls) == 2

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: (_ for _ in ()).throw(TimeoutError()))
    monkeypatch.setattr(sm, "research_open", lambda *a, **k: ("open", [{"title": "w", "uri": "u"}], "m (مصادر مفتوحة)"))
    assert sm.research("K", "سؤال")[2].endswith("(مصادر مفتوحة)")
    monkeypatch.setattr(sm, "research_open", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("none")))
    with pytest.raises(RuntimeError, match="TimeoutError.*open sources: none"):
        sm.research("K", "سؤال")

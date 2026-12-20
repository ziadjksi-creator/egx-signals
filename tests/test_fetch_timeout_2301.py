"""2.30.1: a request that never answers must give up and let the next refresh ask again (a phone sat on 31-hour-old
data because one stuck signals.json request was shared by every later refresh)."""
import pathlib
import re

HTML = (pathlib.Path(__file__).resolve().parents[1] / "docs" / "index.html").read_text(encoding="utf-8")


def test_requests_time_out():
    body = re.search(r"async function getJSON1\(u\)\{.*?\n  return v\}", HTML, re.S).group(0)
    assert "AbortController" in body and "ac.abort()" in body and "signal:ac.signal" in body
    assert "SIGFAIL=true" in body and "SIGFAIL=false" in body


def test_stale_note_names_the_phone_connection():
    assert "الموبايل مش قادر يجيب البيانات الجديدة دلوقتي" in HTML
    # the forecast card tries again instead of showing a loading skeleton forever
    assert "Date.now()-renderDash._f>60000" in HTML

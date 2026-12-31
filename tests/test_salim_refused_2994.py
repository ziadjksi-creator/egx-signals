"""2.99.4: زياد said no to fewer tabs and one type scale (31 Dec). A refused check is never proposed again, even after the
proposal itself rolls off the last-30 list."""
import json

from engine import designer


def test_refused_check_stays_refused():
    st = {}
    d = designer.D(st)
    d["proposals"] = [{"id": "d:1", "check": "tabs", "title": "x", "status": "في طابور الكود"}]
    designer.answer(st, "d:1", "مش موافق", "2026-12-31", "2026-12-31T20:00:00Z")
    assert "tabs" in d["refused"]
    d["proposals"] = []           # rolled off
    a = {"checks": [{"key": "tabs", "ok": False, "value": 6, "ar": "6 تبويبات", "src": "HIG"}]}
    assert designer.propose(st, a, "2027-01-01", "2027-01-01T20:00:00Z") == []


def test_owner_answer_recorded():
    e = json.load(open("docs/employee.json", encoding="utf-8"))
    assert {"tabs", "type_scale"} <= set(e["design"].get("refused", []))

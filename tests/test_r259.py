"""2.62.0: فيلدي, how to hold the pick (lab_myfield5/6). Information only: the pick and its rule are unchanged."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
H = (ROOT / "docs/index.html").read_text(encoding="utf-8")


def test_hold_study_is_in_the_engine_and_the_file():
    from engine import myfield
    h = myfield.STUDY["hold"]
    assert h["rows"][0]["k"] == "hold5" and h["x5"] == h["rows"][0]["x"]
    assert {r["k"] for r in h["rows"]} >= {"hold5", "split5", "st5", "hold1"}
    assert "lab_myfield6.py" in myfield.STUDY["source"]
    j = json.loads((ROOT / "docs/myfield.json").read_text(encoding="utf-8"))
    assert j["study"]["hold"]["x5"] == h["x5"]


def test_page_shows_the_hold_box_as_information():
    assert "function mfHold(S,T)" in H and "${mfHold(S,T)}" in H
    assert "الاختيار نفسه ما اتغيرش" in H
    assert "function nthSess(ds,n)" in H


def test_pick_rule_unchanged():
    from engine import myfield
    assert myfield.STEADY_TOP == 0.10
    assert myfield.STUDY["main"]["x5"] == 2.25

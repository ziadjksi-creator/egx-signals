"""2.84.0: the forecast study for فيلدي (lab_myfield7-9) is on the page, and the pick stays the one that won before 2024."""
import json
import re
from pathlib import Path

from engine import myfield

ROOT = Path(__file__).resolve().parents[1]


def test_forecast_study_keeps_the_pick_that_won_on_the_seen_years():
    F = myfield.STUDY["forecast"]
    now = [r for r in F["rows"] if r.get("now")]
    assert len(now) == 1 and len(F["rows"]) >= 8
    assert all(now[0]["x"][0] >= r["x"][0] for r in F["rows"])      # chosen on 2019-2023 only
    assert F["ic_new"][0] > F["ic"][0] and F["ic_new"][1] > F["ic"][1]
    for k in ("lab_myfield7", "lab_myfield8", "lab_myfield9"):
        assert k in myfield.STUDY["source"] and (ROOT / "tools" / f"{k}.py").exists()


def test_page_shows_the_study_folded_and_says_it_is_not_sure():
    s = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    fn = re.search(r"function mfTried\(S\)\{.*?\n(?=function )", s, re.S).group(0)
    assert "<details class=\"mfhold mftried\"" in fn and "مش مضمون" in fn and "مضمون." not in fn.replace("مش مضمون", "")
    assert "${mfTried(S)}" in s
    d = json.loads((ROOT / "docs" / "myfield.json").read_text(encoding="utf-8"))
    assert d["study"]["forecast"] == json.loads(json.dumps(myfield.STUDY["forecast"]))

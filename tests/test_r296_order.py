"""2.96.0: الرئيسية, فيلدي and مقارناتي can be put in your own order, kept on the phone, and nothing is removed."""
from pathlib import Path

S = (Path(__file__).resolve().parents[1] / "docs" / "index.html").read_text(encoding="utf-8")


def test_three_places_can_be_ordered_and_reset():
    js = S[S.index("2.96.0 رتّب بإيدك"):]
    for k in ("{k:'dash',sel:'#dash'", "{k:'mf',sel:'#dash section.mf'", "{k:'duo',sel:'#duo'"):
        assert k in js, k
    assert "store.set('ord_'+c.k" in js and "store.set('ordh_'+c.k" in js
    assert "data-ordx=\"reset\"" in js and "رجّع الأصلي" in js


def test_hiding_only_hides_and_rows_work_without_drag():
    js = S[S.index("2.96.0 رتّب بإيدك"):]
    assert "el.hidden=h&&!on" in js          # hidden blocks stay in the page, shown again in edit mode
    assert 'data-om="-1"' in js and 'data-om="1"' in js   # up and down buttons for anyone who can't drag
    assert ".ordbar button{min-width:44px;min-height:40px" in S


def test_myfield_blocks_have_stable_names_2981():
    h = open("docs/index.html", encoding="utf-8").read()
    for k in ("mfg:", "mfprev:", "mfx:", "mfak:", "mftr:"):
        assert k in h[h.index("const ORDN="):h.index("const ORDN=") + 600]
    assert ".ordgo:not(details){font-size:0!important}" in h


def test_thursday_note_2985():
    assert open("docs/index.html", encoding="utf-8").read().count("mfDow(T.date)") == 2
    h = open("docs/index.html", encoding="utf-8").read()
    assert "function mfDow(d)" in h and "getUTCDay()!==4" in h
    assert "${mfDow(T.date)}" in h and "mfdow:" in h
    assert "الاختيار نفسه ما اتغيرش" in h[h.index("function mfDow"):h.index("function mfDow") + 900]


def test_sector_shown_29811():
    h = open("docs/index.html", encoding="utf-8").read()
    assert "function secOf(s)" in h and "ln('القطاع'" in h and "secOf(x.s)" in h

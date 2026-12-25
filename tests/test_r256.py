"""2.56 checks: the home market-info boxes share one tabbed card (nothing removed), the stock sheet says the
technical gauge is not the decision, and the entry ladder warns when the system has closed entries."""
from pathlib import Path

H = Path(__file__).resolve().parents[1].joinpath("docs", "index.html").read_text(encoding="utf-8")


def test_home_info_in_one_tabbed_card():
    assert "${hFold('nws'" in H and ",mktTabs()," in H
    body = H[H.index("function mktTabs(){"):H.index("function newsMovers(){")]
    for f in ("newsMovers()", "wbBox()", "volBox()"):
        assert f in body                      # all three boxes still there, one per tab
    assert "data-mt=" in body and "data-mtp=" in body and "store.set('mtab'" in body


def test_gauge_and_ladder_notes():
    assert "ده رأي المؤشرات الفنية لوحدها" in H
    i = H.index("<h3>📐 لو دخلت بقواعد النظام</h3>${ladder(p)}")
    assert "gate_closed?" in H[i:i + 400] and "مش دعوة إنك تدخل دلوقتي" in H[i:i + 400]

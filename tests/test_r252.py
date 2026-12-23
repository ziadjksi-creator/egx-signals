"""2.52.0: levels drawn on the stock chart, and the company's own numbers in the fundamentals."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

HTML = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text(encoding="utf-8")


def _slice(a, b):
    i = HTML.index(a)
    return HTML[i:HTML.index(b, i)]


def _node(js):
    if not shutil.which("node"):
        pytest.skip("node missing")
    return subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout


def test_chart_levels_are_wired_into_drawpx():
    body = _slice("function drawPx(s){", "\n/* 2.5.0")
    for k in ("pxCandles(SV)", "pxFib(mn,mx,up)", "pxLvBox(SV,lvOn,mn,mx,up,lab,LV,CD)", "data-pxlv", ".concat(LV.map(z=>z[0]))"):
        assert k in body, k


def test_fib_candles_and_levels_box():
    src = _slice("const PXCANDLE=", "function drawPx(s){")
    js = ("const L=v=>v,f=v=>(+v).toFixed(2),esc=s=>s;\n" + src +
          "const S={sup:9,res:12,ev:[['hammer','المطرقة'],['macd_cross','تقاطع الماكد']],bev:[['tweezer_top','قمة الملقاط']]};"
          "const CD=pxCandles(S);"
          "console.log(JSON.stringify({fu:pxFib(10,20,true),fd:pxFib(10,20,false),cd:CD,"
          "box:pxLvBox(S,true,10,20,true,'3 شهور',[[12,'مقاومة','#f00']],CD),off:pxLvBox(S,false,10,20,true,'x',[],[])}))")
    o = json.loads(_node(js))
    assert [round(x[0], 2) for x in o["fu"]] == [16.18, 15.0, 13.82]      # from the high back down in a rise
    assert [round(x[0], 2) for x in o["fd"]] == [13.82, 15.0, 16.18]      # from the low up in a fall
    assert o["cd"] == [["المطرقة", 1], ["قمة الملقاط", -1]]               # indicator events are not candles
    assert "مقاومة 12.00" in o["box"] and "الدعم 9.00 بعيد عن السعر" in o["box"]
    assert "⬆️ المطرقة (النهارده)" in o["box"] and "⬇️ قمة الملقاط (آخر 3 جلسات)" in o["box"]
    assert "مش إشارة شراء أو بيع" in o["box"] and "فيبوناتشي" not in o["off"].split("</button>")[1]


def test_fund_numbers_show_source_time_sector_and_earnings():
    src = _slice("function fundNums(s){", "function snowSvg(F){")
    uni = {"generated_at": "2026-12-23T00:00:37Z", "profiles": {"COMI.CA": {
        "sector": "Finance", "price_earnings_ttm": 6.482, "pb": 1.868, "eps": 20.116, "dividends_yield": 4.743,
        "return_on_equity": 29.234, "rev_growth": 10.517, "ni_growth": -0.676, "debt_to_equity": 0.216,
        "current_ratio": 0.436, "market_cap_basic": 430715952450, "earnings_release_date": "2026-11-10",
        "earnings_release_next_date": "2027-02-24"}, "X.CA": {"sector": "Finance"}}}
    stk = {"medians": {"market": {"price_earnings_ttm": 11.2, "dividends_yield": 3.9},
                       "sector": {"price_earnings_ttm": {"Finance": 8.8}, "pb": {"Finance": 2.25}}}}
    js = (f"const UNI={json.dumps(uni)},STK={json.dumps(stk)};const L=v=>v,sgp=(v,d)=>(v>0?'+':'')+v.toFixed(d)+'%';"
          "const cairoDay=()=>'2026-12-23';\n" + src +
          "console.log(JSON.stringify([fundNums('COMI.CA'),fundNums('X.CA'),fundNums('NONE.CA')]))")
    a, b, c = json.loads(_node(js))
    for k in ("مكرر الربحية (آخر 12 شهر)", "6.5", "قطاعه 8.8", "السوق 11.2", "السعر للقيمة الدفترية", "1.87",
              "عائد التوزيعات", "4.7%", "السوق 3.9%", "430.7 مليار ج", "آخر نتايج مالية", "النتايج الجاية (متوقعة)",
              "بعد 63 يوم", "المصدر TradingView", "بتوقيت مصر", "−0.7%".replace("−", "-")):
        assert k in a, k
    assert b == "" and c == ""      # nothing invented when a company publishes nothing


def test_fund_numbers_sit_in_the_fundamentals_section():
    i = HTML.index("<h3>🧾 الأساسيات</h3>")
    assert "${fundNums(s)}" in HTML[i:i + 1500]


def test_level_labels_do_not_pile_up():
    src = _slice("const PXCANDLE=", "function drawPx(s){")
    js = ("const L=v=>v,f=v=>(+v).toFixed(2),esc=s=>s;\n" + src +
          "const Y=v=>200-v;console.log(pxLvSvg([[150,0.382],[100.5,0.5],[99.8,0.618]],[[100,'دعم','#0f0']],Y,4,356))")
    out = _node(js).replace("\u2066", "").replace("\u2069", "")
    assert out.count("<line") == 4                      # every level keeps its line
    assert "دعم 100.00" in out and "فيبو 38.2%" in out
    assert "فيبو 50%" in out                            # pushed under its line instead of on top of the support label
    assert "فيبو 61.8%" not in out                      # no free slot left, so only its line stays
    assert 'direction="rtl"' in out and 'x="342.0"' in out   # clear of the last-price dot at the right edge


def test_level_numbers_are_bidi_isolated():
    assert "' \\u2066'+f(y)+'\\u2069'" in HTML and "'%\\u2069'" in HTML

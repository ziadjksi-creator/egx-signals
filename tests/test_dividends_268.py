"""2.68.0: the page says in words why a price that went ex-dividend fell, and counts the tax a listed company withholds."""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")


def _note(divs, px, day="2026-12-25"):
    src = HTML[HTML.index("function divNote(s,px){"):HTML.index("function fillEGP(x){")]
    js = (f"const DATA={{dividends:{json.dumps({'A.CA': divs})}}},cairoDay=()=>'{day}',L=v=>v,f=v=>(+v).toFixed(2);\n{src}"
          f"\nconsole.log(JSON.stringify([divNote('A.CA',{px}),divNote('A',{px}),divNote('B.CA',{px})]))")
    a, b, c = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert a == b and c == ""
    return a


def test_dividend_note_speaks_only_when_it_matters():
    paid = _note([["2026-12-21", 4.0]], 50)
    assert "وزّع 4.00" in paid and "8.0%" in paid and "21 ديسمبر" in paid and "مش خسارة" in paid
    assert "هيوزع 4.00" in _note([["2026-12-28", 4.0]], 50)
    last = _note([["2026-01-10", 2.0], ["2026-06-01", 1.0]], 50)
    assert "السنة اللي فاتت وزّع 2.00" in last and "10 يناير" in last and "لو كررها" in last                 # a date from last year is never a promise
    assert _note([["2026-06-01", 1.0]], 50) == "" and _note([["2026-12-21", 4.0]], 0) == ""


def test_listed_dividend_tax_is_the_same_everywhere():
    from engine import book
    assert "const DIV_TAX=0.05;" in HTML and book.DIV_TAX == 0.05
    assert "div=_keep_feed(data.DIVIDENDS, divs_, since_)" in (ROOT / "run.py").read_text(encoding="utf-8")
    assert "divNote(x.s,x.px)" in HTML and "S.div>0" in HTML

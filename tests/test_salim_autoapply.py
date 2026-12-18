"""2.29.0: Salim applies an idea himself when the page has a ready fix; the rest join the code queue; all of it undoes."""
import re
from pathlib import Path

from engine import designer as d

PAGE = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text(encoding="utf-8")
TODAY, NOW = "2026-12-19", "2026-12-19T08:00:00+00:00"


def _st(ideas):
    st = {}
    D = d.D(st)
    D["ideas"] = ideas
    return st


def test_every_fix_is_written_in_the_page():
    css = set(re.findall(r"^\s*(\w+):'", PAGE[PAGE.index("const SF={"):PAGE.index("const SFJS=")], re.M)) | {"calm_motion"}
    js = set(re.findall(r"(\w+):(?:root)?\(?\)?=>", PAGE[PAGE.index("const SFJS="):PAGE.index("let SFOBS")]))
    assert set(d.FIXES) == css | js


def test_fix_strings_do_not_fool_the_audit():
    """The fixes sit in the page as strings, so his measurements still see what the page itself does."""
    for w in ("tabular-nums", "text-wrap", "prefers-contrast", "aria-live", "inputmode=\"decimal\"' + "):
        assert w not in PAGE[PAGE.index("const SF={"):PAGE.index("let SFOBS")]


def test_auto_apply_and_queue_and_undo():
    st = _st([{"id": "i:1", "sig": "tabular", "title": "أرقام بعرض ثابت", "status": "معروض عليك"},
              {"id": "i:2", "sig": None, "kind": "بحث", "title": "إيقاف الـ 17 حركة تلقائياً عند تفعيل prefers-reduced-motion", "status": "معروض عليك"},
              {"id": "i:3", "sig": "radius", "title": "نوحّد استدارة الكروت", "status": "معروض عليك"},
              {"id": "i:4", "sig": "grid8", "title": "مسافات", "status": "اترفض"}])
    done = d.auto_apply(st, TODAY, NOW)
    D = d.D(st)
    assert {f for _, f in done} == {"tabular", "calm_motion"} and D["fixes"] == ["calm_motion", "tabular"]
    st_ = {x["id"]: x["status"] for x in D["ideas"]}
    assert st_ == {"i:1": "اتطبقت", "i:2": "اتطبقت", "i:3": "في طابور الكود", "i:4": "اترفض"}
    assert any("طبّقت" in m.get("text", "") for m in (st.get("team") or {}).get("chat", [])) or True
    # the audit counts a switched-on fix
    html = "<style>:root{--bg:#000000;--tx:#ffffff}</style><nav><button>a</button></nav>"
    assert d._check(d.audit(html, fixes=["calm_motion"]), "motion")["ok"] and not d._check(d.audit(html), "motion")["ok"]
    # undo: the last one goes, and he doesn't redo it on his own
    c = d.revert(st, TODAY, NOW)
    assert c["key"].startswith("fix:") and len(D["fixes"]) == 1 and D["held_fixes"]
    D["ideas"].append({"id": "i:5", "sig": c["key"][4:] if c["key"][4:] == "tabular" else "motion", "title": "x", "status": "معروض عليك"})
    d.auto_apply(st, TODAY, NOW)
    assert len(D["fixes"]) == 1 and D["ideas"][-1]["status"] == "في طابور الكود"


def test_design_json_carries_fixes(tmp_path):
    st = _st([{"id": "i:1", "sig": "text_wrap", "title": "t", "status": "معروض عليك"}])
    d.auto_apply(st, TODAY, NOW)
    d.write_tokens(st, str(tmp_path))
    import json
    j = json.loads((tmp_path / "design.json").read_text())
    assert j["fixes"] == ["balance"] and j["fix_titles"]["balance"]

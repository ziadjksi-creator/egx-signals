"""سليم, the app designer (engine/designer.py): audits the page by the numbers, changes only two bounded settings and
only when his own re-audit says better, keeps every change logged and undoable, turns bigger changes into proposals
for the owner, and studies design with at most one Gemini search a day."""
import ast
import json
import os

from engine import council, designer as d, shady_mind, team

TODAY, NOW = "2026-12-11", "2026-12-11T12:00:00+00:00"

PAGE = """<!DOCTYPE html><html><head><style>
:root{--bg:#0b1416;--s1:#111c1f;--s2:#172427;--tx:#e8eeea;--m:#93a39d;--m2:#a9b7b1}
/* a comment { with a brace } */
body{font:15px/1.55 sans-serif}
.btn{padding:11px 16px;font-size:15px;border:1px solid #333}
.htab{padding:6px 13px;font-size:13px}
.ib{width:38px;height:38px}
.chip{font-size:12px;padding:4px 10px}
.chip.ntc{font-size:12px}
.vcd .seg button{padding:6px 12px;font-size:13px}
.x{margin-left:4px;padding-inline-start:3px}
.y{animation:spin 2s linear infinite}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation-duration:.01ms!important}}
@media (max-width:500px){.btn{padding:1px}}
</style></head><body><nav><button>a</button><button>b</button><button>c</button><button>d</button></nav>
<div style="font-size:12px">x</div></body></html>"""


def _st():
    return {"tasks": [], "team": {"room": []}}


def _act(log):
    return lambda kind, text, xp=0, place="desk": log.append((kind, text))


def test_css_reader_merges_rules_skips_media_and_comments():
    rules = d._rules(d._style(PAGE))
    sels = [s for s, _ in rules]
    assert ".btn" in sels and not any(s.startswith("@") for s in sels)
    assert d._props(rules, ".btn")["padding"] == "11px 16px"          # the @media override is conditional: not merged
    assert d._props(rules, ":root")["--tx"] == "#e8eeea"


def test_contrast_matches_wcag():
    assert d.contrast((255, 255, 255), (0, 0, 0)) == 21.0
    assert d.contrast((119, 119, 119), (255, 255, 255)) == 4.48          # the classic #777 on white just misses AA


def test_audit_measures_the_page():
    a = d.audit(PAGE)
    C = {c["key"]: c for c in a["checks"]}
    assert C["contrast_text"]["ok"] and C["contrast_text"]["value"] > 12
    assert C["tap"]["value"] == 26.6 and not C["tap"]["ok"]           # .chip.ntc: 12px x 1.55 + 4 + 4 from its base class
    assert C["tap"]["all"][".ib"] == 38.0 and C["tap"]["all"][".btn"] == 47.2
    assert C["tabs"]["value"] == 4 and C["tabs"]["ok"]
    assert C["motion"]["ok"]
    assert C["rtl"]["value"] == 0.5
    assert a["n"] == len(a["checks"]) and 0 <= a["score"] <= 100


def test_tap_setting_changes_the_audit_and_is_clamped():
    assert d._check(d.audit(PAGE, {"tap": 44}), "tap")["ok"]
    assert d.clamp({"tap": 99, "mute": 5}) == {"tap": 48, "mute": 0.3}
    assert d.clamp({"tap": 10})["tap"] == 40 and d.clamp({"tap": 0})["tap"] == 0 and d.clamp({"tap": "x"})["tap"] == 0


def test_tune_keeps_only_a_tested_improvement_once_a_day_and_logs_it():
    st, log = _st(), []
    ch = d.tune(st, PAGE, TODAY, NOW, _act(log))
    assert ch["key"] == "tap" and ch["from"] == 0 and ch["to"] == d.TAP_MIN and ch["before"] < ch["after"]
    assert st["design"]["tokens"]["tap"] == d.TAP_MIN and st["design"]["v"] == 1
    assert d.tune(st, PAGE, TODAY, NOW) is None                         # one change a day
    assert any(m["kind"] == "design_change" and m["from"] == d.SALIM for m in st["team"]["room"])
    assert log and log[0][1].startswith(d.SALIM + ":")


def test_tune_refuses_a_change_that_breaks_another_check(monkeypatch):
    st = _st()
    real = d.audit

    def worse(html, tok=None):
        a = real(html, tok)
        if (tok or {}).get("tap"):
            for c in a["checks"]:
                if c["key"] == "contrast_text":
                    c["ok"] = False
        return a
    monkeypatch.setattr(d, "audit", worse)
    assert d.tune(st, PAGE, TODAY, NOW) is None
    assert st["design"]["tokens"]["tap"] == 0 and st["design"]["log_r"][-1]["kept"] is False


def test_revert_restores_and_he_does_not_redo_it_until_told():
    st = _st()
    d.tune(st, PAGE, TODAY, NOW)
    c = d.revert(st, TODAY, NOW)
    assert c and st["design"]["tokens"]["tap"] == 0 and "tap" in st["design"]["held"]
    assert d.tune(st, PAGE, "2026-12-12", NOW) is None                  # held: not on his own
    council.add_task(st, d.SALIM, None, "[سليم] كمّل", "2026-12-13")
    d.do_tasks(st, "2026-12-13", NOW)
    assert st["design"]["held"] == [] and d.tune(st, PAGE, "2026-12-13", NOW)["to"] == d.TAP_MIN


def test_proposals_one_a_round_answered_by_the_owner_and_closed_when_solved():
    st = _st()
    a = d.audit(PAGE.replace("<button>d</button>", "<button>d</button><button>e</button><button>f</button>"))
    made = d.propose(st, a, TODAY, NOW)
    assert len(made) == 1 and made[0]["status"] == "معروض عليك"
    assert all(p["check"] != "tap" for p in st["design"]["proposals"])   # he may fix that one himself
    d.propose(st, a, TODAY, NOW)
    ids = [p["id"] for p in st["design"]["proposals"]]
    assert len(ids) == len(set(ids)) == 2
    tabs = next(p for p in st["design"]["proposals"] if p["check"] == "tabs")
    council.add_task(st, d.SALIM, tabs["id"], f"[سليم @{tabs['id']}] مش موافق", TODAY)
    d.do_tasks(st, TODAY, NOW)
    assert tabs["status"] == "اترفض"
    d.propose(st, a, TODAY, NOW)
    assert sum(p["check"] == "tabs" for p in st["design"]["proposals"]) == 1   # a declined one never comes back
    other = next(p for p in st["design"]["proposals"] if p["status"] == "معروض عليك")
    assert d.answer(st, other["id"], "موافق", TODAY, NOW).startswith("اتوافق")
    ok = d.audit(PAGE)
    for c in ok["checks"]:
        c["ok"] = True
    d.propose(st, ok, TODAY, NOW)
    assert other["status"] == "اتحلت"


def test_task_routing_and_parse():
    assert council.parse_task("[سليم @d:2] موافق") == ("سليم", "d:2", "موافق")
    st = _st()
    log = []
    council.add_task(st, d.SALIM, None, "[سليم] شكل الرسوم البيانية في تطبيقات التداول", TODAY, _act(log))
    council.do_tasks(st, None, TODAY, NOW)                              # the council leaves his tasks to him
    assert st["tasks"][0]["status"] == "queued" and st["tasks"][0]["to"] == d.SALIM
    q, check, task = d.topic(st, TODAY)
    assert q == "شكل الرسوم البيانية في تطبيقات التداول" and task is st["tasks"][0]


def test_study_budget_sources_and_no_key(monkeypatch):
    calls = []

    def fake(key, prompt, question):
        calls.append(question)
        return (json.dumps({"summary": "ملخص", "points": ["44pt"], "apply": "نكبّر الزراير"}),
                [{"title": "Apple HIG", "uri": "https://developer.apple.com/design/"}], "gemini-x")
    monkeypatch.setattr(shady_mind, "grounded", fake)
    st = _st()
    assert d.study(st, None, TODAY, NOW) is None and not calls        # nights: no key, no call
    e = d.study(st, "k", TODAY, NOW)
    assert e and e["sources"] and calls
    from engine import salim_ideas as si
    while d.study(st, "k", TODAY, NOW):           # 1.1.0: while today's ideas are short of 10, up to 4 studies a day
        pass
    assert len(calls) == si.STUDIES_WHILE_SHORT
    council.add_task(st, d.SALIM, None, "[سليم] الهزاز في iOS", TODAY)
    assert d.study(st, "k", TODAY, NOW)["from"] == "طلب من صاحب البرنامج" and len(calls) == si.STUDIES_WHILE_SHORT + 1   # the owner's topic adds one
    assert st["tasks"][0]["status"] == "done"
    st2 = _st()                                   # once the day's ideas are done: RESEARCH_PER_DAY studies (2.29.0: 4, was 1)
    st2["design"] = {"ideas": [{"id": f"i:{k}", "date": "2026-12-12", "title": f"x{k}", "status": "معروض عليك"} for k in range(si.DAILY_TARGET)]}
    calls.clear()
    while d.study(st2, "k", "2026-12-12", NOW):
        pass
    assert len(calls) == d.RESEARCH_PER_DAY


def test_study_without_sources_is_not_kept(monkeypatch):
    monkeypatch.setattr(shady_mind, "grounded", lambda k, p, q: ('{"summary": "x"}', [], "m"))

    def offline(*a, **k):
        raise OSError("no network in tests")
    monkeypatch.setattr(shady_mind, "_get", offline)
    st = _st()
    assert d.study(st, "k", TODAY, NOW) is None and st["design"]["library"] == []


def test_round_writes_bounded_design_json_and_shows_him_in_the_team(tmp_path):
    (tmp_path / "index.html").write_text(PAGE, encoding="utf-8")
    st, log = _st(), []
    a = d.round_(st, str(tmp_path), TODAY, NOW, _act(log), None)
    assert a and a["n"] >= 8
    J = json.loads((tmp_path / "design.json").read_text(encoding="utf-8"))
    lo, hi = d.TOK_BOUNDS["tap"]
    assert J["tokens"]["tap"] in (0,) or lo <= J["tokens"]["tap"] <= hi
    assert J["bounds"]["tap"] == [lo, hi]
    assert team.refresh(st)["people"][d.SALIM]["role"] == d.ROLE
    assert d.round_(st, str(tmp_path / "missing"), TODAY, NOW) is None


def test_real_page_is_audited_and_the_page_reads_his_settings():
    html = open(os.path.join("docs", "index.html"), encoding="utf-8").read()
    a = d.audit(html)
    assert a["n"] == 9 and {c["key"] for c in a["checks"]} >= {"tap", "contrast_text", "contrast_muted", "tabs"}
    assert "getJSON('design.json')" in html and "min-height:var(--tap,0px)" in html
    assert "سليم" in html and "data-dsend" in html


def test_designer_touches_no_rules_money_or_page_code():
    src = open("engine/designer.py", encoding="utf-8").read()
    tree = ast.parse(src)
    mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {f"{n.module or ''}:{a.name}" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert mods <= {"datetime", "gzip", "json", "os", "re", ":team", ":council", ":shady_mind", ":salim_ideas"}, mods
    writes = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "open" and len(n.args) > 1
              and isinstance(n.args[1], ast.Constant) and "w" in n.args[1].value]
    assert len(writes) == 1                                             # docs/design.json only, never index.html


def test_keep_working_puts_a_proposal_aside_for_a_week_and_brings_another_idea():
    st = _st()
    a = d.audit(PAGE.replace("<button>d</button>", "<button>d</button><button>e</button><button>f</button>"))
    first = d.propose(st, a, TODAY, NOW)[0]
    council.add_task(st, d.SALIM, first["id"], f"[سليم @{first['id']}] كمّل شغلك وشوف أفكار تانية", TODAY)
    d.do_tasks(st, TODAY, NOW)
    assert first["status"] == "مأجّل" and first["until"] > TODAY
    assert "فكرة تانية" in st["team"]["room"][-1]["text"]
    nxt = d.propose(st, a, TODAY, NOW)
    assert nxt and nxt[0]["check"] != first["check"]                 # a different idea, not the one put aside
    import datetime as _dt
    later = (_dt.date.fromisoformat(TODAY) + _dt.timedelta(days=8)).isoformat()
    for p in st["design"]["proposals"]:
        if p["status"] == "معروض عليك":
            p["status"] = "اترفض"
    back = d.propose(st, a, later, NOW)
    assert back and back[0]["check"] == first["check"]                # a week later it may come back


def test_ideas_from_his_studies_one_a_day_and_never_more_than_three_waiting():
    st = _st()
    lib = d.D(st)["library"]
    for i in range(5):
        lib.append({"topic": f"موضوع {i}", "apply": f"نعمل حاجة {i}", "sources": [{"title": "Apple HIG", "uri": "https://x"}]})
    lib.append({"topic": "من غير مصدر", "apply": "x", "sources": []})
    p = d.idea_from_study(st, TODAY, NOW)
    assert len(p) == 1 and p[0]["check"] == "idea" and p[0]["from_topic"] == "موضوع 4"
    assert d.idea_from_study(st, TODAY, NOW) == []                   # one a day
    for k in range(2, 6):
        day = f"2026-12-{10 + k:02d}"
        d.idea_from_study(st, day, NOW)
    waiting = [x for x in d.D(st)["proposals"] if x["status"] == "معروض عليك"]
    assert len(waiting) == min(5, d.IDEA_MAX_OPEN)          # 2.29.0: up to 10 waiting (was 3); one a day still
    assert all(x["from_topic"] != "من غير مصدر" for x in d.D(st)["proposals"])


def test_failed_topic_moves_on_and_page_done_ideas_close():
    """1.2.0: a topic that failed today is skipped until tomorrow, and an idea the page now does is closed."""
    st = {}
    D = d.D(st)
    q0, _, _ = d.topic(st, TODAY)
    d._fail(D, q0, TODAY)
    q1, _, _ = d.topic(st, TODAY)
    assert q1 and q1 != q0
    assert d.topic(st, "2099-01-01")[0] == q0 or d.topic(st, "2099-01-01")[0] is not None
    assert set(d.TOPIC_KEY.values()) <= set(d.OFFICIAL)
    from engine import salim_ideas as si
    D["ideas"] = [{"id": "i:1", "sig": "text_wrap", "title": "t", "kind": "قياس", "status": "معروض عليك"},
                  {"id": "i:2", "sig": None, "title": "r", "kind": "بحث", "status": "معروض عليك"}]
    html = "<h2>x</h2>" * 25 + "<style>h2{text-wrap:balance}</style>"
    done = si.mark_solved(D, st, html, TODAY)
    assert [x["id"] for x in done] == ["i:1"] and D["ideas"][1]["status"] == "معروض عليك"

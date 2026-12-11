from engine import shady_mind as sm


def test_task_ledger_moves_from_queued_to_done_and_keeps_failures_visible():
    st = {}
    sm.task_set(st, "إزاي أقرا تقرير الأرباح؟", "queued", "2026-12-11")
    sm.task_set(st, "إزاي أقرا تقرير الأرباح؟", "doing", "2026-12-11")
    assert st["tasks"][0]["status"] == "doing" and "finished" not in st["tasks"][0]
    sm.task_set(st, "إزاي أقرا تقرير الأرباح؟", "done", "2026-12-12", result="ملخص", sources=3)
    t = st["tasks"][0]
    assert len(st["tasks"]) == 1 and t["status"] == "done" and t["finished"] == "2026-12-12" and t["sources"] == 3
    sm.task_set(st, "تاني", "retry", "2026-12-12", note="x")
    assert [x["status"] for x in st["tasks"]] == ["done", "retry"]


def test_study_marks_the_owners_lesson_done(monkeypatch):
    st = {"curiosity": [{"q": "درس مني", "why": "طلب", "from": sm.TASK_FROM}], "library": []}
    monkeypatch.setattr(sm, "inbox", lambda *a, **k: [])
    monkeypatch.setattr(sm, "research", lambda *a, **k: ('{"summary":"ملخص","points":["ن"]}', [{"title": "م", "uri": "u"}], "gemini"))
    monkeypatch.setattr(sm.news, "second", lambda *a, **k: ('{"ok": true}', "gemini"))
    sm.study(st, "KEY", None, lambda *a, **k: None, "2026-12-12")
    assert st["tasks"][0]["status"] == "done" and st["tasks"][0]["sources"] == 1

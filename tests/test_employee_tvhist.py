import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pandas as pd  # noqa: E402

from engine import employee, news, tvhist  # noqa: E402

SIG = {"bar_date": "2026-12-10", "version": "x", "generated_at": "2026-12-10T10:00:00Z",
       "market": {"regime": "bull", "breadth50": 61, "advancers": 90, "decliners": 40, "index_change_pct": 0.8},
       "agents": {"executive": {"gate_closed": False, "summary_ar": "ادخل بحذر"}},
       "watchlist": [{"symbol": "HRHO.CA", "entry_max": 20.5, "stop": 19.0, "target": 23.0, "conf": 70,
                      "committee": {"verdict": "ادخل"}}],
       "journal": {"summary": {"closed": 3, "win_rate_pct": 66.7, "open": 1}, "active": []},
       "calendar": {"holidays": {"2026-12-25": "عيد", "2026-12-01": "قديم"}}}
FEED = {"items": [{"s": "HRHO.CA", "ev": "dividend", "t": "توزيع كوبون"}, {"t": "no symbol no event"}]}


def test_facts_pick_only_known_numbers_and_next_holiday():
    f = employee.facts(SIG, None, {"problems": [{"what": "مشكلة"}]}, None, FEED)
    assert f["watchlist"][0]["sym"] == "HRHO" and f["market"]["gate_closed"] is False
    assert f["next_holiday"] == {"date": "2026-12-25", "name": "عيد"}
    assert [h["sym"] for h in f["news"]] == ["HRHO"] and f["problems"] == ["مشكلة"]


def test_facts_and_template_survive_empty_input():
    f = employee.facts(None, None)
    assert employee.template(f).endswith("مش نصيحة مالية.")
    assert employee.readable(f)["اتجاه_السوق_العام_في_الأسابيع_اللي_فاتت"] == "غير معروف"


def test_template_mentions_plan_and_news():
    t = employee.template(employee.facts(SIG, None, None, None, FEED))
    assert "HRHO" in t and "هدف 23.0" in t and "أخبار تهمك" in t and "عيد" in t


def test_write_without_key_uses_template(tmp_path):
    out = employee.write(str(tmp_path), SIG, key="")
    assert out["model"] == "template" and out["error"] is None
    assert json.load(open(tmp_path / "brief.json", encoding="utf-8"))["date"] == "2026-12-10"


def test_write_falls_back_when_model_fails_or_is_too_short(tmp_path, monkeypatch):
    monkeypatch.setattr(news, "_call", lambda *a, **k: ("قصير", "m"))
    out = employee.write(str(tmp_path), SIG, key="k")
    assert out["model"] == "template" and "too short" in out["error"]

    def boom(*a, **k):
        raise RuntimeError("down")
    monkeypatch.setattr(news, "_call", boom)
    out = employee.write(str(tmp_path), SIG, key="k")
    assert out["model"] == "template" and "RuntimeError" in out["error"]


def test_write_uses_model_text_when_good(tmp_path, monkeypatch):
    monkeypatch.setattr(news, "_call", lambda *a, **k: ("ن" * 80, "gem"))
    out = employee.write(str(tmp_path), SIG, key="k")
    assert out["model"] == "gem" and out["error"] is None


# ---------- tvhist ----------
def test_frame_length_prefix():
    m = '{"m":"a","p":[1]}'
    assert tvhist._frame("a", [1]) == f"~m~{len(m)}~m~{m}"


class _WS:
    def __init__(self, msgs):
        self.msgs, self.sent, self.closed = list(msgs), [], False

    def send(self, m):
        self.sent.append(m)

    def recv(self):
        return self.msgs.pop(0)

    def close(self):
        self.closed = True


def _install(monkeypatch, ws):
    import types
    mod = types.ModuleType("websocket")
    mod.create_connection = lambda *a, **k: ws
    monkeypatch.setitem(sys.modules, "websocket", mod)


def test_history_parses_bars_and_echoes_heartbeat(monkeypatch):
    t0 = 1_700_000_000
    rows = ",".join('{"i":%d,"v":[%d,10,11,9,10.5,1000]}' % (i, t0 + i * 86400) for i in range(70))
    ws = _WS(["~m~6~m~~h~1", rows + "series_completed"])
    _install(monkeypatch, ws)
    df = tvhist.history("QNBE.CA")
    assert len(df) == 70 and list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert isinstance(df.index, pd.DatetimeIndex) and df.index.is_monotonic_increasing
    assert any("~h~1" in s for s in ws.sent[4:]) and ws.closed


def test_history_none_when_too_few_bars_or_error(monkeypatch):
    ws = _WS(['{"i":0,"v":[1700000000,1,1,1,1,1]}series_completed'])
    _install(monkeypatch, ws)
    assert tvhist.history("X.CA") is None

    def bad(*a, **k):
        raise OSError("no net")
    import types
    mod = types.ModuleType("websocket")
    mod.create_connection = bad
    monkeypatch.setitem(sys.modules, "websocket", mod)
    assert tvhist.history("X.CA") is None

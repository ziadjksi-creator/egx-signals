"""1.6.2: the team's "what changed since the last session" note and the night data-gap guard for تنبؤ / بكرة."""
from engine import daychange as dc
from engine import jumpcast as jc


def _sig(day, regime="bear", breadth=30.0, gate=True, watch=("A.CA", "B.CA"), active=1, stale=0):
    return {"bar_date": day, "market": {"regime": regime, "breadth50": breadth, "index_change_pct": -1.0},
            "agents": {"executive": {"gate_closed": gate, "decisions": [{"symbol": s, "action": "راقب"} for s in watch]}},
            "account": {"active": active}, "health": {"stale_days": stale}}


def test_first_note_describes_today_only():
    st = dc.update(None, _sig("2026-12-13"))
    assert st["since"] is None and len(st["lines"]) == 1 and "هابط" in st["lines"][0]


def test_compares_with_the_last_snapshot_of_the_previous_session():
    st = dc.update(None, _sig("2026-12-10", regime="bull", breadth=40, gate=False, watch=("A.CA", "C.CA"), active=0))
    st = dc.update(st, _sig("2026-12-10", regime="bull", breadth=41, gate=False, watch=("A.CA", "C.CA"), active=0))
    st = dc.update(st, _sig("2026-12-13"), {})
    assert st["since"] == "2026-12-10" and st["prev"]["breadth"] == 41   # the last run of the previous day
    txt = "\n".join(st["lines"])
    assert "صاعد لـ هابط" in txt and "اتقفل" in txt and "دخلوا القايمة: B" in txt and "خرجوا منها: C" in txt
    assert "0 ← 1" in txt
    again = dc.update(st, _sig("2026-12-13", breadth=31))   # a later run the same day keeps the same "prev"
    assert again["since"] == "2026-12-10" and again["cur"]["breadth"] == 31
    older = dc.update(again, _sig("2026-12-09"))            # an older bar never replaces a newer one
    assert older["cur"]["date"] == "2026-12-13"


def test_note_is_information_only_and_flags_a_partial_night():
    j = {"days": [{"date": "2026-12-13", "picks": [{"s": "X.CA"}, {"s": "Y.CA"}]}],
         "pool_check": {"date": "2026-12-13", "n": 25, "of": 168, "ok": False}}
    st = dc.update(dc.update(None, _sig("2026-12-10")), _sig("2026-12-13"), j)
    txt = "\n".join(st["lines"])
    assert "تنبؤ سجّل 2 سهم" in txt and "25 سهم بس من 168" in txt
    assert "مش توصية" in st["note_ar"]
    assert set(st["cur"]) == {"date", "regime", "breadth", "index", "gate", "watch", "buy", "open", "jc", "pool", "stale"}


def test_pool_guard_refuses_a_partial_night():
    assert jc.pool_ok(168, 168) and jc.pool_ok(101, 168)
    assert not jc.pool_ok(25, 168) and not jc.pool_ok(0, 0)


def test_tonight_carries_the_pool_size():
    t = jc.tonight({"days": []}, "2026-12-13", [{"s": "A.CA"}], pool=(150, 168))
    assert t["pool"] == {"n": 150, "of": 168}
    assert "pool" not in jc.tonight({"days": []}, "2026-12-13", [{"s": "A.CA"}])

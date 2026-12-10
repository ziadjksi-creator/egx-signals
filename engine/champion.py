"""Champion / challenger: how the program updates its own rules without fooling itself.

The daily research may decide a rule change helps (a trend filter, one trade per sector...). It decided that on
the same history it tested on, which is exactly how systems overfit. So a change is not switched on at once:
  * the rules in use stay the CHAMPION; the proposed set becomes the CHALLENGER,
  * from that day both are followed forward on real prices, each in its own shadow book,
  * the challenger takes over only after both have >= MIN_TRADES closed trades since it appeared and it did
    clearly better (average trade + MARGIN, not a worse win rate); it is dropped if it is clearly worse.
Every switch and drop is written to the history, and the page shows the current state.
"""
import json
import os
from . import safejson

KEYS = ("trend", "industry_guard")
MIN_TRADES = 20
MARGIN = 0.3      # percentage points per trade


def _cfg(money):
    return {k: (money or {}).get(k) for k in KEYS}


def path(out_dir):
    return os.path.join(out_dir, "champion.json")


def load(out_dir):
    try:
        with open(path(out_dir), encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return {}


def save(out_dir, st):
    with open(path(out_dir), "w", encoding="utf-8") as f:
        safejson.dump(st, f, ensure_ascii=False, indent=1)


def describe(cfg):
    if not cfg:
        return "—"
    parts = []
    parts.append(f"فوق متوسط {str(cfg['trend']).replace('sma', '')} يوم" if cfg.get("trend") else "من غير فلتر اتجاه")
    parts.append("صفقة واحدة لكل قطاع" if cfg.get("industry_guard") else "من غير حد للقطاع")
    return "، ".join(parts)


def _stats(positions, since):
    r = [p["ret"] for p in positions if p.get("status") in ("win", "loss") and p.get("ret") is not None
         and p.get("signal_date", "") >= since]
    if not r:
        return {"n": 0, "avg": None, "win": None}
    return {"n": len(r), "avg": round(sum(r) / len(r), 2), "win": round(100 * sum(x > 0 for x in r) / len(r), 1)}


def update(st, proposed_money, journal, today):
    """Advance the state for today. Returns (state, champion_cfg, challenger_cfg_or_None, note_or_None)."""
    st = dict(st or {})
    prop = _cfg(proposed_money)
    note = None
    if not st.get("champion"):
        st.update(champion=prop, since=today, history=[{"date": today, "event": "start", "cfg": prop}])
        return st, prop, None, None
    champ = st["champion"]
    ch = st.get("challenger")
    if ch:
        since = st.get("challenger_since") or today
        a = _stats((journal.get("shadow") or {}).get("positions", []), since)
        b = _stats((journal.get("challenger") or {}).get("positions", []), since)
        st["score"] = {"champion": a, "challenger": b, "since": since}
        if a["n"] >= MIN_TRADES and b["n"] >= MIN_TRADES:
            if b["avg"] >= a["avg"] + MARGIN and b["win"] >= a["win"] - 2:
                st["history"].append({"date": today, "event": "promoted", "cfg": ch, "score": st["score"]})
                st.update(champion=ch, since=today, challenger=None, challenger_since=None)
                journal["shadow"] = journal.get("challenger") or {"positions": []}   # its book carries on
                journal["challenger"] = {"positions": []}
                note = f"القواعد الجديدة ({describe(ch)}) كسبت في الواقع فاتطبقت"
                champ, ch = st["champion"], None
            elif b["avg"] <= a["avg"] - MARGIN:
                st["history"].append({"date": today, "event": "dropped", "cfg": ch, "score": st["score"]})
                st.update(challenger=None, challenger_since=None)
                journal["challenger"] = {"positions": []}
                note = f"القواعد المقترحة ({describe(ch)}) طلعت أسوأ في الواقع فاتلغت"
                ch = None
    if prop != champ and prop != ch:      # the research proposes something new: it starts as a challenger
        st.update(challenger=prop, challenger_since=today)
        st["history"].append({"date": today, "event": "challenger", "cfg": prop})
        journal["challenger"] = {"positions": []}
        ch = prop
        note = note or f"البحث اقترح قواعد جديدة ({describe(prop)}): هتتجرّب في الظل الأول"
    st["history"] = st.get("history", [])[-50:]
    return st, champ, ch, note


def status_ar(st):
    if not st.get("champion"):
        return None
    s = f"القواعد الشغالة: {describe(st['champion'])} (من {st.get('since')})."
    if st.get("challenger"):
        sc = st.get("score") or {}
        a, b = sc.get("champion") or {}, sc.get("challenger") or {}
        s += (f" فيه قواعد مقترحة ({describe(st['challenger'])}) بتتجرّب في الظل من {st.get('challenger_since')}:"
              f" {b.get('n', 0)} صفقة مقفولة مقابل {a.get('n', 0)} للشغالة، ومحتاجين {MIN_TRADES} لكل واحدة قبل أي تغيير.")
    return s

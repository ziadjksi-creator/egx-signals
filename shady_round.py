"""One round of the team's day (see engine/shifts.py). Started by the heartbeat every beat: in Shady's work blocks he
studies; in his breaks and at night Shadia works (checks his ideas, scans candle shapes, leaves him a note).
A round is skipped when the last one of the same worker was too recent."""
import datetime as dt
import os
import sys

import autopilot as ap
from engine import data, employee_life, shifts


def main(force=False):
    now = dt.datetime.now(dt.timezone.utc)
    sh = shifts.state(now)
    emp = ap._load(os.path.join(ap.DOCS, "employee.json")) or {}
    work = sh["state"] == "work"
    last = ((emp.get("shift") if work else emp.get("shadia")) or {}).get("last_round")
    gap = employee_life.ROUND_GAP_MIN if work else employee_life.NIGHT_GAP_MIN
    try:   # skip before the (slow) price download when the last round was too recent
        if last and not force and now - dt.datetime.fromisoformat(last) < dt.timedelta(minutes=gap):
            print("shady: too soon after the last round")
            return None
    except (ValueError, TypeError):
        pass
    ch = now.astimezone(shifts.CAIRO)
    if not force and ch.weekday() in (6, 0, 1, 2, 3) and 14 * 60 + 35 <= ch.hour * 60 + ch.minute < 15 * 60 + 40:
        # his daily routine (autopilot, Sun-Thu) writes the same file; on Fri/Sat there is no routine (1.1.0)
        print("shady: daily routine time (14:35-15:40) - no extra round")
        return None
    try:   # 2.92.0: the owner's switch. On the second track the round is spent on the picks of فيلدي and مقارناتي
        st = employee_life.track_round(ap.DOCS, now=now)
        if st:
            print(f"team: second track; last: {st['today']['log'][-1]['text'][:80]}")
            return st
    except Exception as e:  # noqa: BLE001 - the usual round goes on
        print(f"track: {type(e).__name__}: {e}")
    sig = ap._load(os.path.join(ap.DOCS, "signals.json"))
    syms = sorted((sig or {}).get("quotes", {}) or {}) or None
    # 2.70.0: ten years for everyone. An idea is looked for on the history before the seal (engine/referee.py) and judged
    # on what is after it, so two years (all of them sealed) and five (two years to learn on) were not enough.
    dfs, _, _, errs = data.fetch_universe("yahoo", "10y", syms, with_index=False, cache_dir=ap.CACHE)
    fwd = ((ap._load(os.path.join(ap.DOCS, "signals.json")) or {}).get("journal") or {}).get("ideas")
    # what really happened to the followed ideas (the paper book "ideas") and Claude's reviews of his drafts: the team
    # learns from both (engine/team.py)
    ideas = ((ap._load(os.path.join(ap.DOCS, "journal.json")) or {}).get("ideas") or {}).get("positions") or []
    reviews = ap._load(os.path.join(ap.DOCS, "employee_reviews.json")) or {}
    if sh["state"] == "work":
        st = employee_life.work_round(ap.DOCS, sig, dfs, now=now, force=force, forward=fwd, reviews=reviews, ideas=ideas)
        # 2.32.0: no breaks for him any more, so Shadia checks his ideas beside him once an hour
        if not force and employee_life.shadia_due(ap.DOCS, now):
            try:
                st2 = employee_life.night_round(ap.DOCS, dfs, now=now, forward=fwd, sig=sig, ideas=ideas)
                st = st2 or st
                print("shadia: daytime round", "done" if st2 else "skipped")
            except Exception as e:  # noqa: BLE001 - his round already counts
                print(f"shadia daytime: {type(e).__name__}: {e}")
    else:   # he is resting or asleep: Shadia works, and he continues from her note
        st = employee_life.night_round(ap.DOCS, dfs, now=now, force=force, forward=fwd, sig=sig, ideas=ideas)
    if st is None:
        print("shady/shadia: too soon after the last round")
        return None
    try:   # the team's scoreboard follows the new round (information only, engine/scoreboard.py)
        from engine import scoreboard
        scoreboard.write(ap.DOCS, now=now)
    except Exception as e:  # noqa: BLE001
        print(f"scoreboard: {type(e).__name__}: {e}")
    log = st["today"]["log"]
    who = "shady" if sh["state"] == "work" else "shadia"
    print(f"{who}: block {sh['block']} xp {st['xp']} log {len(log)}; last: {log[-1]['text'][:80] if log else ''}")
    return st


if __name__ == "__main__":
    main(force="--force" in sys.argv)

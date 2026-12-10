"""One study round of Shady's working day (see engine/shifts.py). Started by the heartbeat during his work blocks;
it skips itself during a break, at night, or when the last round was less than ~25 minutes ago."""
import datetime as dt
import os
import sys

import autopilot as ap
from engine import data, employee_life, shifts


def main(force=False):
    now = dt.datetime.now(dt.timezone.utc)
    sh = shifts.state(now)
    if sh["state"] != "work" and not force:
        print(f"shady: {sh['state']} until {sh['until']} (Cairo) - no round")
        return None
    last = ((ap._load(os.path.join(ap.DOCS, "employee.json")) or {}).get("shift") or {}).get("last_round")
    try:   # skip before the (slow) price download when the last round was too recent
        if last and not force and now - dt.datetime.fromisoformat(last) < dt.timedelta(minutes=employee_life.ROUND_GAP_MIN):
            print("shady: too soon after the last round")
            return None
    except (ValueError, TypeError):
        pass
    ch = now.astimezone(shifts.CAIRO)
    if not force and 14 * 60 + 35 <= ch.hour * 60 + ch.minute < 15 * 60 + 40:   # his daily routine (autopilot) writes the same file
        print("shady: daily routine time (14:35-15:40) - no extra round")
        return None
    sig = ap._load(os.path.join(ap.DOCS, "signals.json"))
    syms = sorted((sig or {}).get("quotes", {}) or {}) or None
    dfs, _, _, errs = data.fetch_universe("yahoo", "2y", syms, with_index=False, cache_dir=ap.CACHE)
    st = employee_life.work_round(ap.DOCS, sig, dfs, now=now, force=force)
    if st is None:
        print("shady: too soon after the last round")
        return None
    log = st["today"]["log"]
    print(f"shady: block {sh['block']} round {st['shift']['rounds_today']} xp {st['xp']} log {len(log)}; last: {log[-1]['text'][:80] if log else ''}")
    return st


if __name__ == "__main__":
    main(force="--force" in sys.argv)

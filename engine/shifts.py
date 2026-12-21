"""Shady's working hours (Cairo time): he works 10:00-22:00 every day. 2.32.0 (the owner, 21 Dec: "زود طموحه وجموحه
انلميتيد"): no more 30-minute breaks, one long block, about a quarter more study rounds a day. He still sleeps at night,
when Shadia takes the night shift. The page shows the same schedule (shiftNow in index.html)."""
import datetime as dt
from zoneinfo import ZoneInfo

CAIRO = ZoneInfo("Africa/Cairo")
START_MIN, END_MIN = 10 * 60, 22 * 60     # 10:00 - 22:00
WORK_MIN, REST_MIN = 720, 0
CYCLE = WORK_MIN + REST_MIN


def _hm(m):
    return f"{m // 60:02d}:{m % 60:02d}"


def state(now=None):
    """{"state": work|rest|off, "block": n (1-based, 0 when off), "from"/"until": HH:MM, "blocks": [[start, end], ...]}"""
    now = (now or dt.datetime.now(dt.timezone.utc)).astimezone(CAIRO)
    m = now.hour * 60 + now.minute
    blocks = [[_hm(s), _hm(min(s + WORK_MIN, END_MIN))] for s in range(START_MIN, END_MIN, CYCLE)]
    if m < START_MIN or m >= END_MIN:
        return {"state": "off", "block": 0, "from": _hm(END_MIN), "until": _hm(START_MIN), "blocks": blocks}
    k, pos = divmod(m - START_MIN, CYCLE)
    base = START_MIN + k * CYCLE
    if pos < WORK_MIN:
        return {"state": "work", "block": k + 1, "from": _hm(base), "until": _hm(min(base + WORK_MIN, END_MIN)), "blocks": blocks}
    return {"state": "rest", "block": k + 1, "from": _hm(base + WORK_MIN), "until": _hm(min(base + CYCLE, END_MIN)), "blocks": blocks}

"""EGX trading calendar: which weekdays are holidays, and the shorter Ramadan session.

Egypt often moves a public holiday to a Thursday by decree a few days before it, and the Islamic holidays
follow the moon, so no fixed list is right for long. Three layers, the later one wins:
  1. BASE: dates known from the exchange's own announcements (2026) and estimates for 2027 (marked est).
  2. Learned from the news desk: headlines like "البورصة تعطل العمل يوم الخميس 23 يوليو" add a date, and
     "بدلًا من يوم الثلاثاء 25 أغسطس" removes the date it replaces (docs/calendar.json, kept by run.py).
  3. A weekday on which almost no stock traded is recorded as a holiday after the fact.
"""
import datetime as dt
import json
import os
import re
from . import safejson

# 2026: from EGX announcements (tradinghours.com list). 2027: estimates until the exchange announces them.
BASE = {
    "2026-01-01": "نهاية السنة المالية", "2026-01-07": "عيد الميلاد", "2026-01-29": "عيد الشرطة",
    "2026-03-19": "عيد الفطر", "2026-03-22": "عيد الفطر", "2026-03-23": "عيد الفطر",
    "2026-04-12": "عيد القيامة", "2026-04-13": "شم النسيم", "2026-05-07": "عيد العمال",
    "2026-05-26": "وقفة عرفات", "2026-05-27": "عيد الأضحى", "2026-05-28": "عيد الأضحى", "2026-05-31": "عيد الأضحى",
    "2026-06-18": "رأس السنة الهجرية", "2026-07-02": "ثورة 30 يونيو", "2026-07-23": "ثورة 23 يوليو",
    "2026-08-27": "المولد النبوي", "2026-10-08": "عيد القوات المسلحة",
    "2027-01-07": "عيد الميلاد", "2027-01-28": "عيد الشرطة (تقديري)",
    "2027-03-10": "عيد الفطر (تقديري)", "2027-03-11": "عيد الفطر (تقديري)", "2027-03-14": "عيد الفطر (تقديري)",
    "2027-05-02": "عيد القيامة (تقديري)", "2027-05-03": "شم النسيم (تقديري)",
    "2027-05-16": "عيد الأضحى (تقديري)", "2027-05-17": "عيد الأضحى (تقديري)", "2027-05-18": "عيد الأضحى (تقديري)",
    "2027-06-06": "رأس السنة الهجرية (تقديري)", "2027-07-01": "ثورة 30 يونيو (تقديري)",
    "2027-08-15": "المولد النبوي (تقديري)", "2027-10-07": "عيد القوات المسلحة (تقديري)",
}
# Ramadan: the session closes at 13:30 instead of 14:30 (2027 dates are estimates)
RAMADAN = [("2026-02-19", "2026-03-18"), ("2027-02-08", "2027-03-09")]
CLOSE, CLOSE_RAMADAN = (14, 30), (13, 30)

MONTHS = {"يناير": 1, "فبراير": 2, "مارس": 3, "ابريل": 4, "أبريل": 4, "إبريل": 4, "مايو": 5, "يونيو": 6, "يوليو": 7,
          "اغسطس": 8, "أغسطس": 8, "سبتمبر": 9, "اكتوبر": 10, "أكتوبر": 10, "نوفمبر": 11, "ديسمبر": 12}
_DATE = re.compile(r"(\d{1,2})\s*(?:من\s*)?(" + "|".join(MONTHS) + r")(?:\s*(\d{4}))?")
_ABOUT = re.compile(r"البورصة|التداول|جلسات")
_CLOSED = re.compile(r"إجازة|اجازة|عطلة|تعطيل|توقف|وقف التداول|إغلاق")
_RESUME = re.compile(r"تستأنف|استئناف|يستأنف|تعود")
_INSTEAD = re.compile(r"بدل[اًا]?\s*من")
_RANGE = re.compile(r"(?:من|اعتبار[اًا] من).{0,40}?(?:حتى|وحتى|إلى|الى|لـ?)")


def _dates_in(text, year_hint):
    out = []
    for m in _DATE.finditer(text):
        y = int(m.group(3)) if m.group(3) else year_hint
        try:
            out.append(dt.date(y, MONTHS[m.group(2)], int(m.group(1))))
        except ValueError:
            continue
    return out


def parse_headline(title, year_hint):
    """{"add": [dates], "remove": [dates]} from an exchange-holiday headline, or None if it isn't one."""
    t = title or ""
    if not (_ABOUT.search(t) and _CLOSED.search(t)):
        return None
    head = _RESUME.split(t)[0]                    # the resume date is a trading day, not a holiday
    removed = []
    m = _INSTEAD.search(head)
    if m:                                         # "Thursday ... instead of Tuesday ..."
        removed = _dates_in(head[m.end():], year_hint)
        head = head[:m.start()]
    days = _dates_in(head, year_hint)
    if not days:
        return None
    if len(days) == 2 and _RANGE.search(head) and 0 < (days[1] - days[0]).days <= 10:
        a, b = days
        days = [a + dt.timedelta(k) for k in range((b - a).days + 1)]
    days = [d for d in days if d.weekday() not in (4, 5)]   # Fri/Sat are closed anyway
    return {"add": days, "remove": removed} if days else None


class Calendar:
    def __init__(self, learned=None):
        L = learned or {}
        self.holidays = dict(BASE)
        for d in L.get("removed", []):
            self.holidays.pop(d, None)
        self.holidays.update(L.get("holidays", {}))
        self.ramadan = [tuple(r) for r in (L.get("ramadan") or RAMADAN)]

    def is_trading_day(self, d):
        d = d if isinstance(d, dt.date) else dt.date.fromisoformat(str(d)[:10])
        return d.weekday() not in (4, 5) and d.isoformat() not in self.holidays

    def next_trading_day(self, after):
        d = (after if isinstance(after, dt.date) else dt.date.fromisoformat(str(after)[:10])) + dt.timedelta(days=1)
        while not self.is_trading_day(d):
            d += dt.timedelta(days=1)
        return d

    def close_time(self, d):
        s = (d if isinstance(d, dt.date) else dt.date.fromisoformat(str(d)[:10])).isoformat()
        return CLOSE_RAMADAN if any(a <= s <= b for a, b in self.ramadan) else CLOSE

    def missed_sessions(self, bar_date, now_cairo):
        """EGX sessions that ended after `bar_date` and before `now_cairo` (a naive or Cairo-aware datetime).
        Fridays, Saturdays and holidays don't count, and today counts only an hour after its close, so
        Thursday's prices on a Saturday are 0 sessions behind, not 2 days old."""
        b = bar_date if isinstance(bar_date, dt.date) else dt.date.fromisoformat(str(bar_date)[:10])
        today = now_cairo.date()
        n, d = 0, b + dt.timedelta(days=1)
        while d <= today:
            if self.is_trading_day(d):
                h, m = self.close_time(d)
                if d < today or now_cairo.hour * 60 + now_cairo.minute >= h * 60 + m + 60:
                    n += 1
            d += dt.timedelta(days=1)
        return n

    def export(self, start, days=400):
        """What the page needs: holidays from `start` on, and the Ramadan ranges."""
        s = start.isoformat()
        e = (start + dt.timedelta(days=days)).isoformat()
        return {"holidays": {k: v for k, v in sorted(self.holidays.items()) if s <= k <= e},
                "ramadan": [list(r) for r in self.ramadan if r[1] >= s]}


def path(out_dir):
    return os.path.join(out_dir, "calendar.json")


def load(out_dir):
    try:
        with open(path(out_dir), encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return {}


def learn(out_dir, headlines, dfs=None, today=None, quiet_share=0.1):
    """Update docs/calendar.json from holiday headlines and from weekdays on which almost nothing traded.
    Returns (Calendar, list of changes in Arabic)."""
    L = load(out_dir)
    L.setdefault("holidays", {})
    L.setdefault("removed", [])
    notes = []
    for h in headlines or []:
        at = (h.get("at") or "")[:10]
        yr = int(at[:4]) if at[:4].isdigit() else (today or dt.date.today()).year
        r = parse_headline(h.get("t"), yr)
        if not r:
            continue
        for d in r["add"]:
            k = d.isoformat()
            if k not in L["holidays"] and k not in BASE:
                L["holidays"][k] = "إجازة معلنة في الأخبار"
                notes.append(f"إجازة {k} (من خبر: {h.get('t', '')[:60]})")
            if k in L["removed"]:
                L["removed"].remove(k)
        for d in r["remove"]:
            k = d.isoformat()
            if k not in L["removed"] and (k in BASE or k in L["holidays"]):
                L["removed"].append(k)
                L["holidays"].pop(k, None)
                notes.append(f"{k} مبقاش إجازة (اتنقلت)")
    if dfs and today:   # after the fact: a past weekday with (almost) no bars was a holiday
        days = {}
        for df in dfs.values():
            for ts in df.index[-30:]:
                days[ts.date()] = days.get(ts.date(), 0) + 1
        n = len(dfs)
        start = today - dt.timedelta(days=28)
        d = start
        while d <= today - dt.timedelta(days=3):   # recent days may just be a feed that hasn't caught up
            k = d.isoformat()
            if d.weekday() not in (4, 5) and days.get(d, 0) < quiet_share * n and k not in L["holidays"] and k not in BASE \
                    and any(x > d for x in days):   # later days traded: the feed was alive
                L["holidays"][k] = "مفيش تداول (اتعرفت من البيانات)"
                notes.append(f"{k} طلع إجازة (مفيش أسعار في اليوم ده)")
            d += dt.timedelta(days=1)
    try:
        with open(path(out_dir), "w", encoding="utf-8") as f:
            safejson.dump(L, f, ensure_ascii=False, indent=1, sort_keys=True)
    except OSError:
        pass
    return Calendar(L), notes

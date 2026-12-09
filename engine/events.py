"""Market-wide events that can move every stock: Central Bank of Egypt rate meetings (official 2026 calendar).
Shown as a warning on a card when the meeting falls inside the trade's window (up to 10 sessions ~ 14 days)."""
import datetime as dt

CBE_MEETINGS = ["2026-02-12", "2026-04-02", "2026-05-21", "2026-07-09", "2026-08-20", "2026-09-24",
                "2026-10-29", "2026-12-17"]


def warnings(today, days=14):
    out = []
    for d in CBE_MEETINGS:
        x = dt.date.fromisoformat(d)
        if today <= x <= today + dt.timedelta(days=days):
            out.append(f"اجتماع البنك المركزي للفائدة يوم {d} خلال مدة الصفقة: السوق كله ممكن يتحرك جامد")
    return out

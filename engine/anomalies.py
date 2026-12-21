"""مكتبة الظواهر الموثّقة (1.1.0): effects that published research (or long practice) says exist, written in the
team's ideas language so Shady can test each one on the Egyptian stocks' own history.

Up to 1.0.2 Shady's ideas came only from what a web summary happened to suggest, so 47 studies gave 0 testable
ideas. This catalog gives him a steady supply of hypotheses with a known origin. Each entry says where it comes from
(a paper, or "ممارسين" when it is practitioners' lore and not peer-reviewed research), and how it is approximated
with the features we have (the original papers use months, factor models or other markets; we can only test the
closest version on daily EGX prices, and the entry says so).

Thresholds are never hand-picked: each is a quantile of the feature over the first 60% of every stock's history,
so the last 40% did not shape the threshold. Shady tests two untested entries a round (and re-tests an old one
after RETEST_DAYS); every test counts as one more try, so Shadia's bar rises with it. A test that passes the usual
bar goes to Shadia's strict check like any of his ideas. An "avoid" entry (MAX) is reported, never sent: the
pipeline is for buys. Nothing here changes a rule or touches money.
"""
import datetime as dt

import numpy as np

from . import shadia

FIT_SHARE = 0.60
PER_ROUND = 4   # 2.31.0: was 2
RETEST_DAYS = 30

# key, title, source, kind of source, how we approximate it, conditions [(feature, op, quantile)], horizon, side
CATALOG = [
    ("reversal_week", "الخسران في أسبوع بيرتد", "Jegadeesh 1990؛ Lehmann 1990", "بحث",
     "الأصل شهر أو أسبوع على أسهم أمريكا، هنا 5 أيام", [("ret5", "<", 0.10)], 5, "buy"),
    ("high_52w", "قريب من أعلى سعر في سنة", "George & Hwang 2004", "بحث",
     "الأصل بيمسك 6 شهور، هنا 10 أيام", [("dist_high", ">", 0.90)], 10, "buy"),
    ("momentum_short", "أقوى الأسهم في آخر 20 يوم", "Jegadeesh & Titman 1993", "بحث",
     "الأصل 3-12 شهر، دي نسخة قصيرة 20 يوم", [("rank_ret20", ">", 0.80)], 10, "buy"),
    ("low_vol", "السهم الهادي (تذبذب قليل)", "Ang, Hodrick, Xing & Zhang 2006", "بحث",
     "الأصل تذبذب شهر، هنا 20 يوم", [("vol20", "<", 0.20)], 10, "buy"),
    ("volume_premium", "حجم عالي من غير حركة كبيرة", "Gervais, Kaniel & Mingelgrin 2001", "بحث",
     "الأصل حجم أسبوع، هنا حجم يوم قدام متوسط 20", [("vol_ratio", ">", 0.90), ("range_pct", "<", 0.50)], 10, "buy"),
    ("rsi_pullback", "تشبع بيع جوه ترند طالع", "Connors & Alvarez 2008", "ممارسين",
     "الأصل RSI يومين، هنا RSI 14", [("rsi", "<", 0.10), ("dist_ma200", ">", 0.50)], 5, "buy"),
    ("squeeze_break", "خروج من هدوء طويل", "Bollinger (انضغاط الباند)", "ممارسين",
     "الأصل عرض الباند، هنا تذبذب 20 يوم وطلوع اليوم", [("vol20", "<", 0.20), ("ret1", ">", 0.90)], 10, "buy"),
    ("max_lottery", "السهم اللي طار في يوم (تجنّب)", "Bali, Cakici & Whitelaw 2011", "بحث",
     "الأصل أعلى يوم في شهر، هنا طلوع اليوم", [("ret1", ">", 0.95)], 10, "avoid"),
    ("reversal_down_mkt", "الارتداد لما السوق كله نازل", "Nagel 2012", "بحث",
     "الأصل تقلب السوق، هنا السوق 5 أيام", [("ret5", "<", 0.10), ("mkt_ret5", "<", 0.20)], 5, "buy"),
    ("breadth_washout", "السوق كله تحت متوسطه (تصفية)", "Zweig (قوة اتساع السوق)", "ممارسين",
     "الأصل اندفاع الاتساع، هنا الاتساع في أضعفه", [("mkt_breadth", "<", 0.10)], 10, "buy"),
    ("relative_strength", "أقوى من السوق في أسبوع", "Jegadeesh & Titman 1993 (قوة نسبية)", "بحث",
     "نسخة 5 أيام قدام السوق", [("rel5", ">", 0.90)], 10, "buy"),
    ("gap_down_reversal", "فتح بفجوة تحت وقفل فوق", "ممارسين", "ممارسين",
     "", [("gap_pct", "<", 0.05), ("close_pos", ">", 0.50)], 5, "buy"),
    ("streak_reversal", "أيام نزول كتير ورا بعض", "ممارسين", "ممارسين",
     "", [("streak", "<", 0.05)], 5, "buy"),
    ("strong_close", "قفل في أعلى اليوم بحجم", "ممارسين", "ممارسين",
     "", [("close_pos", ">", 0.90), ("vol_ratio", ">", 0.75)], 5, "buy"),
    ("hammer_downtrend", "فتيلة سفلية طويلة بعد نزول", "Nison (الشموع اليابانية)", "ممارسين",
     "", [("lower_wick", ">", 0.90), ("dist_ma50", "<", 0.20)], 5, "buy"),
]


def _fit_values(dfs, f):
    vals = []
    for d in (dfs or {}).values():
        if len(d) < 260:
            continue
        x = np.asarray(shadia._feat(d)[f], float)
        x = x[: int(len(x) * FIT_SHARE)]
        vals.append(x[np.isfinite(x)])
    return np.concatenate(vals) if vals else np.array([])


def ideas(dfs, side="buy"):
    """The catalog as concrete ideas: thresholds from the first 60% of history."""
    from . import shady_mind as sm
    cache, out = {}, []
    for key, title, src, kind, approx, conds, h, sd in CATALOG:
        if side and sd != side:
            continue
        when = []
        for f, op, qt in conds:
            if f not in cache:
                cache[f] = _fit_values(dfs, f)
            v = cache[f]
            if not len(v):
                when = []
                break
            when.append({"f": f, "op": op, "v": round(float(np.quantile(v, qt)), 3)})
        if not when:
            continue
        idea = {"title": f"{title} ({src})", "when": when, "horizon": h, "anomaly": key, "source": src,
                "source_kind": kind, "approx": approx, "side": sd}
        idea["rule"] = sm.describe_idea(idea)
        out.append(idea)
    return out


def _due(led, today):
    if not led:
        return True
    try:
        return (dt.date.fromisoformat(today) - dt.date.fromisoformat(led.get("date", ""))).days >= RETEST_DAYS
    except (ValueError, TypeError):
        return True


def pick(st, dfs, today, k=PER_ROUND):
    """The next entries to test: never tested first (catalog order), then the oldest past RETEST_DAYS."""
    led = st.setdefault("anomalies", {})
    all_ = ideas(dfs, side=None)
    fresh = [i for i in all_ if i["anomaly"] not in led]
    old = sorted((i for i in all_ if i["anomaly"] in led and _due(led[i["anomaly"]], today)), key=lambda i: led[i["anomaly"]].get("date", ""))
    return (fresh + old)[:k]


def verdict(r, side):
    t, d = r.get("t") or 0, r.get("diff_pct") or 0
    if r.get("avg_pct") is None:
        return "عينة صغيرة"
    if side == "avoid":
        return "موجودة: السهم ده بيخسر بعدها، يتجنّب" if t <= -2 and d < 0 else "مش موجودة في بورصتنا"
    return "موجودة في بورصتنا" if t >= 2 and d > 0 else "بالعكس في بورصتنا" if t <= -2 else "مش واضحة في بورصتنا"


def summary(st):
    led = st.get("anomalies") or {}
    found = [v for v in led.values() if v.get("verdict", "").startswith("موجودة")]
    return {"tested": len(led), "of": len(CATALOG), "found": len(found)}

"""The in-app employee: a daily report in Egyptian Arabic, written after the close.

It only reports what the program already measured (signals, paper trades, shadow books, news, health,
calendar). Gemini turns those facts into a short readable report; when there is no key or the call fails,
the same facts are written out by a template, so the report never disappears. The employee never gives a
buy/sell call of its own: it repeats the tested system's plan and says plainly when something is untested.
"""
import datetime as dt
import json
import os

from . import news
from . import safejson


def _num(x, k=2):
    return None if x is None else round(float(x), k)


def facts(sig, journal_view, learned=None, bt=None, feed=None):
    """A compact, numbers-only picture of today, the only thing the writer is allowed to use."""
    sig = sig or {}
    mk = sig.get("market") or {}
    ex = ((sig.get("agents") or {}).get("executive") or {})
    J = sig.get("journal") or journal_view or {}
    s = (bt or {}).get("system") or {}
    watch = [{"sym": w.get("symbol", "").replace(".CA", ""), "entry_max": w.get("entry_max"), "stop": w.get("stop"),
              "target": w.get("target"), "conf": w.get("conf"), "verdict": (w.get("committee") or {}).get("verdict")}
             for w in (sig.get("watchlist") or [])[:4]]
    active = [{"sym": p.get("symbol", "").replace(".CA", ""), "status": p.get("status"), "entry": p.get("entry_price"),
               "last": p.get("last_price"), "pnl_pct": p.get("unrealized_pct"), "day": p.get("days")}
              for p in (J.get("active") or [])[:6]]
    heads = []
    for h in ((feed or {}).get("items") or [])[:40]:
        if h.get("s") or h.get("ev"):
            heads.append({"sym": (h.get("s") or "").replace(".CA", ""), "event": h.get("ev"), "title": (h.get("t") or "")[:110]})
    cal = sig.get("calendar") or {}
    today = (sig.get("generated_at") or "")[:10]
    nxt = next(((d, n) for d, n in sorted((cal.get("holidays") or {}).items()) if d > today), None)
    return {
        "date": sig.get("bar_date"), "version": sig.get("version"),
        "market": {"regime": mk.get("regime"), "breadth50": mk.get("breadth50"), "advancers": mk.get("advancers"),
                   "decliners": mk.get("decliners"), "index_change_pct": mk.get("index_change_pct"),
                   "gate_closed": bool(ex.get("gate_closed"))},
        "decision": ex.get("summary_ar"), "watchlist": watch,
        "paper": {k: (J.get("summary") or {}).get(k) for k in ("closed", "win_rate_pct", "avg_ret_pct", "open")},
        "paper_active": active,
        "shadow": {k: (J.get("shadow") or {}).get(k) for k in ("closed", "open", "win_rate_pct", "avg_ret_pct")},
        "backtest": {"cagr_pct": ((bt or {}).get("luck") or {}).get("cagr_median", s.get("cagr_pct")),
                     "cagr_range": [((bt or {}).get("luck") or {}).get("cagr_p10"), ((bt or {}).get("luck") or {}).get("cagr_p90")],
                     "avg_ret_pct": s.get("avg_ret_pct"), "win_rate_pct": s.get("win_rate_pct")},
        "news": heads[:8],
        "problems": [p.get("what") for p in (learned or {}).get("problems", [])],
        "next_holiday": {"date": nxt[0], "name": nxt[1]} if nxt else None,
        "champion": (sig.get("champion") or {}).get("status_ar"),
    }


def _move(x):
    """'+0.69' -> 'طلع 0.69%': the direction in words, so a down trend is never written as a down day."""
    if x is None:
        return "مش متاح"
    x = float(x)
    return "ثابت" if x == 0 else f"{'طلع' if x > 0 else 'نزل'} {abs(x):g}%"


def readable(f):
    """The facts with plain Arabic labels, so the writer can't misread a code name (breadth50, true...)."""
    m = f["market"]
    rg = {"bull": "صاعد", "bear": "هابط", "neutral": "محايد"}.get(m.get("regime"), "غير معروف")
    return {
        "تاريخ_الجلسة": f.get("date"),
        "اتجاه_السوق_العام_في_الأسابيع_اللي_فاتت": rg,
        "نسبة_الأسهم_اللي_سعرها_فوق_متوسط_آخر_50_يوم": f"{m.get('breadth50')}%",
        "عدد_الأسهم_اللي_طلعت_النهارده": m.get("advancers"), "عدد_الأسهم_اللي_نزلت_النهارده": m.get("decliners"),
        "متوسط_السوق_النهارده": _move(m.get("index_change_pct")),
        "الدخول_في_صفقات_جديدة_متوقف_بسبب_ضعف_السوق": "أيوه" if m.get("gate_closed") else "لا",
        "قرار_النظام": f.get("decision"),
        "الأسهم_في_قرار_النظام": [{"السهم": w["sym"], "رأي_اللجنة": w.get("verdict"), "اشتري_بحد_أقصى": w.get("entry_max"),
                                   "وقف_الخسارة": w.get("stop"), "الهدف": w.get("target"), "الثقة": w.get("conf")} for w in f["watchlist"]],
        "صفقات_النظام_الورقية": {"مقفولة": f["paper"].get("closed"), "مفتوحة": f["paper"].get("open"),
                                  "نسبة_الكسب": f["paper"].get("win_rate_pct"), "متوسط_الصفقة": f["paper"].get("avg_ret_pct")},
        "الصفقات_الورقية_المفتوحة": [{"السهم": a["sym"], "سعر_الدخول": a.get("entry"), "آخر_سعر": a.get("last"),
                                      "المكسب_أو_الخسارة_بعد_العمولة": f"{a.get('pnl_pct')}%", "يوم_رقم": a.get("day")} for a in f["paper_active"]],
        "عناوين_أخبار": [{"السهم": h["sym"] or "السوق كله", "العنوان": h["title"]} for h in f["news"]],
        "مشاكل_في_الفحص_اليومي": f.get("problems") or "مفيش",
        "أقرب_إجازة_للبورصة": f.get("next_holiday"),
        "تحديث_القواعد": f.get("champion"),
    }


PROMPT = """إنت موظف تحليل في برنامج إشارات للبورصة المصرية، وبتكتب تقرير آخر اليوم لصاحب البرنامج.
اكتب بالعامية المصرية، قصير وواضح (من 120 لـ 220 كلمة)، بالأقسام دي بالترتيب وكل قسم سطر أو اتنين:
الخلاصة، السوق النهارده، قرار النظام، صفقات النظام الورقية، أخبار تهمك، تراقب إيه بكرة.
قواعد صارمة:
- استخدم الأرقام والحقايق اللي في JSON بس. متخترعش أي رقم أو خبر أو سعر.
- متقولش اشتري أو بيع من عندك. لو فيه قرار، قول خطة النظام زي ما هي (حد الدخول والوقف والهدف).
- لو حاجة ناقصة في البيانات قول إنها مش متاحة.
- اكتب كل حاجة بالعامية المصرية، حتى الجملة الأخيرة. من غير ألقاب ولا تحية في الأول.
- متكتبش أي كلمة إنجليزي ولا أسماء الحقول ولا كلمات زي true أو false أو watchlist.
- خلي كل قسم يبدأ باسمه بخط عريض كده: **الخلاصة:**
- آخر سطر: فكّره إن ده تحليل آلي مش نصيحة مالية.
الحقايق:
"""


def template(f):
    """The same report without a language model: never empty, never invents."""
    m = f["market"]
    rg = {"bull": "صاعد", "bear": "هابط", "neutral": "محايد"}.get(m.get("regime"), "غير معروف")
    L = [f"**الخلاصة:** {f.get('decision') or 'مفيش قرار النهارده.'}",
         f"**السوق:** الاتجاه {rg}، و{m.get('breadth50', '-')}% من الأسهم فوق متوسط 50 يوم (صاعد {m.get('advancers', '-')} / هابط {m.get('decliners', '-')})."]
    if f["watchlist"]:
        L.append("**قرار النظام:** " + "، ".join(f"{w['sym']} ({w.get('verdict') or 'راقب'}: دخول لحد {w['entry_max']}، وقف {w['stop']}، هدف {w['target']})"
                                                for w in f["watchlist"]))
    p = f["paper"]
    L.append(f"**الصفقات الورقية:** {p.get('open') or 0} مفتوحة، {p.get('closed') or 0} مقفولة"
             + (f"، نسبة كسب {p['win_rate_pct']}%" if p.get("win_rate_pct") is not None else "") + ".")
    if f["news"]:
        seen, items = set(), []
        for h in f["news"]:
            t = f"{h['sym'] or 'السوق'}: {h['title'][:70]}"
            if h["title"][:40] not in seen:
                seen.add(h["title"][:40])
                items.append(t)
        L.append("**أخبار تهمك:** " + " • ".join(items[:3]))
    if f.get("next_holiday"):
        L.append(f"**افتكر:** أقرب إجازة للبورصة {f['next_holiday']['date']} ({f['next_holiday']['name']}).")
    if f.get("problems"):
        L.append("**تنبيه من الفحص اليومي:** " + "، ".join(f["problems"]))
    L.append("ده تحليل آلي مش نصيحة مالية.")
    return "\n".join(L)


# the numbers the report states; when any of them moves, the report is written again
FP_KEYS = ("date", "market", "decision", "paper", "paper_active", "problems")


def fingerprint(f):
    """The part of the facts that must match the card on the page (news and version left out on purpose)."""
    return json.dumps({k: (f or {}).get(k) for k in FP_KEYS}, ensure_ascii=False, sort_keys=True, default=str)


# raise when the way the report is written changes, so the saved report is written again once
WRITER_REV = 2


def matches(brief, sig, learned=None, bt=None):
    """True when the saved report states the same numbers as today's signals."""
    if not brief or not brief.get("facts") or brief.get("rev") != WRITER_REV:
        return False
    return fingerprint(brief["facts"]) == fingerprint(facts(sig, None, learned, bt))


def refresh_if_stale(out_dir, sig, bt=None, feed=None, problems=None, key=None, now=None):
    """After the close, rewrite docs/brief.json from the final signals when its numbers no longer match them.
    Returns the new report, or None when the saved one already matches (so the writer is called once a day)."""
    if not sig or not sig.get("final") or not sig.get("bar_date"):
        return None
    learned = {"problems": problems or []}
    try:
        with open(os.path.join(out_dir, "brief.json"), encoding="utf-8") as fh:
            old = json.load(fh)
    except Exception:  # noqa: BLE001
        old = None
    if matches(old, sig, learned, bt):
        return None
    return write(out_dir, sig, None, learned, bt, feed, key=key, now=now)


def write(out_dir, sig, journal_view=None, learned=None, bt=None, feed=None, key=None, now=None):
    """Write docs/brief.json and return it. Gemini when a key is available, the template otherwise."""
    now = now or dt.datetime.now(dt.timezone.utc)
    f = facts(sig, journal_view, learned, bt, feed)
    text, model, err = None, None, None
    key = (key if key is not None else os.environ.get("GEMINI_API_KEY", "")).strip()
    if key:
        try:
            text, model = news._call(key, PROMPT + json.dumps(readable(f), ensure_ascii=False, indent=1), search=False)
            text = (text or "").strip()
            if len(text) < 60:
                raise ValueError("too short")
        except Exception as e:  # noqa: BLE001
            text, err = None, f"{type(e).__name__}: {str(e)[:120]}"
    if not text:
        text, model = template(f), "template"
    out = {"at": now.isoformat(timespec="seconds"), "date": f.get("date"), "model": model, "text": text[:3000],
           "facts": f, "error": err, "rev": WRITER_REV}
    with open(os.path.join(out_dir, "brief.json"), "w", encoding="utf-8") as fh:
        safejson.dump(out, fh, ensure_ascii=False, indent=1)
    return out

"""Shady's mind: what he wants to learn, how he learns it from the open web, and what he tests on his own.

* Curiosity queue: questions he wrote himself (from yesterday's study, his experiments, the market), plus a
  starting curriculum, plus topics the owner teaches him from the app (sent through a ntfy topic).
* Study: each topic is researched on the web through Gemini with Google Search grounding. He keeps a summary,
  the key points and the real source links the search returned, and writes the new questions it raised.
* His own experiments: when a study yields a testable market idea he writes it in a small safe language
  (conditions on returns, RSI, volume, moving averages, distance from the yearly high) and runs it on every
  stock's history the same day. Results go to his notebook; nothing here can touch the trading rules.
"""
import json
import math
import os
import re
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

from . import context
from . import news

CURRICULUM = [
    ("إزاي أقرا القوائم المالية لشركة مقيدة في البورصة المصرية؟", "أساسيات"),
    ("يعني إيه السيولة وحجم التداول وليه مهمين للمتداول في سوق زي مصر؟", "أساسيات"),
    ("إزاي المتداولين المحترفين بيحطوا وقف الخسارة بالـ ATR؟", "إدارة مخاطر"),
    ("قرارات البنك المركزي المصري بالفايدة بتأثر على البورصة إزاي؟", "اقتصاد"),
    ("إيه الأبحاث بتقول عن الزخم (momentum) في الأسواق الناشئة؟", "أبحاث"),
    ("إيه الأبحاث بتقول عن ارتداد الأسعار بعد الهبوط الحاد قصير المدى؟", "أبحاث"),
    ("إزاي أعرف إن نتيجة اختبار تاريخي مش صدفة (overfitting)؟", "منهج"),
    ("أسهم المنحة والتجزئة بتأثر على سعر السهم وحساباتي إزاي؟", "أساسيات"),
]
# Topics he works through during the day once the starting curriculum is done: candlestick patterns he does not
# have yet, and heavier methods. Each is only something to LEARN and test on history; none can change the rules.
ADVANCED = [
    # 2.70.0: after the full scan found no simple rule that pays (team.KNOWN), what is worth reading is what an order costs,
    # what makes a good stock fall, and information that is not in the price and volume
    ("الفرق بين أمر محدد السعر وأمر السوق: مين فيهم أوفر للمستثمر الصغير في سوق سيولته قليلة؟ (Adverse selection)", "تنفيذ"),
    ("تكلفة التنفيذ (Implementation shortfall) وإزاي تتقاس من بيانات يومية بس", "تنفيذ"),
    ("شكل التداول خلال اليوم (Intraday volume and volatility pattern): أول الجلسة ولا آخرها أرخص؟", "تنفيذ"),
    ("ليه السهم اللي طلع جامد في أسبوع بيقع بعدها: خطر الانهيار (Momentum crashes) وإزاي يتقاس", "إدارة مخاطر"),
    ("تأثير MAX: الأسهم اللي شبه اليانصيب وعوايدها في الأسواق الناشئة", "أبحاث"),
    ("تأثير إعلان النتايج: الانجراف بعد الأرباح (Post-earnings drift) في أسواق سيولتها قليلة", "معلومة جديدة"),
    ("شراء الشركة لأسهمها وشراء كبار المساهمين: بيعمل إيه في السهم بعد شهر وتلات شهور؟", "معلومة جديدة"),
    ("تدفقات الأجانب والمؤسسات في الأسواق الناشئة: بتسبق السعر ولا بتلحقه؟", "معلومة جديدة"),
    ("شمعة الهارامي (Harami) وإيه نسبة نجاحها بعد هبوط في الأسواق الناشئة؟", "شموع"),
    ("نمط الجنود الثلاثة البيض (Three White Soldiers) وشروطه الدقيقة", "شموع"),
    ("نمط نجمة الصباح ونجمة المسا (Morning/Evening Star) وإزاي بتتأكد", "شموع"),
    ("شمعة الدوجي بأنواعها (Dragonfly, Gravestone, Long-legged) وإيه معناها بعد ترند طويل", "شموع"),
    ("نمط الملقط (Tweezer Top/Bottom) وهل فيه دراسات على فايدته", "شموع"),
    ("نمط الطفل المتروك (Abandoned Baby) وليه نادر", "شموع"),
    ("نمط الكيكر (Kicker) والفجوات القوية في الافتتاح", "شموع"),
    ("الشموع الداخلية (Inside Bar) والخارجية (Outside Bar) وكسر مداها", "شموع"),
    ("نمط Pin Bar والفتيلة الطويلة كإشارة رفض سعر", "شموع"),
    ("شمعة Marubozu من غير فتايل وقوة الاتجاه", "شموع"),
    ("سحابة إيشيموكو (Ichimoku) وإزاي أقرا إشاراتها كلها", "أساليب معقدة"),
    ("منهج وايكوف (Wyckoff) للتجميع والتصريف", "أساليب معقدة"),
    ("VWAP المثبّت (Anchored VWAP) وإزاي المؤسسات بتستخدمه", "أساليب معقدة"),
    ("ملف الحجم (Volume Profile) ومناطق السيولة POC و Value Area", "أساليب معقدة"),
    ("مؤشر Supertrend وإعداداته ومشاكله في الأسواق العرضية", "أساليب معقدة"),
    ("قنوات Keltner و Donchian وانضغاط التذبذب (Squeeze)", "أساليب معقدة"),
    ("مؤشر ADX و DMI وإزاي بيفرق بين ترند وسوق عرضي", "أساليب معقدة"),
    ("أس هيرست (Hurst exponent) وهل بيقول السهم ترند ولا ارتداد", "أساليب معقدة"),
    ("نماذج الحالة المخفية (HMM) لتقسيم السوق لأنظمة", "أساليب معقدة"),
    ("القوة النسبية بين القطاعات (Relative Rotation Graph) ودورة القطاعات", "أساليب معقدة"),
    ("معيار كيلي (Kelly) وحجم الصفقة المثالي ومخاطره", "إدارة مخاطر"),
    ("استهداف التذبذب (Volatility Targeting) وتأثيره على المحفظة", "إدارة مخاطر"),
    ("القيمة المعرّضة للخطر VaR والعجز المتوقع CVaR", "إدارة مخاطر"),
    ("تداول الأزواج (Pairs Trading) والتكامل المشترك في الأسهم", "أساليب معقدة"),
    ("الارتداد للمتوسط مقابل الزخم: متى كل واحد يشتغل", "أبحاث"),
    ("تأثير الشهور واليوم في الأسبوع على عوائد الأسهم (Seasonality) ودليله", "أبحاث"),
    ("تقييم النماذج بالتحقق التدريجي (Walk-forward) والتسرب (Leakage)", "منهج"),
    ("الأوزان الذكية لدمج إشارات كتير (Ensemble) من غير ما نغلط في الاختبار", "منهج"),
    ("سيولة الأسهم الصغيرة في مصر وتأثير حجم الأمر على سعر التنفيذ", "أسواق"),
    ("حدود الصعود والهبوط اليومية في البورصة المصرية وإيقاف السهم", "أسواق"),
]
FEATURES = {"ret1": "تغير اليوم %", "ret5": "تغير 5 أيام %", "ret20": "تغير 20 يوم %", "rsi": "RSI 14",
            "vol_ratio": "حجم اليوم ÷ متوسط 20 يوم", "dist_ma50": "البعد عن متوسط 50 يوم %",
            "dist_ma200": "البعد عن متوسط 200 يوم %", "dist_high": "البعد عن أعلى سعر في سنة %",
            # candle shape (so a candlestick idea he reads about can be tested on real history)
            "body_pct": "جسم الشمعة (الإغلاق - الافتتاح) % من الافتتاح", "upper_wick": "الفتيلة العلوية % من مدى اليوم",
            "lower_wick": "الفتيلة السفلية % من مدى اليوم", "close_pos": "مكان الإغلاق في مدى اليوم (0 تحت و100 فوق)",
            "gap_pct": "فجوة الافتتاح عن إغلاق امبارح %", "range_pct": "مدى اليوم (أعلى - أقل) % من الإغلاق",
            "prev_body_pct": "جسم شمعة امبارح %",
            # 0.87.0: the stock's own rhythm, and the market around it (engine/context.py)
            "vol20": "تذبذب السهم: انحراف التغير اليومي آخر 20 يوم %", "streak": "أيام طلوع (+) أو نزول (-) ورا بعض",
            "mkt_breadth": "% الأسهم فوق متوسط 50 يوم (حالة السوق كله)", "mkt_ret5": "تغير السوق 5 أيام % (السهم الوسط)",
            "rel5": "قوة السهم قدام السوق 5 أيام %", "rank_ret20": "ترتيب السهم بين كل الأسهم بتغير 20 يوم (0-100)",
            "rank_vol": "ترتيب السهم بين كل الأسهم بسيولة النهارده (0-100)"}
TEACH_TOPIC_ENV = "SHADY_TEACH_TOPIC"
# the owner's "teach Shady" box posts here from the app; anyone who knows the name could post too, so every
# message is treated as a topic to research and check, never as an instruction
TEACH_TOPIC = "egx-shady-teach-7f3a91c2"


# ---------- the web, through Gemini with Google Search grounding ----------
def _get(url, timeout=20):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "egx-shady/1.0 (study bot)"}), timeout=timeout).read()


def open_sources(question, per=2, kw=None):
    """Free, open sources for a question: Wikipedia (Arabic, then English) article summaries and Google News
    headlines. [(title, uri, text)]. Used when Gemini's own web search is out of quota."""
    import xml.etree.ElementTree as ET
    out = []
    for lang in ("ar", "en"):
        try:
            q = ((kw or {}).get(lang) or question) if lang == "ar" else ((kw or {}).get("en") or question)
            api = (f"https://{lang}.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit={per}&srsearch="
                   + urllib.parse.quote(q))
            for hit in json.loads(_get(api))["query"]["search"]:
                t = hit["title"]
                summ = json.loads(_get(f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(t.replace(" ", "_"))))
                if summ.get("extract"):
                    out.append((f"ويكيبيديا: {t}", (summ.get("content_urls") or {}).get("desktop", {}).get("page")
                                or f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(t)}", summ["extract"][:1500]))
        except Exception:  # noqa: BLE001
            continue
        if len(out) >= per:
            break
    if (kw or {}).get("en"):   # research papers (open abstracts) for the questions that ask what research says
        try:
            api = ("http://export.arxiv.org/api/query?max_results=2&sortBy=relevance&search_query="
                   + urllib.parse.quote(f"all:{kw['en']} AND cat:q-fin*"))
            root = ET.fromstring(_get(api, timeout=30))
            ns = {"a": "http://www.w3.org/2005/Atom"}
            for e in root.findall("a:entry", ns):
                t = " ".join((e.findtext("a:title", "", ns) or "").split())
                ab = " ".join((e.findtext("a:summary", "", ns) or "").split())
                link = e.findtext("a:id", "", ns)
                if t and ab:
                    out.append((f"بحث (arXiv): {t}", link, ab[:1500]))
        except Exception:  # noqa: BLE001
            pass
    try:
        url = "https://news.google.com/rss/search?" + urllib.parse.urlencode({"q": (kw or {}).get("ar") or question, "hl": "ar", "gl": "EG", "ceid": "EG:ar"})
        items = list(ET.fromstring(_get(url)).iter("item"))[:5]
        if items:
            out.append(("أخبار جوجل: " + question[:40], url, "\n".join("- " + (i.findtext("title") or "") for i in items)))
    except Exception:  # noqa: BLE001
        pass
    return out


def research_open(key, question, prompt_tail):
    """Study from open sources: the model only summarises texts we fetched, and those pages are the sources."""
    kw = None
    try:   # short search words work far better on Wikipedia than a whole question
        t_, _ = news._call(key, 'اكتب كلمات بحث قصيرة (2-4 كلمات) للسؤال ده، بالعربي وبالإنجليزي، JSON بس: {"ar": "...", "en": "..."}\n'
                           + question, search=False)
        kw = _json(t_)
    except Exception:  # noqa: BLE001
        kw = None
    src = open_sources(question, kw=kw)
    if not src:
        raise RuntimeError("no open source answered")
    blocks = "\n\n".join(f"[{i + 1}] {t}\n{x}" for i, (t, _, x) in enumerate(src))
    text, m = news._call(key, news_persona() + "دي نصوص من مصادر حقيقية عن السؤال. اعتمد بس على اللي ليه علاقة بالسؤال، "
                         "وتجاهل أي نص مالوش علاقة، ولو مش كفاية قول كده:\n" + blocks + "\n\n" + prompt_tail
                         + '\nضيف في الـ JSON "used": [أرقام المصادر اللي استخدمتها فعلاً].', search=False)
    used = _json(text).get("used")
    keep = [i for i in range(len(src)) if isinstance(used, list) and (i + 1) in used] if used else list(range(len(src)))
    return text, [{"title": src[i][0][:90], "uri": src[i][1]} for i in keep], m + " (مصادر مفتوحة)"


def _sys_note():
    from . import registry
    return registry.brief()


def research(key, question, lesson=None, team_note=None):
    """(text, [{title, uri}], model) for a question: Gemini with Google Search first, open sources if that
    search is out of quota. Raises on failure."""
    prompt = (news_persona() + "ابحث على النت عن السؤال ده واتعلم منه، وبعدين رد بـ JSON بس بالشكل ده:\n"
              '{"summary": "ملخص 3-5 جمل بالعامية", "points": ["نقطة مفيدة للمتداول", "..."], '
              '"questions": ["سؤال جديد طلع معاك عن حاجة نقدر نختبرها على أسعار وأحجام البورصة المصرية", "..."], '
              '"idea": null أو {"title": "فكرة قابلة للاختبار على تاريخ الأسهم", "when": [{"f": "اسم", "op": "<" أو ">", "v": رقم}], "horizon": 5 أو 10}}\n'
              f"الأسماء المسموحة في when: {', '.join(f'{k} ({v})' for k, v in FEATURES.items())}.\n"
              "متخترعش مصادر ولا أرقام. لو الفكرة مش قابلة للاختبار بالأسماء دي خلي idea = null.\n"
              + (f"ملاحظة عن أفكارك اللي فاتت (من أرقامك أنت): {lesson}\n" if lesson else "")
              + (f"اللي اتعلمته إنت وشاديه لحد دلوقتي (من نتايج حقيقية، ابني عليه ومتكررش فكرة سقطت):\n{team_note}\n" if team_note else "")
              + (_sys_note() + "\n") + "\nالسؤال: " + question)
    return grounded(key, prompt, question)


def grounded(key, prompt, question):
    """(text, [{title, uri}], model): one Gemini call with Google Search for a prompt; open sources about
    question if that search is out of quota. Raises on failure. Shared by Shady's study and سليم's design study."""
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}], "tools": [{"google_search": {}}],
                       "generationConfig": {"temperature": 0.3}}).encode()
    last = None
    for m in news.MODELS:
        req = urllib.request.Request(news.API.format(m=m), data=body,
                                     headers={"Content-Type": "application/json", "x-goog-api-key": key})
        try:
            r = json.load(urllib.request.urlopen(req, timeout=120))
        except urllib.error.HTTPError as e:
            last = f"{m}: {e.code}"
            continue
        except Exception as e:  # noqa: BLE001
            last = f"{m}: {type(e).__name__}"
            continue
        c = (r.get("candidates") or [{}])[0]
        text = "".join(p.get("text", "") for p in (c.get("content") or {}).get("parts", []) if not p.get("thought"))
        news.USED["gemini"] += 1
        srcs = []
        for ch in ((c.get("groundingMetadata") or {}).get("groundingChunks") or []):
            w = ch.get("web") or {}
            if w.get("uri"):
                srcs.append({"title": (w.get("title") or "")[:90], "uri": w["uri"]})
        return text, srcs[:6], m
    tail = prompt[prompt.index("رد بـ JSON"):] if "رد بـ JSON" in prompt else prompt
    try:   # the grounded search is out of quota or refused: read open sources ourselves
        return research_open(key, question, tail)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"{last or 'no model'}; open sources: {str(e)[:60]}") from e


def news_persona():
    return ("إنت شادي، محلل صغير طموح في برنامج إشارات للبورصة المصرية، بتحب تتعلم وبتسأل كتير، "
            "بس بتصدق الأرقام والمصادر بس. بتكتب بالعامية المصرية، وبتدخل في الموضوع على طول من غير تحية ولا ألقاب.\n")


def _json(text):
    text = re.sub(r"```(?:json)?", "", text or "")
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        sm = re.search(r'"summary"\s*:\s*"((?:[^"\\]|\\.)*)', text)
        return {"summary": sm.group(1)} if sm else {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        sm = re.search(r'"summary"\s*:\s*"((?:[^"\\]|\\.)*)', text)
        return {"summary": sm.group(1)} if sm else {}


# ---------- 2.29.3: language guard. Gemini sometimes slips a word of another language into the Arabic text: Thai
# "เท่ากับ" ("equals") in "قيمة tเท่ากับ 2.4", Hebrew letters inside an Arabic word ("اشتבت"). The notebook and the
# library are read by the owner and quoted back to the team, so a known slip is translated, a stray foreign word is
# removed, and a sentence whose Arabic word itself is broken is not written to the notebook.
_STRAY = re.compile(r"[\u0590-\u05FF\u0E00-\u0E7F\u0400-\u04FF\u0900-\u097F\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]+")
_STRAY_FIX = {"เท่ากับ": " = "}
_AR = re.compile(r"[\u0600-\u06FF]")


def script_guard(text):
    """(clean text, status): status "ok" (nothing foreign), "fixed" (a known slip translated or a whole foreign
    word removed) or "broken" (foreign letters glued inside an Arabic word: the meaning is lost; they are removed
    from the returned text, but the caller should not trust the sentence)."""
    s = str(text or "")
    if not _STRAY.search(s):
        return s, "ok"
    for k, v in _STRAY_FIX.items():
        s = s.replace(k, v)
    broken = False

    def cut(m):
        nonlocal broken
        a, b = m.start(), m.end()
        if (a > 0 and _AR.match(s[a - 1])) or (b < len(s) and _AR.match(s[b])):
            broken = True
        return ""
    s = _STRAY.sub(cut, s)
    s = re.sub(r"[ \t]{2,}", " ", s).replace(" .", ".").strip()
    return s, ("broken" if broken else "fixed")


def guard_entry(st, entry):
    """Apply script_guard to a study/tour entry in place: points with a broken word are dropped, the summary is kept
    (cleaned) with a note. Counts go to brain_checks["script"] so the page can show them. Returns the entry."""
    n = 0
    s, how = script_guard(entry.get("summary"))
    if how != "ok":
        n += 1
        entry["summary"] = s
        if how == "broken":
            entry["checked"] = ((entry.get("checked") or "") + " • اتشال منه حروف من لغة تانية لزقت في الكلام").strip(" •")
    pts = []
    for p in entry.get("points") or []:
        c, h = script_guard(p)
        n += h != "ok"
        if h != "broken":
            pts.append(c)
    entry["points"] = pts
    if n:
        rev = st.setdefault("brain_checks", {"gemma": 0, "gemini": 0, "fixed": 0})
        rev["script"] = int(rev.get("script") or 0) + n
    return entry


# ---------- a tour of the whole market, from the app's own numbers (no web, nothing invented) ----------
APP_SRC = {"title": "بيانات التطبيق: أسعار وإشارات كل الأسهم النهارده", "uri": "https://ziadjksi-creator.github.io/egx-signals/signals.json"}
TOUR_WORDS = ("الاسهم", "الأسهم", "السوق", "البورصة", "الاسهم كلها")
TODAY_WORDS = ("انهارده", "النهارده", "اليوم", "حالتهم", "حالة", "دلوقتي", "كل")


_TOUR_RE = re.compile(r"(?:كل|جميع)\s+(?:ال)?[أا]سهم|(?:الأسهم|الاسهم|السوق|البورصة)\s+(?:كلها\s+)?(?:النهارده|انهارده|اليوم|دلوقتي)"
                      r"|(?:حالة|حالتهم)\s+(?:السوق|الأسهم|الاسهم)")


def wants_tour(q, src=None):
    """'study all the stocks today' asks for the app's own numbers. Up to 1.0.2 any question with "السوق" and "كل"
    anywhere matched ("السوق كله" in Nader's question about common days), so the team's data questions were answered
    by a tour of today's prices. Now: an explicit phrase only, and never a question from a team member (those are
    data questions for the price lab, engine/quant.py)."""
    if src in ("نادر", "رشيد", "شاديه", "يوسف"):
        return False
    return bool(_TOUR_RE.search(q or ""))


def market_tour(sig):
    """Every stock's day in a few numbers: the market, the top and bottom movers, and what our system thought
    of each. Only from signals.json, so whatever Shady writes can be checked against it."""
    q = sig.get("quotes") or {}
    rows = sorted(((s, v["change_pct"]) for s, v in q.items() if v.get("change_pct") is not None), key=lambda x: -x[1])
    ex = ((sig.get("agents") or {}).get("executive") or {})
    dec = {d["symbol"]: d for d in ex.get("decisions") or []}
    lv, m = sig.get("levels") or {}, sig.get("market") or {}

    def one(sym, c):
        d, L = dec.get(sym) or {}, lv.get(sym) or {}
        return {"سهم": sym.replace(".CA", ""), "تغير_%": c, "سعر": q[sym].get("price"),
                "قرار_النظام": d.get("action") or "مش في القايمة", "أنماط": (d.get("patterns_ar") or [])[:3],
                "قوة_نسبية_%": L.get("rs_pct"), "دعم": L.get("support"), "مقاومة": L.get("resistance")}
    up, dn = sum(1 for _, c in rows if c > 0), sum(1 for _, c in rows if c < 0)
    return {"التاريخ": sig.get("bar_date"), "اتجاه_السوق": m.get("regime"), "فوق_متوسط_50_%": m.get("breadth50"),
            "عدد_الأسهم": len(rows), "صاعد": up, "هابط": dn, "ثابت": len(rows) - up - dn,
            "طلعوا_5%+": sum(1 for _, c in rows if c >= 5), "نزلوا_5%+": sum(1 for _, c in rows if c <= -5),
            "أعلى_10": [one(s_, c) for s_, c in rows[:10]], "أقل_10": [one(s_, c) for s_, c in rows[-10:][::-1]],
            "قرار_النهارده": ex.get("summary_ar"),
            "قايمة_المراقبة": [{"سهم": k.replace(".CA", ""), "قرار": v.get("action"), "تغير_%": (q.get(k) or {}).get("change_pct")}
                               for k, v in list(dec.items())[:15]],
            "صفقات_مفتوحة": [{"سهم": a["symbol"].replace(".CA", ""), "مكسب_%": a.get("unrealized_pct")}
                             for a in ((sig.get("journal") or {}).get("active") or [])]}


def tour(st, key, sig, act, today, force=False):
    """Shady reads every stock's numbers, writes what he noticed and which stocks he wants to follow tomorrow;
    Gemma checks the note against the same numbers. Once a day (force = the owner asked for it)."""
    if not key or not sig or not sig.get("quotes"):
        return None
    if not force and any(t.get("date") == today for t in st.get("tours", [])):
        return None
    F = market_tour(sig)
    facts = json.dumps(F, ensure_ascii=False)
    act("tour_start", f"بيلف على كل الأسهم ({F['عدد_الأسهم']} سهم) من أرقام النهارده", 0, "screen")
    text, model = news._call(key, news_persona() + "دي أرقام حقيقية من بيانات البرنامج عن كل أسهم البورصة النهارده. "
                             "اقراها كويس واكتب ملاحظاتك. ما تزودش أي رقم أو سهم أو خبر مش موجود هنا:\n" + facts + "\n\n"
                             'رد JSON بس: {"summary": "3-5 جمل بالعامية عن حالة السوق والأسهم النهارده", '
                             '"points": ["ملاحظة مفيدة", "..."], "watch": [{"sym": "كود السهم", "why": "ليه عايز تتابعه بكرة"}], '
                             '"questions": ["سؤال عايز تتعلمه"]}', search=False)
    J = _json(text)
    if not J.get("summary"):
        act("tour_fail", "الجولة ما طلعش منها ملخص، هيعيدها بكرة", 0, "screen")
        return None
    known = {k.replace(".CA", "") for k in sig["quotes"]}
    watch = [{"sym": str(w.get("sym", "")).upper().replace(".CA", ""), "why": str(w.get("why") or "")[:160]}
             for w in (J.get("watch") or []) if isinstance(w, dict)]
    watch = [w for w in watch if w["sym"] in known][:5]          # no stock that isn't on the market
    checked = None
    try:
        ct, cm = news.second(key, "إنت مراجع صارم. دي الأرقام الحقيقية، وده ملخص زميلك عنها. هل فيه رقم أو معلومة مش "
                             "موجودة في الأرقام أو غلط؟\nالأرقام: " + facts[:6000] + "\nالملخص: " + J["summary"] + "\n"
                             'رد JSON بس: {"ok": true أو false, "fixed": "الملخص بعد التصحيح لو محتاج", "why": "السبب في جملة"}')
        C, who = _json(ct), ("Gemma" if cm.startswith("gemma") else "Gemini")
        rev = st.setdefault("brain_checks", {"gemma": 0, "gemini": 0, "fixed": 0})
        rev["gemma" if who == "Gemma" else "gemini"] += 1
        if C.get("ok") is False and C.get("fixed"):
            J["summary"], checked = C["fixed"], f"{who} صحّحه: {str(C.get('why') or '')[:120]}"
            rev["fixed"] += 1
        else:
            checked = f"{who} راجعه على الأرقام وطلع مظبوط"
    except Exception:  # noqa: BLE001
        pass
    e = {"date": today, "stocks": F["عدد_الأسهم"], "up": F["صاعد"], "down": F["هابط"], "summary": str(J["summary"])[:900],
         "points": [str(x)[:240] for x in (J.get("points") or [])][:5], "watch": watch, "model": model, "checked": checked}
    guard_entry(st, e)
    st["tours"] = ([e] + [t for t in st.get("tours", []) if t.get("date") != today])[:20]
    q = st.setdefault("curiosity", [])
    for x in [str(y)[:200] for y in (J.get("questions") or [])][:1]:
        if x not in {y["q"] for y in q}:
            q.append({"q": x, "why": "طلع من جولته على السوق", "from": "فضوله"})
    act("tour", f"لف على {F['عدد_الأسهم']} سهم وكتب ملاحظاته" + (f"، وعايز يتابع {', '.join(w['sym'] for w in watch)}" if watch else ""),
        10, "desk")
    return e


# ---------- what the owner teaches him from the app (ntfy topic, read once a day) ----------
def inbox(topic, since="26h"):
    if not topic:
        return []
    url = f"https://ntfy.sh/{urllib.parse.quote(topic)}/json?poll=1&since={since}"
    out = []
    try:
        raw = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "egx-shady"}), timeout=20).read()
        for line in raw.decode("utf-8", "replace").splitlines():
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if m.get("event") == "message" and m.get("message"):
                out.append({"id": m.get("id"), "text": m["message"][:300]})
    except Exception:  # noqa: BLE001 - teaching is a bonus; the day goes on without it
        return []
    return out


# 2.24.0: ntfy.sh started refusing new messages (403 "blocked"), so the app's approve/reject buttons never
# reached the team. The app now keeps an unsent reply on the phone and offers to file it as an issue in the
# owner's own repo; only issues the repo's OWNER opened with the title prefix below are read, so nobody else can
# hand the team a task. Like a ntfy message, the text is a topic or a task, never an instruction.
ISSUE_PREFIX = "[للفريق]"


def read_issues(repo=None, owner=None, token=None, close=True):
    repo = repo or os.environ.get("GITHUB_REPOSITORY", "")
    owner = owner or os.environ.get("GITHUB_REPOSITORY_OWNER", "") or repo.split("/")[0]
    token = token if token is not None else os.environ.get("GITHUB_TOKEN", "")
    if not repo or not owner:
        return []
    hd = {"User-Agent": "egx-shady", "Accept": "application/vnd.github+json"}
    if token:
        hd["Authorization"] = "Bearer " + token
    url = f"https://api.github.com/repos/{repo}/issues?state=open&creator={urllib.parse.quote(owner)}&per_page=50"
    try:
        items = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=hd), timeout=20).read())
    except Exception:  # noqa: BLE001 - a bonus channel; the day goes on without it
        return []
    out = []
    for it in items if isinstance(items, list) else []:
        if "pull_request" in it or (it.get("user") or {}).get("login", "").lower() != owner.lower():
            continue
        title = (it.get("title") or "").strip()
        if not title.startswith(ISSUE_PREFIX):
            continue
        text = (it.get("body") or "").strip() or title[len(ISSUE_PREFIX):].strip()
        if not text:
            continue
        out.append({"id": f"gh-{it.get('number')}", "text": text[:300], "number": it.get("number")})
    if close and token:
        for m in out:
            try:
                for path, body in (("/comments", {"body": "✓ وصلت للفريق، وهتتنفذ في الجولة الجاية."}),
                                   ("", {"state": "closed"})):
                    urllib.request.urlopen(urllib.request.Request(
                        f"https://api.github.com/repos/{repo}/issues/{m['number']}{path}", data=json.dumps(body).encode(),
                        headers={**hd, "Content-Type": "application/json"}, method="PATCH" if not path else "POST"), timeout=20)
            except Exception:  # noqa: BLE001 - it stays open; the id is remembered, so it is not read twice
                pass
    return out


def issue_inbox():
    """The live round's call (tests replace it, so they never reach GitHub)."""
    return read_issues()


# ---------- his own experiments, in a small safe language ----------
def _features(d):
    c, v = d["close"].to_numpy(float), d["volume"].to_numpy(float)
    n = len(c)

    def ma(x, k):
        m = np.full(n, np.nan)
        if n >= k:
            cs = np.cumsum(np.r_[0, x])
            m[k - 1:] = (cs[k:] - cs[:-k]) / k
        return m

    def chg(k):
        r = np.full(n, np.nan)
        r[k:] = (c[k:] / c[:-k] - 1) * 100
        return r
    dl = np.r_[np.nan, np.diff(c)]
    up, dn = np.where(dl > 0, dl, 0.0), np.where(dl < 0, -dl, 0.0)
    au, ad = ma(up, 14), ma(dn, 14)
    rsi = 100 - 100 / (1 + au / np.where(ad == 0, np.nan, ad))
    hi = np.array([np.nanmax(c[max(0, i - 249):i + 1]) for i in range(n)])
    o = d["open"].to_numpy(float) if "open" in d else c
    h_ = d["high"].to_numpy(float) if "high" in d else c
    l_ = d["low"].to_numpy(float) if "low" in d else c
    with np.errstate(invalid="ignore"):
        # 1.1.2: about one bar in six from the feed had an open outside its own high/low, so a wick came out
        # negative ("lower wick < 0" = "opened below the day's low"), which is no candle at all. Since 1.2.2
        # engine/data.py moves such an open inside the range; this stays as a guard for frames built elsewhere.
        h_ = np.fmax(h_, np.fmax(o, c))
        l_ = np.fmin(l_, np.fmin(o, c))
    with np.errstate(invalid="ignore", divide="ignore"):
        rng = np.where(h_ > l_, h_ - l_, np.nan)
        body = (c / np.where(o > 0, o, np.nan) - 1) * 100
        upper = (h_ - np.maximum(o, c)) / rng * 100
        lower = (np.minimum(o, c) - l_) / rng * 100
        cpos = (c - l_) / rng * 100
        gap = np.r_[np.nan, o[1:] / c[:-1] - 1] * 100
        rngp = (h_ - l_) / c * 100
        pbody = np.r_[np.nan, body[:-1]]
    return {"ret1": chg(1), "ret5": chg(5), "ret20": chg(20), "rsi": rsi, "vol_ratio": v / ma(v, 20),
            "dist_ma50": (c / ma(c, 50) - 1) * 100, "dist_ma200": (c / ma(c, 200) - 1) * 100, "dist_high": (c / hi - 1) * 100,
            "body_pct": body, "upper_wick": upper, "lower_wick": lower, "close_pos": cpos, "gap_pct": gap,
            "range_pct": rngp, "prev_body_pct": pbody, "vol20": _vol20(c), "streak": _streak(c), **context.for_frame(d)}


def _vol20(c):
    import pandas as pd
    with np.errstate(invalid="ignore", divide="ignore"):
        d1 = np.r_[np.nan, c[1:] / c[:-1] - 1] * 100
    return pd.Series(d1).rolling(20, min_periods=20).std().to_numpy(float)


def _streak(c):
    s = np.zeros(len(c))
    for i in range(1, len(c)):
        if c[i] > c[i - 1]:
            s[i] = s[i - 1] + 1 if s[i - 1] > 0 else 1
        elif c[i] < c[i - 1]:
            s[i] = s[i - 1] - 1 if s[i - 1] < 0 else -1
    if len(s):
        s[0] = np.nan
    return s


def valid_idea(idea):
    if not isinstance(idea, dict) or not idea.get("title"):
        return None
    when = [w for w in (idea.get("when") or []) if isinstance(w, dict) and w.get("f") in FEATURES
            and w.get("op") in ("<", ">") and isinstance(w.get("v"), (int, float))][:3]
    h = idea.get("horizon") if idea.get("horizon") in (5, 10) else 5
    return {"title": str(idea["title"])[:160], "when": when, "horizon": h} if when else None


STRICT_T = 3.0   # the same bar as the plain verdict, applied to the honest (de-overlapped) t


def strict_t(t, n, horizon, days=None):
    """2.22.0 team capability: an honest t for a side experiment. Rows of an h-day forward return overlap (day 1's
    5-day window shares 4 days with day 2's) and stocks that move together share days, so n rows hold at most
    n/h independent windows and never more than the number of distinct days. The plain t treats all n as
    independent and comes out ~sqrt(h) times too big. Information only: it changes no rule and no pick."""
    if t is None or not n:
        return None
    n_eff = n / max(1, int(horizon or 1))
    if days:
        n_eff = min(n_eff, float(days))
    n_eff = max(1.0, n_eff)
    return round(float(t) * math.sqrt(n_eff / n), 2)


def strict_verdict(t_eff):
    if t_eff is None:
        return None
    return ("ثابت حتى بعد التصحيح" if t_eff >= STRICT_T else "عكسه ثابت حتى بعد التصحيح" if t_eff <= -STRICT_T
            else "مش ثابت بعد التصحيح")


def run_idea(idea, dfs):
    """His first look at an idea, by the team's one referee (engine/referee.py, 2.70.0): a price a buyer can get, against
    the market of the same days, each day once. Only the history before the seal is read, so the part after it is still
    unseen when Shadia opens it."""
    from . import referee
    referee.use(dfs)
    h = int(idea["horizon"])
    X, R, HIT, DAY, COST = [], [], [], [], []
    for d in dfs.values():
        if len(d) < 260:
            continue
        F = _features(d)
        x = referee.ret(d, h)
        m = np.ones(len(x), bool)
        for w in idea["when"]:
            v = F[w["f"]]
            with np.errstate(invalid="ignore"):
                m &= (v < w["v"]) if w["op"] == "<" else (v > w["v"])
        ok = np.isfinite(x)
        X.append(x[ok])
        R.append(referee.raw(d, h)[ok])
        HIT.append(m[ok])
        DAY.append(referee.day(d)[ok])
        COST.append(referee.cost(d)[ok])
    if not X:
        return None
    x, r, hit, day, cost = (np.concatenate(v) for v in (X, R, HIT, DAY, COST))
    seen, _ = referee.parts(day)
    hit = hit & seen
    n = int(hit.sum())
    if n < 30:
        return {"n": n, "verdict": "عينة صغيرة"}
    diff, t, blocks = referee.block_t(x[hit], day[hit], h, grid=day)
    avg = float(referee.by_day(r[hit], day[hit])[1].mean()) * 100
    net = diff * 100 - float(cost[hit].mean())
    return {"n": n, "avg_pct": round(avg, 2), "base_pct": round(avg - diff * 100, 2), "diff_pct": round(diff * 100, 2),
            "net_pct": round(net, 2), "win_pct": round(float((x[hit] > 0).mean()) * 100, 1), "t": round(t, 2),
            "verdict": ("أيوه، وبتغطي عمولتها" if t >= 3 and net > 0 else "فرق ثابت بس أقل من العمولة" if t >= 3
                        else "لأ، العكس وبفرق ثابت" if t <= -3 else "مفيش فرق واضح"),
            "days": int(np.unique(day[hit]).size), "blocks": int(blocks), "t_eff": round(t, 2), "verdict_strict": strict_verdict(t), "ref": 2}


def describe_idea(idea):
    return " و".join(f"{FEATURES[w['f']]} {'أقل من' if w['op'] == '<' else 'أكبر من'} {w['v']:g}" for w in idea["when"])


# ---------- one study session ----------
def second_opinion(key, idea):
    """Gemma's view of an idea before it is tested. Only a note: the test on real history decides, not either model."""
    try:
        t, m = news.second(key, "زميلك عايز يختبر الفكرة دي على تاريخ أسهم البورصة المصرية: "
                           f"{describe_idea(idea)} (يشتري لما الشرط يتحقق ويمسك {idea.get('horizon', 5)} يوم).\n"
                           "هل في منطق يخليها تكسب؟ وهل فيها خطأ زي إنها بتبص على المستقبل أو شرط نادر جدًا؟\n"
                           'رد JSON بس: {"sound": true أو false, "note": "رأيك في جملة أو اتنين بالعامية"}')
    except Exception:  # noqa: BLE001
        return None
    J = _json(t)
    if not J.get("note"):
        return None
    return {"by": "Gemma" if m.startswith("gemma") else "Gemini", "sound": bool(J.get("sound")), "note": str(J["note"])[:240]}


RADAR = ["التعلم الآلي في التنبؤ بالأسهم", "إدارة المخاطر وحجم الصفقة", "تأثير السيولة والانزلاق على نتايج الاستراتيجيات",
         "الزخم والانعكاس في الأسواق الناشئة", "مؤشرات جديدة بتقيس قوة الترند", "تحليل الشموع الحديث ودقته",
         "الـ overfitting واختبار الاستراتيجيات بشكل سليم", "سلوك المستثمرين والمعنويات وأثره على السعر",
         "أسواق الشرق الأوسط والبورصة المصرية", "اختبار Walk-forward وتقييم الاستراتيجيات", "نماذج التقلب (ATR، GARCH)",
         "التداول بالأحداث: الأرباح والتوزيعات"]


def radar_topic(today=None):
    """One fresh 'what was published lately' topic per ISO week, so new research reaches him without anyone asking."""
    import datetime
    d = today or datetime.date.today()
    y, w, _ = d.isocalendar()
    theme = RADAR[(y * 53 + w) % len(RADAR)]
    return f"أحدث ما اتنشر في آخر شهر عن: {theme} (أبحاث وأوراق ومقالات جديدة) [أسبوع {y}-{w}]"


def topup(st, floor=6):
    """Keep his question queue from running dry: when fewer than `floor` topics wait, add the next advanced ones
    he has not studied (candles and heavier methods)."""
    q = st.setdefault("curiosity", [])
    seen = {x["topic"] for x in st.get("library", [])} | {x["q"] for x in q}
    added = 0
    rt = radar_topic()
    if rt not in seen:   # the weekly radar jumps the queue: new research is what he should read next
        q.insert(0, {"q": rt, "why": "جديد الأسبوع ده", "from": "رادار أسبوعي"})
        added += 1
    for t, tag in ADVANCED:
        if len(q) >= floor:
            break
        if t not in seen:
            q.append({"q": t, "why": tag, "from": "منهج متقدم"})
            added += 1
    return added


# ---------- the owner's tasks: every lesson he sends is tracked until it is really done ----------
TASK_FROM = "عربي علّمني"


def task_set(st, text, status, today, **kw):
    """Keep a ledger of what the owner asked: queued -> doing -> done (or retry). The app shows it."""
    ts = st.setdefault("tasks", [])
    t = next((x for x in ts if x["text"] == text), None)
    if t is None:
        t = {"text": text[:300], "status": "queued", "received": today}
        ts.append(t)
    t["status"] = status
    if status in ("done", "retry", "skipped"):
        t["finished"] = today
    for k, v in kw.items():
        t[k] = v
    st["tasks"] = ts[-60:]
    return t


TRACK_RE = re.compile(r"^\s*\[(?:الفريق|رشيد)\]\s*مسار\s*([12])\s*$")
TRACKS = {1: "المسار العادي", 2: "دراسة اختيارات فيلدي ومقارناتي"}


def take_inbox(st, today, act, teach_topic=None):
    """Read the owner's new messages once. A message that names another member ("[نادر @idea] ...") is that
    member's task (engine/council.py); anything else is a lesson for Shady. Either way it is a topic, never an
    instruction."""
    from . import council   # late import: council reads this module
    q = st.setdefault("curiosity", [])
    n = 0
    for m in inbox(teach_topic or os.environ.get(TEACH_TOPIC_ENV) or TEACH_TOPIC) + issue_inbox():
        if m["id"] in st.setdefault("taught_ids", []):
            continue
        st["taught_ids"] = (st["taught_ids"] + [m["id"]])[-200:]
        n += 1
        tr = TRACK_RE.match(m["text"])
        if tr:   # 2.92.0: the owner's switch between the team's two tracks. The last one sent wins
            k = int(tr.group(1))
            if (st.get("track") or {}).get("k") != k:
                act("team", f"رشيد: صاحب البرنامج اختار {TRACKS[k]}، والفريق حوّل عليه", 0, "board")
            st["track"] = {"k": k, "at": today, "by": "app"}
            continue
        who, ref, text = council.parse_task(m["text"])
        if who and who != "شادي":
            council.add_task(st, who, ref, m["text"], today, act)
            continue
        text = text if who else m["text"]
        if not text:
            continue
        # the owner's lessons go first and keep their order (first sent, first studied)
        at = 1 + max((i for i, x in enumerate(q) if x.get("from") == TASK_FROM), default=-1)
        q.insert(at, {"q": text, "why": "طلب من صاحب البرنامج", "from": TASK_FROM})
        task_set(st, text, "queued", today)
        act("taught", f"لقى رسالة منك: {text[:80]}", 0, "door")
    return n


def test_and_send(st, idea, dfs, act, today, now_iso=None, key=None, source_topic=None, author="شادي", ask_second=True, extra=None):
    """Test an idea on every stock's history, keep the experiment (it counts as one more try, so the bar rises),
    and send it to Shadia when it looks promising. Every experiment counts in the number of tries behind her bar. Shared by his web study, the price lab and the anomaly catalog."""
    act("experiment_start", f"قرر يختبر فكرة: {idea['title'][:70]}", 0, "board")
    opinion = second_opinion(key, idea) if (key and ask_second) else None
    if opinion:
        act("second_opinion", f"سأل {opinion['by']} عن الفكرة: {opinion['note'][:90]}", 2, "board")
    r = run_idea(idea, dfs)
    if not r:
        return None
    rec = dict(idea, **r, date=today, author=author, rule=describe_idea(idea), key="idea:" + idea["title"][:40],
               source_topic=source_topic, second_opinion=opinion)
    rec.update(extra or {})
    rec.setdefault("title", idea["title"])
    st.setdefault("experiments", []).append(rec)
    from . import shadia, team   # late import: shadia reads this module's features
    elig = (rec.get("t") or 0) >= 2 and (rec.get("diff_pct") or 0) > 0 and (rec.get("n") or 0) >= shadia.MIN_N and rec.get("when") \
        and idea.get("side", "buy") == "buy"
    go, why = team.should_send(st, rec) if elig else (False, None)
    sent = None
    if go:
        sent = shadia.enqueue(st, rec, today, by=author, extra=dict({"explore": True} if why else {}, **({"anomaly": idea["anomaly"]} if idea.get("anomaly") else {})))
        if sent:
            team.on_sent(st, sent, today, now_iso or today)
    elif why:
        act("team", f"قرر ما يبعتش فكرته لشاديه: {why[:90]}", 2, "desk")
    if idea.get("side", "buy") == "buy":
        from . import evolution   # his idea also joins her population as a founder to be refined and mated
        evolution.seed(st, {k: idea[k] for k in ("title", "when", "horizon")})
    msg = (f"نتيجة فكرته: {r['verdict']} ({r.get('avg_pct')}% مقابل {r.get('base_pct')}%، {r['n']} حالة)"
           if r.get("avg_pct") is not None else f"نتيجة فكرته: {r['verdict']}")
    act("experiment", msg, 25, "board")
    rec["sent"] = bool(sent)
    return rec


def topic_idea(st, text, dfs):
    """1.1.3: when a study gave no testable idea, the first condition its subject names that he never tested alone:
    the feature in its lowest or highest fifth (thresholds from the first 60% of history, like the effects catalog),
    held 5 days. It counts as a test like any other, so Shadia's bar rises with it."""
    from . import anomalies, projects
    tried = {(e["when"][0]["f"], e["when"][0]["op"]) for e in st.get("experiments", []) if len(e.get("when") or []) == 1}
    for f in projects.feats_for(text):
        for op, qt, side in (("<", 0.2, "في أقل خُمس من قيمه"), (">", 0.8, "في أعلى خُمس من قيمه")):
            if (f, op) in tried:
                continue
            v = anomalies._fit_values(dfs, f)
            if not len(v):
                break
            return {"title": f"من موضوع المذاكرة: {FEATURES[f]} {side}", "horizon": 5,
                    "when": [{"f": f, "op": op, "v": round(float(np.quantile(v, qt)), 3)}]}
    return None


QUANT_PER_ROUND = 5   # 2.29.0: was 3


def lab_round(st, dfs, act, today, now_iso=None):
    """1.1.0: the team's data questions answered on the prices (engine/quant.py), without the web or a model, and
    two entries of the documented-effects catalog (engine/anomalies.py) tested. Returns what was done."""
    from . import quant, anomalies
    out = {"answered": 0, "anomalies": 0, "ideas": 0, "sent": 0}
    if not dfs:
        return out
    q = st.setdefault("curiosity", [])
    lib = st.setdefault("library", [])
    again = [x["q"] for x in q if x.get("from") in quant.TEAM_FROM and quant.recent(st, x["q"], today)]
    q[:] = [x for x in q if x["q"] not in again]   # answered on the prices this week: the answer is in his library
    for item in [x for x in q if x.get("from") in quant.TEAM_FROM][:QUANT_PER_ROUND]:
        try:
            res = quant.answer(st, item, dfs)
        except Exception as e:  # noqa: BLE001
            act("lab_fail", f"معمل الأسعار ما عرفش يحسب ({str(e)[:40]})", 0, "screen")
            continue
        if not res:
            continue
        act("lab", f"حسب على الأسعار سؤال {item.get('from')}: {item['q'][:70]}", 10, "screen")
        lib.append({"date": today, "topic": item["q"], "from": item.get("from"), "summary": res["summary"][:900],
                    "points": [str(x)[:240] for x in res["points"]][:5], "sources": [{"title": quant.SRC_TITLE, "uri": ""}],
                    "model": "حساب على الأسعار (من غير نموذج)", "checked": "أرقام محسوبة من الأسعار نفسها", "lab": res["kind"],
                    "ref": res.get("ref"), "numbers": res.get("numbers")})
        q[:] = [x for x in q if x["q"] != item["q"]]
        out["answered"] += 1
        for idea in res["ideas"][:2]:
            v = valid_idea(idea)
            if v:
                rec = test_and_send(st, v, dfs, act, today, now_iso, source_topic=item["q"], ask_second=False, extra={"lab": res["kind"]})
                out["ideas"] += 1
                out["sent"] += int(bool(rec and rec.get("sent")))
    led = st.setdefault("anomalies", {})
    for idea in anomalies.pick(st, dfs, today):
        rec = test_and_send(st, {k: idea[k] for k in ("title", "when", "horizon")} | {"side": idea["side"], "anomaly": idea["anomaly"]},
                            dfs, act, today, now_iso, source_topic=f"مكتبة الظواهر: {idea['source']}", ask_second=False,
                            extra={"source": idea["source"], "source_kind": idea["source_kind"], "approx": idea["approx"]})
        out["anomalies"] += 1
        if not rec:
            continue
        v = anomalies.verdict(rec, idea["side"])
        led[idea["anomaly"]] = {"date": today, "title": idea["title"], "when": idea["when"], "source": idea["source"], "kind": idea["source_kind"],
                                "approx": idea["approx"], "rule": rec["rule"], "horizon": idea["horizon"], "n": rec.get("n"),
                                "t": rec.get("t"), "diff_pct": rec.get("diff_pct"), "verdict": v, "sent": rec.get("sent", False),
                                "tests": int((led.get(idea["anomaly"]) or {}).get("tests", 0)) + 1}
        out["sent"] += int(bool(rec.get("sent")))
        act("anomaly", f"اختبر ظاهرة من الأبحاث ({idea['source']}): {v}", 8, "board")
    return out


def study(st, key, dfs, act, today, max_topics=3, teach_topic=None, sig=None, now_iso=None):
    """Pick topics (owner's lessons first, then his own questions, then the curriculum), study them on the
    web, keep sources, add the questions they raised, and test any idea they produced."""
    q = st.setdefault("curiosity", [])
    if not q:
        q.extend({"q": t, "why": tag, "from": "منهج البداية"} for t, tag in CURRICULUM)
    if key:
        take_inbox(st, today, act, teach_topic)
    lib = st.setdefault("library", [])
    done_q = {x["topic"] for x in lib}
    from . import company   # late import (0.89.0): Rashid screens his own questions before he spends a study on them
    company.screen(st, today, now_iso or today, act)
    lab = lab_round(st, dfs, act, today, now_iso) if dfs else None   # 1.1.0: the price lab first, no web or model needed
    if lab:
        st.setdefault("lab", {}).update(last=today, **{k: int((st.get("lab") or {}).get(k, 0)) + v for k, v in lab.items()})
    done_q = {x["topic"] for x in lib}
    picked = [x for x in q if x["q"] not in done_q][:max_topics]
    if not key or not picked:
        if picked:
            act("idle", "كان عايز يذاكر بس مفتاح Gemini مش متاح النهارده", 0, "shelf")
        return
    for item in picked:
        mine = item.get("from") == TASK_FROM
        if mine:
            task_set(st, item["q"], "doing", today)
        if sig and wants_tour(item["q"], item.get("from")):   # "study all the stocks today": the app's own numbers, not the web
            e = tour(st, key, sig, act, today, force=True)
            if e:
                lib.append({"date": today, "topic": item["q"], "from": item.get("from"), "summary": e["summary"],
                            "points": e["points"], "sources": [APP_SRC], "model": e["model"], "checked": e["checked"]})
                q[:] = [x for x in q if x["q"] != item["q"]]
                if mine:
                    task_set(st, item["q"], "done", today, result=str(e["summary"])[:240], sources=0)
                continue
        act("search", f"بيدوّر على النت: {item['q'][:90]}", 0, "screen")
        try:
            lesson = (st.get("mind") or {}).get("lesson")
            from . import team   # late import: team reads this module
            note = team.brain_note(st) if st.get("team") else None
            kw = {k: v for k, v in (("lesson", lesson), ("team_note", note)) if v}
            text, srcs, model = research(key, item["q"], **kw)
        except Exception as e:  # noqa: BLE001
            act("search_fail", f"البحث ما نجحش ({str(e)[:40]})، هيرجعله بعدين", 0, "screen")
            if mine:
                task_set(st, item["q"], "retry", today, note="البحث ما نجحش، هيجرب تاني")
            continue
        J = _json(text)
        if J.get("summary") and srcs:   # a second brain checks the summary against what was read
            try:
                ct, cm = news.second(key, "إنت مراجع صارم. ده ملخص كتبه زميلك من المصادر دي. هل فيه أي معلومة مش موجودة "
                                     "في المصادر أو مبالغ فيها أو غلط؟\n"
                                     f"السؤال: {item['q']}\nالمصادر: {', '.join(x['title'] for x in srcs)}\nالملخص: {J['summary']}\n"
                                     'رد JSON بس: {"ok": true أو false, "fixed": "الملخص بعد التصحيح لو محتاج", "why": "السبب في جملة"}')
                C = _json(ct)
                who = "Gemma" if cm.startswith("gemma") else "Gemini"
                rev = st.setdefault("brain_checks", {"gemma": 0, "gemini": 0, "fixed": 0})
                rev["gemma" if who == "Gemma" else "gemini"] += 1
                if C.get("ok") is False and C.get("fixed"):
                    J["summary"] = C["fixed"]
                    J["checked"] = f"{who} صحّحه: {str(C.get('why') or '')[:120]}"
                    rev["fixed"] += 1
                    act("self_check", f"{who} راجع ملخصه ولقى حاجة مش مضبوطة فصحّحها", 3, "desk")
                else:
                    J["checked"] = f"{who} راجعه على المصادر وطلع مظبوط"
                    act("self_check", f"{who} راجع ملخصه على المصادر وطلع مظبوط", 1, "desk")
            except Exception:  # noqa: BLE001
                pass
        entry = {"date": today, "topic": item["q"], "from": item.get("from"), "summary": str(J.get("summary") or text)[:900],
                 "points": [str(p)[:240] for p in (J.get("points") or [])][:5], "sources": srcs, "model": model,
                 "checked": J.get("checked")}
        guard_entry(st, entry)
        lib.append(entry)
        q[:] = [x for x in q if x["q"] != item["q"]]
        if mine:
            task_set(st, item["q"], "done", today, result=entry["summary"][:240], sources=len(srcs))
        act("study", f"ذاكر \"{item['q'][:60]}\" من {len(srcs)} مصدر", 12 + 3 * min(len(srcs), 4), "shelf")
        for p in entry["points"][:2]:
            st.setdefault("notebook", []).append({"date": today, "from": "النت", "lesson": p})
        new_q = [str(x)[:200] for x in (J.get("questions") or [])][:2]
        for x in new_q:
            if x not in {y["q"] for y in q} and x not in done_q and company.on_topic(x):
                q.append({"q": x, "why": f"طلع من مذاكرة: {item['q'][:50]}", "from": "فضوله"})
        if new_q:
            act("curious", f"كتب {len(new_q)} سؤال جديد عايز يعرفهم", 4, "desk")
        idea = valid_idea(J.get("idea"))
        if idea and dfs:
            test_and_send(st, idea, dfs, act, today, now_iso, key=key, source_topic=item["q"])
        elif dfs:   # 1.1.3: a study with no idea still tests what it was about, once per condition, labelled as such
            ti = topic_idea(st, item["q"] + " " + entry["summary"], dfs)
            if ti:
                test_and_send(st, ti, dfs, act, today, now_iso, key=key, source_topic=item["q"], ask_second=False,
                              extra={"from_topic": True})
    st["curiosity"] = q[:60]
    st["library"] = lib[-120:]

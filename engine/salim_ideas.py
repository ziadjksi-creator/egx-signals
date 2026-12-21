"""أفكار سليم (1.1.0): at least DAILY_TARGET real ideas a day, then he rests REST_HOURS.

The owner asked (12 Dec 2026): "عايز سليم يطلع ما لا يقل عن 10 أفكار يوميًا قبل ما يريح 5 ساعات". Up to 1.0.2
Salim made at most one idea a day, from one web study (and that study came from a Wikipedia page about iOS).

Every idea here has evidence a reader can check, from one of three places:
* قياس: a number measured from the page's own code (docs/index.html) against a published standard (Apple HIG,
  Material, WCAG) or a common engineering practice, each named. A measurement only makes an idea when it crosses
  the standard's line, so a page that already does it right gets no idea about it.
* بيانات: work the team does that the page never shows (a key in employee.json the page never reads).
* بحث: his web study (engine/designer.py), up to 3 ideas a study, only from Gemini's own search with its sources,
  never from the open-source fallback, and only the ideas he marks as fitting this app.

No idea is invented to fill the count: when the real ones run out he keeps studying and says how many he has. An
idea that repeats one shown in the last REPEAT_DAYS days, or one the owner refused, is skipped, and so is one about
a check that already has an open proposal. Ideas are proposals for the owner: Salim never changes the page's code.
"""
import datetime as dt
import re

DAILY_TARGET = 20   # 2.32.0: was 10
REST_HOURS = 0          # 2.29.0 (the owner: "يطورو اكتر ومع نفسهم بدون قيود"): no rest after the day's target
REPEAT_DAYS = 14
PER_ROUND = 6           # measured ideas a round, so a day's ideas come with his work and not all at 10 am
STUDIES_WHILE_SHORT = 8

STD = {"material_shape": "Material 3: سُلّم استدارة (shape scale) من 5 مستويات",
       "grid8": "Material وApple: مسافات على شبكة 4/8 نقط",
       "color_roles": "Material 3: أدوار ألوان ثابتة (color roles) بدل ألوان متفرقة",
       "motion": "Material 3: مدد حركة ثابتة (قصيرة 100-200ms، متوسطة 250-400ms)",
       "wcag412": "WCAG 2.2 4.1.2: كل زرار ليه اسم مقروء",
       "wcag111": "WCAG 2.2 1.1.1: الإيموجي الزينة يتخبّى عن قارئ الشاشة",
       "wcag413": "WCAG 2.2 4.1.3: الأرقام اللي بتتحدث لوحدها تتعلن لقارئ الشاشة",
       "apple_contrast": "Apple HIG: احترام إعداد «زيادة التباين»",
       "tabular": "Apple HIG (SF Pro): أرقام بعرض ثابت في الجداول والأسعار",
       "inputmode": "WHATWG HTML: inputmode=\"decimal\" يفتح كيبورد الأرقام المناسب على الموبايل",
       "zindex": "ممارسة هندسة واجهات: طبقات z-index من سُلّم ثابت",
       "important": "ممارسة هندسة واجهات: !important قليل عشان الإعدادات متتعارضش",
       "inline": "ممارسة هندسة واجهات: الأنماط المتكررة تبقى classes",
       "aria_expanded": "WAI-ARIA: الأقسام اللي بتتفتح وتتقفل تقول حالتها",
       "content_vis": "web.dev: content-visibility للأقسام الطويلة اللي برا الشاشة",
       "text_wrap": "CSS Text 4: text-wrap: balance للعناوين"}


def count_ar(n):
    """"3 أفكار" / "11 فكرة" / "فكرة واحدة"."""
    return "فكرة واحدة" if n == 1 else "فكرتين" if n == 2 else f"{n} أفكار" if 3 <= n <= 10 else f"{n} فكرة"


def _n(pat, html):
    return len(re.findall(pat, html))


def measure(html):
    """Measured ideas from the page's code. Each: {sig, title, evidence, src, kind}."""
    out = []

    def add(sig, title, evidence, src):
        out.append({"sig": sig, "title": title, "evidence": evidence, "src": STD[src], "kind": "قياس"})

    rad = sorted(set(x.strip() for x in re.findall(r"border-radius:\s*([^;\"}]+)", html)))
    if len(rad) > 8:
        add("radius", f"نوحّد استدارة الكروت والزراير في 4-5 قيم ثابتة بدل {len(rad)} قيمة",
            f"الصفحة فيها {len(rad)} قيمة استدارة مختلفة (منها {', '.join(rad[:6])})", "material_shape")
    sp = re.findall(r"(?:padding|margin|gap)(?:-[a-z-]+)?:\s*([^;\"}]+)", html)
    px = [int(x) for v in sp for x in re.findall(r"(\d+)px", v)]
    off = sum(1 for x in px if x % 4)
    if px and off / len(px) > 0.20:
        add("grid8", "نخلي المسافات (padding وmargin وgap) مضاعفات 4px عشان الصفحة تبان مرتبة",
            f"{round(100 * off / len(px))}% من {len(px)} مسافة مش على شبكة الـ 4px ({len(set(px))} قيمة مختلفة)", "grid8")
    cols = set(c.lower() for c in re.findall(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b", html))
    if len(cols) > 40:
        add("colors", f"نجمع الألوان في متغيرات ليها أدوار (أساسي، ثانوي، نجاح، خطر…) بدل {len(cols)} لون مكتوب بإيده",
            f"الصفحة فيها {len(cols)} لون hex مختلف", "color_roles")
    durs = set(re.findall(r"(\d*\.?\d+m?s)\b", " ".join(re.findall(r"(?:transition|animation)[^;\"}]*", html))))
    if len(durs) > 8:
        add("motion_tokens", f"نوحّد مدد الحركة في 3 قيم (سريع، عادي، بطيء) بدل {len(durs)} مدة",
            f"الحركات في الصفحة ليها {len(durs)} مدة مختلفة", "motion")
    btn = re.findall(r"<button([^>]*)>([^<]{0,6})</button>", html)
    bare = sum(1 for a, t in btn if "aria-label" not in a and "title=" not in a and len(t.strip()) <= 3)
    if bare:
        add("btn_names", f"نضيف اسم (aria-label) لـ {bare} زرار عليهم أيقونة بس", f"{bare} زرار من غير كلام ولا اسم لقارئ الشاشة", "wcag412")
    h2 = _n(r"<h2>", html)
    emo = _n(r"<h2>[^\w<\s]{1,3}", html)
    if h2 and emo / h2 > 0.5 and _n(r"aria-hidden", html) < emo:
        add("emoji_hidden", "نحط إيموجي العناوين في span عليه aria-hidden عشان قارئ الشاشة ميقراش اسم الإيموجي قبل كل عنوان",
            f"{emo} عنوان من {h2} بيبدأ بإيموجي، وaria-hidden موجود {_n(r'aria-hidden', html)} مرة بس", "wcag111")
    if _n(r"setTimeout|setInterval", html) > 5 and _n(r"aria-live", html) <= 1:
        add("aria_live", "نعلن تحديث الأسعار والحالة لقارئ الشاشة (aria-live) في الأماكن اللي بتتحدث لوحدها",
            f"الصفحة بتحدّث نفسها ({_n(r'setTimeout|setInterval', html)} مؤقت) وaria-live موجود {_n(r'aria-live', html)} مرة", "wcag413")
    if "prefers-contrast" not in html:
        add("more_contrast", "لما الموبايل يكون مفعّل «زيادة التباين» نقوّي لون النص الثانوي والحدود",
            "مفيش أي قاعدة prefers-contrast في الصفحة", "apple_contrast")
    if _n(r"tabular-nums", html) < 5:
        add("tabular", "نخلي أرقام الأسعار والنسب بعرض ثابت (tabular-nums) عشان الأعمدة متتهزش لما الرقم يتغير",
            f"tabular-nums مستخدم {_n(r'tabular-nums', html)} مرة بس في صفحة كلها أرقام", "tabular")
    nums = _n(r'type="number"', html)
    if nums and _n(r"inputmode=", html) < nums:
        add("inputmode", "نضيف inputmode=\"decimal\" لخانات المبالغ والأسعار عشان الكيبورد الصح يفتح على طول",
            f"{nums} خانة أرقام وinputmode موجود {_n(r'inputmode=', html)} مرة", "inputmode")
    z = set(re.findall(r"z-index:\s*([^;\"}]+)", html))
    if len(z) > 8:
        add("zindex", f"نعمل سُلّم طبقات (z-index) من 5 مستويات بدل {len(z)} قيمة", f"{len(z)} قيمة z-index مختلفة، أكبرها {max(z, key=lambda v: float(v) if v.strip().lstrip('-').isdigit() else 0)}", "zindex")
    imp = html.count("!important")
    if imp > 10:
        add("important", f"نقلل !important ({imp} مرة) عشان إعدادات العرض متتعارضش مع بعض", f"!important مكتوب {imp} مرة", "important")
    inl = _n(r'style="', html)
    if inl > 200:
        top = {}
        for s in re.findall(r'style="([^"]{8,60})"', html):
            top[s] = top.get(s, 0) + 1
        rep = sorted(top.items(), key=lambda x: -x[1])[:1]
        add("inline", f"نحوّل الأنماط المكتوبة جوه العناصر ({inl}) لـ classes، وأولها «{rep[0][0][:40]}» المتكرر {rep[0][1]} مرة" if rep else
            f"نحوّل الأنماط المكتوبة جوه العناصر ({inl}) لـ classes", f"{inl} style مكتوب جوه العناصر", "inline")
    det = _n(r"<details", html)
    if det > 5 and "aria-expanded" not in html and _n(r"data-open|\.open\b", html):
        add("expanded", "الأقسام اللي بتتفتح بزرار تقول لقارئ الشاشة هي مفتوحة ولا مقفولة (aria-expanded)",
            f"aria-expanded مش موجود خالص و{det} قسم details", "aria_expanded")
    if len(html) > 250_000 and "content-visibility" not in html:
        add("content_visibility", "نخلي الأقسام الطويلة اللي برا الشاشة متترسمش غير لما توصلها (content-visibility: auto) عشان التمرير يبقى أنعم",
            f"الصفحة {round(len(html) / 1024)} كيلوبايت ومفيش content-visibility", "content_vis")
    if h2 > 20 and "text-wrap" not in html:
        add("text_wrap", "نوزّن سطور العناوين الطويلة (text-wrap: balance) عشان متتقسمش كلمة لوحدها في سطر",
            f"{h2} عنوان ومفيش text-wrap", "text_wrap")
    return out


DATA_KEYS = {"anomalies": "نتايج مكتبة الظواهر اللي شادي بيختبرها من الأبحاث (اتأكدت في بورصتنا ولا لأ)",
             "lab": "إجابات معمل الأسعار لأسئلة نادر ورشيد (أرقام محسوبة من غير نموذج)",
             "whatif": "صفقات «لو دخلت» اللي شادي بيتابعها على الورق",
             "notebook": "كراسة دروس شادي"}


def data_gaps(st, html):
    """The team's work the page never shows: a key of employee.json with content that the page never reads."""
    out = []
    for k, ar in DATA_KEYS.items():
        v = st.get(k)
        if v and not re.search(r"\." + re.escape(k) + r"\b|\['" + re.escape(k) + r"'\]", html):
            n = len(v) if isinstance(v, (list, dict)) else 1
            out.append({"sig": "data:" + k, "title": f"نعرض في البيت {ar}", "evidence": f"الفريق عنده {n} عنصر في «{k}» والصفحة مبتقراهوش",
                        "src": "بيانات الفريق نفسها (employee.json)", "kind": "بيانات"})
    return out


GITHUB = [   # 1.3.0: what similar open projects show their users that our page doesn't (the idea, not the code)
    {"sig": "gh:ic_chart", "repo": "quantopian/alphalens", "absent": r"IC بالشهر|icChart",
     "title": "نرسم لكل عامل في معمل العوامل خط الـ IC شهر بشهر، عشان نشوف إمتى اشتغل وإمتى وقف",
     "evidence": "alphalens بيعرض لكل عامل رسم الـ IC على الزمن وتوزيعه، وإحنا بنعرض رقم واحد بس"},
    {"sig": "gh:quantile_bars", "repo": "quantopian/alphalens", "absent": r"أعمدة الأخماس|quintileBars",
     "title": "نعرض مكسب كل خُمس من الأسهم حسب العامل (من الأضعف للأقوى) كأعمدة",
     "evidence": "alphalens بيرسم متوسط العائد لكل شريحة، وده بيبيّن لو الأثر متدرج ولا في الطرف بس"},
    {"sig": "gh:agents_table", "repo": "virattt/ai-hedge-fund", "absent": r"رأي كل عضو|agentsTable",
     "title": "جدول لكل سهم فيه رأي كل عضو في الفريق جنب بعض (مين شايفه كويس ومين لأ وليه في سطر)",
     "evidence": "ai-hedge-fund بيعرض إشارة كل وكيل وسببه لكل سهم في جدول واحد"},
    {"sig": "gh:debate", "repo": "TauricResearch/TradingAgents", "absent": r"المتفائل والمتشائم|bullBear",
     "title": "نعرض نقاش متفائل ضد متشائم قبل أي فكرة تتقدم للقواعد",
     "evidence": "TradingAgents بيعرض نقاش الباحث المتفائل والمتشائم قبل قرار المدير"},
    {"sig": "gh:heatmap", "repo": "polakowo/vectorbt", "absent": r"خريطة حرارية|heatmap",
     "title": "خريطة حرارية لنتيجة الفكرة لما رقم الشرط ومدة الإمساك يتغيروا",
     "evidence": "vectorbt بيرسم شبكة نتايج لكل تركيبة أرقام، فتبان لو الفكرة ثابتة ولا نقطة محظوظة"},
    {"sig": "gh:underwater", "repo": "quantopian/pyfolio", "absent": r"تحت الماية|underwater",
     "title": "رسم «تحت الماية» للمحفظة: قد إيه نازلين من أعلى نقطة وكام يوم لحد ما نرجع",
     "evidence": "pyfolio بيعرض رسم الهبوط من القمة ومدته، وده أوضح من رقم أقصى هبوط لوحده"},
    {"sig": "gh:leaderboard", "repo": "microsoft/qlib", "absent": r"لوحة ترتيب العوامل|leaderboard",
     "title": "لوحة ترتيب للعوامل والمعادلات بالـ IC والثبات، الأحسن فوق",
     "evidence": "qlib بيعرض مقارنة النماذج والعوامل بمقاييس IC وICIR في جدول واحد"},
]


def github_ideas(html):
    """Ideas from what similar GitHub projects show, only when the page doesn't already have it."""
    return [{"sig": g["sig"], "title": g["title"], "evidence": g["evidence"], "src": f"مشروع مفتوح على GitHub: {g['repo']}",
             "kind": "مشاريع مشابهة"} for g in GITHUB if not re.search(g["absent"], html)]


THEMES = {"type_scale": r"خط|خطوط|typograph|type scale|font", "small_text": r"خط صغير|أصغر خط", "tabs": r"تبويب|tab",
          "tap": r"لمس|زرار|زراير|touch", "contrast_muted": r"تباين|contrast", "contrast_text": r"تباين|contrast",
          "motion": r"حركة|أنيميشن|animation", "rtl": r"يمين|rtl|منطقي", "weight": r"حجم الصفحة|تحميل|سرعة"}


def _words(t):
    return set(w for w in re.findall(r"[\w]+", str(t).lower()) if len(w) > 2)


def similar(a, b):
    A, B = _words(a), _words(b)
    return bool(A and B) and len(A & B) / len(A | B) >= 0.5


def _recent(x, today, days):
    try:
        return (dt.date.fromisoformat(today) - dt.date.fromisoformat(x.get("date", ""))).days < days
    except (ValueError, TypeError):
        return False


def fresh(d, idea, today):
    """Not a repeat: not refused ever, not shown in REPEAT_DAYS, not a similar title, not a theme with an open proposal."""
    for x in d.get("ideas", []):
        if (x.get("sig") and x.get("sig") == idea.get("sig")) or similar(x["title"], idea["title"]):
            if x.get("status") == "اترفض" or _recent(x, today, REPEAT_DAYS):
                return False
    open_checks = {p["check"] for p in d.get("proposals", []) if p["status"] in ("معروض عليك", "اتوافق عليه", "مأجّل", "في طابور الكود")}
    for p in d.get("proposals", []):
        if p["status"] in ("معروض عليك", "اتوافق عليه", "مأجّل", "في طابور الكود") and similar(p["title"], idea["title"]):
            return False
    for ck in open_checks:
        pat = THEMES.get(ck)
        if pat and idea.get("kind") == "بحث" and re.search(pat, idea["title"], re.I):
            return False
    return True


def _nav_tabs(html):
    m = re.search(r"<nav[^>]*>(.*?)</nav>", html, re.S)
    return len(re.findall(r"<button", m.group(1))) if m else 0


# 2.36.3: a research idea (from his web study) has no measurement behind it, so until now it waited in the code queue
# for ever, even when the page already did it (he asked for dir="rtl" on a page that has it since 0.1). Each rule:
# words in the idea's title -> what the page's own code must show for the idea to count as done.
PAGE_DOES = [
    (r'dir\s*=\s*"?rtl', lambda h: bool(re.search(r'<html[^>]*\bdir="rtl"', h))),
    (r"prefers-reduced-motion|تقليل الحركة", lambda h: "prefers-reduced-motion" in h),
    (r"aria-live", lambda h: "aria-live" in h),
    (r"tabular-nums|عرض ثابت", lambda h: "tabular-nums" in h),
    (r"inputmode", lambda h: "inputmode=" in h),
    (r"content-visibility", lambda h: "content-visibility" in h),
    (r"text-wrap", lambda h: re.search(r"text-wrap:\s*(balance|pretty)", h) is not None),
    (r"(any-)?pointer:\s*coarse", lambda h: re.search(r"pointer:\s*coarse", h) is not None),
    (r"تبويب.*(4|٤|أربع)|(4|٤|أربع).*تبويب", lambda h: 2 <= _nav_tabs(h) <= 5),
]


def page_does(title, html):
    """True when the page's code already does what a research idea asks (see PAGE_DOES)."""
    t = str(title or "")
    return any(re.search(k, t, re.I) and ok(html) for k, ok in PAGE_DOES)


def mark_solved(d, st, html, today):
    """1.2.0: an open idea whose measurement no longer fires (or whose GitHub feature or data key the page now has)
    is closed as done, so the list shows what was applied and only what is still waiting."""
    live = {x["sig"] for x in measure(html) + data_gaps(st, html) + github_ideas(html)}
    done = []
    for x in d.get("ideas", []):
        if x.get("status") not in ("معروض عليك", "في طابور الكود"):
            continue
        if (x.get("sig") and x["sig"] not in live and x.get("kind") != "بحث") or (x.get("kind") == "بحث" and page_does(x.get("title"), html)):
            x.update(status="اتنفذت", closed=today)
            done.append(x)
    return done


def today_count(d, today):
    return sum(1 for x in d.get("ideas", []) if x.get("date") == today) + \
        sum(1 for p in d.get("proposals", []) if p.get("date") == today)


def add(d, idea, today, now_iso):
    n = 1 + max((int(str(x["id"]).split(":")[-1]) for x in d.get("ideas", [])), default=0)
    x = dict(idea, id=f"i:{n}", date=today, t=now_iso, status="معروض عليك")
    d["ideas"] = (d.get("ideas", []) + [x])[-120:]
    return x


def _dt(x):
    try:
        v = dt.datetime.fromisoformat(str(x))
    except (ValueError, TypeError):
        return None
    return v if v.tzinfo else v.replace(tzinfo=dt.timezone.utc)


def resting(d, now_iso):
    r, n = _dt((d.get("day") or {}).get("rest_until")), _dt(now_iso)
    return bool(r and n and n < r)


def cairo_hm(iso):
    """HH:MM in Cairo time for a stored time (they are kept in UTC)."""
    from zoneinfo import ZoneInfo
    v = _dt(iso)
    return v.astimezone(ZoneInfo("Africa/Cairo")).strftime("%H:%M") if v else ""


def rest_if_done(d, today, now_iso):
    """Once today's ideas reach DAILY_TARGET (once a day), rest REST_HOURS. Returns the rest's end or None."""
    day = d.setdefault("day", {})
    if day.get("date") != today:
        day.clear()
        day["date"] = today
    if REST_HOURS <= 0 or day.get("rested") or today_count(d, today) < DAILY_TARGET or not now_iso:
        return None
    try:
        until = (dt.datetime.fromisoformat(str(now_iso)) + dt.timedelta(hours=REST_HOURS)).isoformat(timespec="seconds")
    except ValueError:
        return None
    day.update(rested=True, rest_until=until, rest_from=now_iso)
    return until

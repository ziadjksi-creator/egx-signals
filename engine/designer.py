"""سليم, the app designer (0.86.0; 1.2.0: studies the standards' own pages when web search is out, moves on from a failed topic, closes ideas the page now does). He works every round, day and night, on the app itself (docs/index.html).

What he does, all of it measured:
- He audits the page by the numbers against the published rules of Apple (Human Interface Guidelines), Samsung
  (One UI), Material and WCAG: touch target height, text contrast, the smallest text, how many font sizes, how many
  tabs, motion and the phone's "reduce motion" setting, right-to-left safety, page weight. No model, no guessing:
  the numbers come from the page's own CSS.
- He may change two small design settings himself, inside fixed limits, and only after he re-runs his audit with the
  new value and it comes out better with nothing else worse: the smallest height of buttons and tabs ("tap", 40-48px,
  off by default) and how much lighter the secondary text is ("mute", 0-30% toward the main text colour). At most one
  change a day, every change is logged with its reason and the numbers before and after, and the owner can undo the
  last one ("[سليم] رجّع"). The page reads them from docs/design.json and clamps them to the same limits again.
- Anything bigger (fewer tabs, a type scale, logical CSS properties, lighter page) is a proposal shown to the owner,
  never applied by him. The owner answers from the app ("[سليم @d:<id>] موافق" / "مش موافق"); an approved proposal
  waits for a code update, and the audit marks it solved only when the page itself passes.
- He studies design on the web: one Gemini search a day in Shady's working hours (two when the owner sent him a
  topic), with its sources, and says what of it applies to this app.

He never touches a trading rule, the account, money, or the page's code.
"""
import datetime as dt
import gzip
import json
import os
import re

SALIM = "سليم"
ROLE = "مصمم التطبيق"
TOK_BOUNDS = {"tap": (40, 48), "mute": (0.0, 0.30)}
TOK_DEFAULT = {"tap": 0, "mute": 0.0}          # tap 0 = off (the page's own sizes)
TAP_SELECTORS = (".btn", ".htab", ".ib", ".chip.ntc", ".vcd .seg button")   # the page gives these min-height: var(--tap)
TAP_MIN = 44            # Apple HIG 44pt (Material 48dp, One UI 48dp)
AA = 4.5                # WCAG AA for body text
SMALL_PX, TINY_PX = 12, 11
MAX_SIZES = 12
MAX_TABS = 5            # HIG: a tab bar shows up to five tabs on iPhone
MAX_PHYS_SHARE = 0.25
MAX_KB = 150           # what the phone downloads (gzip, as GitHub Pages serves it)
RESEARCH_PER_DAY = 4    # 2.29.0: was 1; Gemini searches a day for his own curriculum; the owner's topics may add one
OWNER_EXTRA = 1

CURRICULUM = [
    ("أقل مساحة لمس للزراير والتبويبات في Apple Human Interface Guidelines وSamsung One UI وMaterial Design", "tap"),
    ("نسبة التباين المطلوبة للنص الأساسي والثانوي في الوضع الغامق حسب WCAG وإرشادات Apple", "contrast_muted"),
    ("أنسب عدد تبويبات في شريط التنقل السفلي في iOS وOne UI، وإمتى نستخدم تبويبات فرعية جوه الصفحة", "tabs"),
    ("سُلّم أحجام الخطوط (type scale) في iOS وOne UI وأقل حجم خط مقروء على الموبايل", "type_scale"),
    ("الحركة في واجهات الموبايل: مدد الأنيميشن المريحة واحترام إعداد تقليل الحركة", "motion"),
    ("تصميم الواجهات العربية من اليمين للشمال (RTL) واستخدام الخصائص المنطقية في CSS", "rtl"),
    ("تصميم Samsung One UI للاستخدام بإيد واحدة: المحتوى فوق والتحكم تحت", None),
    ("سرعة تحميل تطبيقات الويب على الموبايل وحجم الصفحة المناسب", "weight"),
    ("الهزاز (haptics) وشاشات التحميل (skeleton) في تطبيقات Apple وSamsung", None),
    ("إزاي تطبيقات التداول الكبيرة بتعرض الأرقام والرسوم البيانية على شاشة الموبايل", None),
]

# 1.2.0: official pages per curriculum topic. Gemini's own web search runs out of quota most days, and the open-source
# fallback (Wikipedia) is general text, so he studies the standard's own page instead: fetched by us, summarised by
# the model, and those pages are the sources. Static pages only (W3C, web.dev); material.io is drawn by script, so it is not used.
OFFICIAL = {
    "tap": ["https://www.w3.org/WAI/WCAG22/Understanding/target-size-minimum.html", "https://web.dev/articles/accessible-tap-targets"],
    "contrast_muted": ["https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum.html"],
    "tabs": ["https://web.dev/learn/design/ui-patterns"],
    "type_scale": ["https://web.dev/learn/design/typography"],
    "motion": ["https://web.dev/articles/prefers-reduced-motion", "https://www.w3.org/WAI/WCAG22/Understanding/animation-from-interactions.html"],
    "rtl": ["https://web.dev/learn/css/logical-properties", "https://www.w3.org/International/questions/qa-html-dir"],
    "one_hand": ["https://web.dev/learn/design/ui-patterns", "https://web.dev/learn/design/interaction"],
    "weight": ["https://web.dev/articles/performance-budgets-101", "https://web.dev/articles/vitals"],
    "loading": ["https://web.dev/articles/optimize-cls", "https://web.dev/articles/lcp"],
    "numbers": ["https://web.dev/learn/design/typography", "https://www.w3.org/WAI/WCAG22/Understanding/non-text-contrast.html"],
}
TOPIC_ALT = [None, None, None, None, None, None, "one_hand", None, "loading", "numbers"]   # curriculum topics with no audit check
TOPIC_KEY = {q: (k or alt) for (q, k), alt in zip(CURRICULUM, TOPIC_ALT)}


def _page_text(html, n=3500):
    html = re.sub(r"(?is)<(script|style|nav|header|footer|svg)[^>]*>.*?</\1>", " ", html)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()[:n]


def official_study(key, q, tail):
    """(text, sources, model) from the topic's official pages, or None. One model call, no web search quota."""
    from . import shady_mind as sm
    urls = OFFICIAL.get(TOPIC_KEY.get(q) or "", [])
    got = []
    for u in urls:
        try:
            t = _page_text(sm._get(u, timeout=25).decode("utf-8", "ignore"))
        except Exception:  # noqa: BLE001
            continue
        if len(t) > 400:
            got.append((u, t))
    if not got:
        return None
    blocks = "\n\n".join(f"[{i + 1}] {u}\n{t}" for i, (u, t) in enumerate(got))
    text, m = sm.news._call(key, _persona() + "دي نصوص من الصفحات الرسمية للمعيار. اعتمد عليها بس، ولو مش كفاية قول كده:\n"
                         + blocks + "\n\n" + tail, search=False)
    return text, [{"title": re.sub(r"^https?://(www\.)?", "", u)[:90], "uri": u} for u, _ in got], f"{m} (صفحات رسمية)"


CHECK_AR = {"contrast_text": "تباين النص الأساسي", "contrast_muted": "تباين النص الثانوي", "tap": "مساحة اللمس",
            "small_text": "أصغر خط", "type_scale": "عدد أحجام الخطوط", "tabs": "عدد التبويبات", "motion": "تقليل الحركة",
            "rtl": "العربي من اليمين", "weight": "حجم الصفحة"}
SRC = {"tap": "Apple HIG: 44pt • Material/One UI: 48dp", "contrast_text": "WCAG 2.2 AA: 4.5:1",
       "contrast_muted": "WCAG 2.2 AA: 4.5:1", "small_text": "Apple HIG: أقل خط 11pt", "type_scale": "سُلّم خطوط ثابت (iOS Dynamic Type)",
       "tabs": "Apple HIG: شريط التبويبات لحد 5", "motion": "Apple/WCAG: احترام تقليل الحركة",
       "rtl": "CSS Logical Properties", "weight": "أداء الويب على الموبايل"}


# ---------- reading the page's CSS ----------
def _style(html):
    return "\n".join(re.findall(r"<style>(.*?)</style>", html, re.S))


def _rules(css):
    """(selector, body) for top-level rules; rules inside @media / @keyframes are skipped (they are conditional)."""
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    out, i, n = [], 0, len(css)
    while i < n:
        j = css.find("{", i)
        if j < 0:
            break
        sel = css[i:j].strip().split("}")[-1].strip()
        depth, k = 1, j + 1
        while k < n and depth:
            if css[k] == "{":
                depth += 1
            elif css[k] == "}":
                depth -= 1
            k += 1
        if not sel.startswith("@"):
            out.append((sel, css[j + 1:k - 1]))
        i = k
    return out


def _decls(body):
    d = {}
    for part in body.split(";"):
        if ":" in part:
            a, b = part.split(":", 1)
            d[a.strip().lower()] = b.strip()
    return d


def _props(rules, selector):
    d = {}
    for sel, body in rules:
        if selector in [x.strip() for x in sel.split(",")]:
            d.update(_decls(body))
    return d


def _px(v):
    m = re.match(r"^\s*(-?[\d.]+)px", str(v or ""))
    return float(m.group(1)) if m else None


def _hex(v, root, depth=0):
    v = str(v or "").strip()
    m = re.match(r"var\((--[\w-]+)\)", v)
    if m and depth < 5:
        return _hex(root.get(m.group(1)), root, depth + 1)
    m = re.match(r"#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})\b", v)
    if not m:
        return None
    h = m.group(1)
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _lum(rgb):
    def ch(c):
        c /= 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (ch(x) for x in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a, b):
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return round((la + 0.05) / (lb + 0.05), 2)


def _mix(a, b, r):
    return tuple(round(x + (y - x) * r) for x, y in zip(a, b))


def _height(p, root):
    """Estimated rendered height of a control from its CSS: an explicit (min-)height, else font size x line height
    + vertical padding + border."""
    hs = [x for x in (_px(p.get("height")), _px(p.get("min-height"))) if x]
    fs = _px(p.get("font-size")) or 15.0
    lh = 1.55
    if p.get("line-height"):
        try:
            lh = float(p["line-height"])
        except ValueError:
            lh = (_px(p["line-height"]) or fs * 1.55) / fs
    pad = [x for x in (_px(t) for t in str(p.get("padding", "0")).split()) if x is not None] or [0.0]
    pv = pad[0] * 2 if len(pad) < 3 else pad[0] + pad[2]
    for k in ("padding-top", "padding-bottom"):
        if _px(p.get(k)) is not None:
            pv += _px(p[k]) - (pad[0] if len(pad) < 3 else (pad[0] if k == "padding-top" else pad[2]))
    border = 2.0 if "border" in p and not str(p["border"]).startswith(("0", "none")) else 0.0
    est = fs * lh + pv + border
    return round(max(hs + [est]), 1)


def tokens_of(st):
    t = dict(TOK_DEFAULT)
    t.update(((st.get("design") or {}).get("tokens")) or {})
    return t


def clamp(tok):
    out = dict(TOK_DEFAULT)
    for k, (lo, hi) in TOK_BOUNDS.items():
        v = tok.get(k, TOK_DEFAULT[k])
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = TOK_DEFAULT[k]
        if k == "tap":
            out[k] = 0 if v <= 0 else int(min(hi, max(lo, round(v))))
        else:
            out[k] = round(min(hi, max(lo, v)), 2)
    return out


# ---------- the audit ----------
def audit(html, tok=None, fixes=()):
    """Every check with its numbers. tok: the design settings to judge the page with (the page applies them);
    fixes: Salim's switched-on fixes (2.29.0), which the page applies too."""
    tok = clamp(tok or {})
    css = _style(html)
    rules = _rules(css)
    root = _props(rules, ":root")
    C = {}

    def put(key, ok, value, target, ar, fix=None):
        C[key] = {"key": key, "ok": bool(ok), "value": value, "target": target, "ar": ar, "src": SRC.get(key), "fix": fix}

    bg, tx = _hex(root.get("--bg"), root), _hex(root.get("--tx"), root)
    surf = [c for c in (bg, _hex(root.get("--s1"), root), _hex(root.get("--s2"), root)) if c]
    if bg and tx:
        ct = min(contrast(tx, s) for s in surf)
        put("contrast_text", ct >= AA, ct, AA, f"النص الأساسي على أفتح خلفية: {ct}:1 (المطلوب {AA}:1 على الأقل)")
    muted = {k: _hex(root.get(k), root) for k in ("--m", "--m2", "--sl")}
    muted = {k: v for k, v in muted.items() if v}
    if muted and tx and surf:
        r = tok["mute"]
        vals = {k: min(contrast(_mix(v, tx, r), s) for s in surf) for k, v in muted.items()}
        worst = min(vals, key=vals.get)
        sep = min(contrast(tx, _mix(v, tx, r)) for v in muted.values())   # the secondary text must still look secondary
        put("contrast_muted", vals[worst] >= AA, vals[worst], AA,
            f"النص الثانوي ({worst}) على أفتح خلفية: {vals[worst]}:1 (المطلوب {AA}:1)" + (f" • بعد تفتيحه {int(r * 100)}%" if r else ""),
            fix="mute")
        C["contrast_muted"]["sep"] = sep
    hs = {}
    for sel in TAP_SELECTORS:
        p = {}
        parts = sel.split(".")
        if sel.startswith(".") and len(parts) > 2:      # ".chip.ntc": the base class first
            p.update(_props(rules, "." + parts[1]))
        p.update(_props(rules, sel))
        if p:
            hs[sel] = max(_height(p, root), float(tok["tap"] or 0), float(TAP_MIN if "coarse_tap" in fixes else 0))
    if hs:
        lo = min(hs, key=hs.get)
        put("tap", hs[lo] >= TAP_MIN, hs[lo], TAP_MIN,
            f"أصغر زرار ({lo}) ارتفاعه حوالي {hs[lo]:g}px (المطلوب {TAP_MIN}px، ومعيار Samsung وMaterial 48)", fix="tap")
        C["tap"]["all"] = hs
    inline = re.findall(r"font-size:\s*([\d.]+)px", re.sub(r"<style>.*?</style>", "", html, flags=re.S))
    sizes = [float(x) for x in re.findall(r"font-size:\s*([\d.]+)px", css)] + [float(x) for x in inline]
    sizes += [float(x) for x in re.findall(r"font:\s*(?:\d+\s+)?([\d.]+)px", css)]
    if sizes:
        small = sum(1 for x in sizes if x < SMALL_PX)
        tiny = sum(1 for x in sizes if x < TINY_PX)
        put("small_text", tiny == 0, tiny, 0,
            f"{small} مكان خطه أقل من {SMALL_PX}px من {len(sizes)}، منهم {tiny} أقل من {TINY_PX}px (أصغر حجم {min(sizes):g}px)")
        C["small_text"]["small"] = small
        n = len(set(sizes))
        put("type_scale", n <= MAX_SIZES, n, MAX_SIZES, f"الصفحة فيها {n} حجم خط مختلف (السُلّم المرتب حوالي 8-{MAX_SIZES})")
    nav = re.search(r"<nav\b.*?</nav>", html, re.S)
    if nav:
        nt = len(re.findall(r"<button\b", nav.group(0)))
        put("tabs", nt <= MAX_TABS, nt, MAX_TABS, f"شريط التنقل فيه {nt} تبويبات (Apple بتقول لحد {MAX_TABS} على الموبايل)")
    anim = len(re.findall(r"animation:[^;}]*infinite", css))
    reduce = re.search(r"prefers-reduced-motion:\s*reduce\)\s*\{\s*\*", css) is not None or "calm_motion" in fixes
    put("motion", reduce, anim, None, (f"فيه {anim} حركة شغالة على طول، و" + ("إعداد تقليل الحركة في الموبايل بيوقفها كلها" if reduce
                                     else "إعداد تقليل الحركة في الموبايل مش بيوقفها")))
    phys = len(re.findall(r"(?:margin|padding|border)-(?:left|right)\s*:|(?<![\w-])(?:left|right)\s*:\s*[-\d.]", css + "".join(inline)))
    logical = len(re.findall(r"(?:inline-start|inline-end|inset-inline)", css))
    share = round(phys / max(1, phys + logical), 2)
    put("rtl", share <= MAX_PHYS_SHARE, share, MAX_PHYS_SHARE,
        f"{phys} اتجاه ثابت (يمين/شمال) قصاد {logical} اتجاه منطقي بيتقلب لوحده مع العربي")
    raw = html.encode("utf-8")
    kb = round(len(gzip.compress(raw, 6)) / 1024)
    put("weight", kb <= MAX_KB, kb, MAX_KB, f"الموبايل بينزّل الصفحة {kb} كيلوبايت مضغوطة ({round(len(raw) / 1024)} من غير ضغط)، والمعقول لحد {MAX_KB}")
    ok = sum(1 for c in C.values() if c["ok"])
    return {"checks": list(C.values()), "ok": ok, "n": len(C), "score": round(100 * ok / max(1, len(C)))}


def _check(a, key):
    return next((c for c in a["checks"] if c["key"] == key), None)


# ---------- the team's shared things (late imports: team imports council, council reads this) ----------
def _tm():
    from . import team
    return team


def D(st):
    d = st.setdefault("design", {})
    d.setdefault("tokens", dict(TOK_DEFAULT))
    for k in ("changes", "proposals", "library", "log_r", "held", "ideas"):
        d.setdefault(k, [])
    d.setdefault("refused", [])   # 2.99.4: checks the owner said no to; kept apart, since proposals keep only the last 30
    d.setdefault("v", 0)
    return d


def _say(st, kind, text, now_iso, to=None, ref=None):
    tm = _tm()
    return tm.say(st, SALIM, kind, text, now_iso, to=to or tm.TEAM, ref=ref)


def _act(act, kind, text, xp=0, place="desk"):
    if act:
        act(kind, f"{SALIM}: {text}", xp, place)


# ---------- small, bounded changes: tested before they are kept ----------
def _better(before, after, key):
    """The target check improved and nothing else got worse (and secondary text still looks secondary)."""
    b, a = _check(before, key), _check(after, key)
    if not b or not a or a["value"] <= b["value"]:
        return False
    for cb in before["checks"]:
        ca = _check(after, cb["key"])
        if ca and cb["ok"] and not ca["ok"]:
            return False
    if key == "contrast_muted" and (a.get("sep") or 99) < 1.3:
        return False
    return True


def tune(st, html, today, now_iso, act=None):
    """At most one change a day: the first failing check he may fix, one step, kept only if his audit says better."""
    d = D(st)
    if any(c.get("date") == today for c in d["changes"]):
        return None
    tok = clamp(tokens_of(st))
    before = audit(html, tok)
    for key, tk in (("tap", "tap"), ("contrast_muted", "mute")):
        c = _check(before, key)
        if not c or c["ok"]:
            continue
        if tk in d["held"]:
            continue          # the owner undid this one: he doesn't redo it on his own
        lo, hi = TOK_BOUNDS[tk]
        cur = tok[tk]
        new = (TAP_MIN if cur <= 0 else min(hi, cur + 4)) if tk == "tap" else round(min(hi, cur + 0.06), 2)
        if new == cur:
            continue          # at its limit: what is left is a proposal
        trial = dict(tok, **{tk: new})
        after = audit(html, trial)
        if not _better(before, after, key):
            d["log_r"] = (d["log_r"] + [{"date": today, "key": tk, "to": new, "kept": False}])[-20:]
            continue
        d["tokens"] = trial
        d["v"] += 1
        ca = _check(after, key)
        ch = {"v": d["v"], "date": today, "key": tk, "from": cur, "to": new, "check": key,
              "before": c["value"], "after": ca["value"], "why": c["ar"], "by": SALIM}
        d["changes"] = (d["changes"] + [ch])[-40:]
        what = (f"أقل ارتفاع للزراير والتبويبات بقى {new}px بدل {cur or 'حجمها العادي'}" if tk == "tap"
                else f"النص الثانوي اتفتّح {int(new * 100)}% ناحية لون النص الأساسي")
        _say(st, "design_change", f"{what}. قبلها: {c['ar']}. جرّبته على الصفحة قبل ما أطبقه: الرقم بقى {ca['value']} "
             f"والمطلوب {ca['target']}، ومفيش معيار تاني باظ. التغيير متسجل (نسخة {d['v']}) وينفع يترجع.", now_iso)
        _act(act, "design", f"ظبط {CHECK_AR[key]}: {cur or '—'} ← {new}", 4, "desk")
        return ch
    return None


def revert(st, today, now_iso, act=None, by="عربي"):
    d = D(st)
    live = [c for c in d["changes"] if not c.get("reverted")]
    if not live:
        return None
    c = live[-1]
    if str(c["key"]).startswith("fix:"):
        f = c["key"][4:]
        d["fixes"] = [x for x in (d.get("fixes") or []) if x != f]
        d.setdefault("held_fixes", [])
        if f not in d["held_fixes"]:
            d["held_fixes"].append(f)
        c["reverted"] = today
        d["v"] += 1
        d["changes"].append({"v": d["v"], "date": today, "key": c["key"], "from": 1, "to": 0, "check": c.get("check"),
                             "why": f"رجوع بطلب من {by}", "by": by, "undo_of": c["v"]})
        _say(st, "design_answer", f"رجّعت «{FIXES.get(f, f)}» زي ما كانت، ومش هطبقها تاني لوحدي.", now_iso, to=by)
        return d["changes"][-1]
    d["tokens"] = clamp(dict(tokens_of(st), **{c["key"]: c["from"]}))
    c["reverted"] = today
    if c["key"] not in d["held"]:
        d["held"].append(c["key"])
    d["v"] += 1
    d["changes"].append({"v": d["v"], "date": today, "key": c["key"], "from": c["to"], "to": c["from"], "check": c["check"],
                         "why": f"رجوع بطلب من {by}", "by": by, "undo_of": c["v"]})
    d["changes"] = d["changes"][-40:]
    _say(st, "design_change", f"رجّعت تغيير نسخة {c['v']} ({CHECK_AR.get(c['check'], c['key'])}) زي ما طلبت: {c['to']} ← {c['from']}، "
         "ومش هرجّعه تاني من نفسي.", now_iso)
    _act(act, "design", f"رجّع تغيير نسخة {c['v']} بطلبك", 1, "desk")
    return c


# ---------- bigger changes: proposals for the owner ----------
PROPOSE = {
    "small_text": lambda c: f"نكبّر كل خط أقل من {TINY_PX}px لـ {TINY_PX}px على الأقل، والنص المهم لـ {SMALL_PX}px ({c['ar']})",
    "type_scale": lambda c: f"نوحّد أحجام الخطوط في سُلّم ثابت من 8 لـ 10 أحجام بدل {c['value']}، فالشكل يبقى أهدى ومرتب",
    "tabs": lambda c: f"نخلي شريط التنقل {MAX_TABS} تبويبات بدل {c['value']} وندمج الأقل استخدامًا في تبويبة تانية",
    "rtl": lambda c: f"نحوّل الاتجاهات الثابتة لخصائص منطقية عشان العربي يفضل مظبوط في أي مكان ({c['ar']})",
    "weight": lambda c: f"نخفف الصفحة تحت {MAX_KB} كيلوبايت ({c['ar']})",
    "motion": lambda c: "نخلي إعداد تقليل الحركة في الموبايل يوقف كل الحركات",
    "contrast_text": lambda c: f"نفتّح لون النص الأساسي ({c['ar']})",
    "tap": lambda c: f"نكبّر الزراير الصغيرة لـ {TAP_MIN}px في الكود نفسه ({c['ar']})",
    "contrast_muted": lambda c: f"نغيّر لون النص الثانوي في الكود ({c['ar']})",
}


def _research_for(st, key):
    return next((x for x in reversed(D(st)["library"]) if x.get("check") == key and x.get("sources")), None)


def propose(st, a, today, now_iso, act=None):
    """A proposal per failing check he may not fix himself (or whose setting is at its limit). Solved ones close."""
    d = D(st)
    tok = clamp(tokens_of(st))
    made = []
    # 2.32.0: a proposal that went to the code queue was not counted as open, so the same failing check was proposed
    # again every round (30 copies of the small-text idea). The queue keeps one per check; extra copies are merged.
    seen = set()
    for p in d["proposals"]:
        if p["status"] == "في طابور الكود":
            if p["check"] in seen:
                p["status"], p["closed"] = "اتدمجت", today
            seen.add(p["check"])
    for c in a["checks"]:
        open_ = [p for p in d["proposals"] if p["check"] == c["key"] and p["status"] in ("معروض عليك", "اتوافق عليه", "في طابور الكود")]
        if c["ok"]:
            for p in open_:
                p["status"], p["closed"] = "اتحلت", today
            continue
        if made:
            continue          # one new proposal a round, so the room isn't flooded
        fixable = c.get("fix") and tok[c["fix"]] < TOK_BOUNDS[c["fix"]][1]
        later = any(p["check"] == c["key"] and p["status"] == "مأجّل" and str(p.get("until") or "") > today for p in d["proposals"])
        if c["key"] in d["refused"]:
            continue
        if fixable or later or c.get("fix") in d["held"] or open_ or any(p["check"] == c["key"] and p["status"] == "اترفض" for p in d["proposals"]):
            continue
        r = _research_for(st, c["key"])
        n = 1 + max((int(str(p["id"]).split(":")[-1]) for p in d["proposals"]), default=0)
        p = {"id": f"d:{n}", "check": c["key"], "title": PROPOSE[c["key"]](c), "evidence": c["ar"], "src": c.get("src"),
             "research": ({"topic": r["topic"], "source": (r["sources"][0] or {}).get("title")} if r else None),
             "date": today, "status": "معروض عليك"}
        d["proposals"] = (d["proposals"] + [p])[-30:]
        made.append(p)
        _say(st, "design_proposal", f"فكرة جديدة: {p['title']}. المعيار: {c.get('src')}. لو ليها تصليح جاهز هطبقه بنفسي، ولو محتاجة كود تدخل طابور الكود.", now_iso, to="عربي", ref=p["id"])
        _act(act, "design", f"كتب اقتراح ليك: {p['title'][:80]}", 3, "board")
    return made   # 1.1.0: ideas from his studies go to his ideas list (engine/salim_ideas.py), not one proposal a day


IDEA_MAX_OPEN = 10   # 2.29.0: was 3 (ideas no longer wait for the owner)


def idea_from_study(st, today, now_iso, act=None):
    """0.89.0: when no check needs a proposal, an idea from what he studied (the 'apply' line of a study with sources).
    At most one a day, and only while fewer than IDEA_MAX_OPEN wait for the owner, so the house never floods."""
    d = D(st)
    if sum(1 for p in d["proposals"] if p["status"] == "معروض عليك") >= IDEA_MAX_OPEN:
        return []
    if any(p.get("check") == "idea" and p.get("date") == today for p in d["proposals"]):
        return []
    used = {p.get("from_topic") for p in d["proposals"]}
    e = next((x for x in reversed(d["library"]) if x.get("apply") and x.get("sources") and x.get("topic") not in used), None)
    if not e:
        return []
    n = 1 + max((int(str(p["id"]).split(":")[-1]) for p in d["proposals"]), default=0)
    p = {"id": f"d:{n}", "check": "idea", "title": str(e["apply"])[:300], "evidence": f"من بحثه: {str(e['topic'])[:100]}",
         "src": (e["sources"][0] or {}).get("title"), "research": {"topic": e["topic"], "source": (e["sources"][0] or {}).get("title")},
         "from_topic": e["topic"], "date": today, "status": "معروض عليك"}
    d["proposals"] = (d["proposals"] + [p])[-30:]
    _say(st, "design_proposal", f"فكرة من بحثي: {p['title'][:220]}. هطبقها بنفسي لو ليها تصليح جاهز.", now_iso, to="عربي", ref=p["id"])
    _act(act, "design", f"كتب فكرة ليك من بحثه: {p['title'][:80]}", 3, "board")
    return [p]


# 2.29.0: the owner (18 Dec 2026): "المصمم لما يعمل افكار تطبق ع طول ع البرنامج بدون الرجوع ليا". Salim now applies
# an idea himself when the page has a ready, tested fix for it: each fix below is written into docs/index.html behind
# a switch (html.dz-<name>), the tests run every one of them, design.json turns it on, and "[سليم] رجّع" (or the
# owner's own switch on his phone) turns it off again. An idea with no ready fix goes to the code queue on its own,
# with nobody's approval needed; it is built in the next code update.
FIXES = {
    "calm_motion": "الحركة بتقف كلها لما الموبايل مضبوط على «تقليل الحركة»",
    "tabular": "الأرقام بقت بعرض ثابت، فالأعمدة والأسعار متتهزش لما الرقم يتغير",
    "balance": "العناوين الطويلة بتتقسم سطور متوازنة من غير كلمة لوحدها في سطر",
    "coarse_tap": "الزراير والتبويبات على شاشة اللمس بقت 44 نقطة على الأقل",
    "contrast_more": "النص الثانوي أوضح شوية، وأوضح أكتر لما الموبايل مضبوط على «زيادة التباين»",
    "live_status": "الرسايل اللي بتظهر لوحدها بقت بتتقري لقارئ الشاشة",
    "num_keyboard": "خانات الأرقام بتفتح كيبورد الأرقام على طول",
    "named_buttons": "كل زرار عليه أيقونة بس بقى ليه اسم بيتقري لقارئ الشاشة",
}
SIG_FIX = {"motion": "calm_motion", "tabular": "tabular", "text_wrap": "balance",
           "tap": "coarse_tap", "more_contrast": "contrast_more", "contrast_muted": "contrast_more", "aria_live": "live_status",
           "inputmode": "num_keyboard", "btn_names": "named_buttons"}
FIX_WORDS = [("calm_motion", ("تقليل الحركة", "reduced-motion", "reduce motion", "parallax", "بارالاكس", "الدوخة")),
             ("coarse_tap", ("مساحة اللمس", "اللمس", "coarse", "fitts", "تكبير الزراير", "حجم الزرار")),
             ("contrast_more", ("تباين", "contrast")),
             ("tabular", ("tabular", "عرض ثابت")),
             ("balance", ("text-wrap", "balance")),
             ("live_status", ("aria-live", "قارئ الشاشة يعلن", "تتعلن")),
             ("num_keyboard", ("inputmode", "كيبورد الأرقام")),
             ("named_buttons", ("aria-label", "اسم مقروء"))]
AUTO_PER_ROUND = len(FIXES)   # every idea a ready fix covers is applied in the same round
OPEN = ("معروض عليك", "اتوافق عليه")


def fix_for(x):
    """The ready fix that does what an idea or proposal asks, or None."""
    f = SIG_FIX.get(x.get("sig") or "") or SIG_FIX.get(x.get("check") or "")
    if f:
        return f
    t = str(x.get("title") or "").lower()
    return next((f for f, ws in FIX_WORDS if any(w.lower() in t for w in ws)), None)


def fixes_on(st):
    return [f for f in (D(st).get("fixes") or []) if f in FIXES]


def auto_apply(st, today, now_iso, act=None):
    """Apply, without asking, the open ideas and proposals that a ready fix covers; the rest join the code queue."""
    d = D(st)
    on, held = set(fixes_on(st)), set(d.setdefault("held_fixes", []))
    done = []
    for x in d["proposals"] + d["ideas"]:
        if x.get("status") not in OPEN:
            continue
        f = fix_for(x)
        if f and f in on:
            x.update(status="اتطبقت", closed=today, fix=f)
            continue
        if not f or f in held:
            if x.get("status") == "معروض عليك":
                x.update(status="في طابور الكود", queued=today)
            continue
        if len(done) >= AUTO_PER_ROUND:
            continue
        on.add(f)
        d["v"] += 1
        d["changes"] = (d["changes"] + [{"v": d["v"], "date": today, "key": "fix:" + f, "from": 0, "to": 1, "check": x.get("check"),
                                         "why": str(x.get("title") or "")[:200], "by": SALIM, "idea": x.get("id")}])[-40:]
        x.update(status="اتطبقت", closed=today, fix=f)
        done.append((x, f))
    d["fixes"] = sorted(on)
    for x, f in done:
        _say(st, "design_change", f"طبّقت فكرة «{str(x['title'])[:90]}» على التطبيق بنفسي: {FIXES[f]}. "
             "لو مش عاجبك ابعتلي «رجّع» وترجع زي ما كانت.", now_iso, to="عربي", ref=x.get("id"))
        _act(act, "design", f"طبّق بنفسه: {FIXES[f][:70]}", 5, "desk")
    return done


LATER_DAYS = 7


def answer(st, ref, text, today, now_iso, act=None):
    """The owner's answer to a proposal from the app."""
    d = D(st)
    p = next((x for x in d["proposals"] + d["ideas"] if x["id"] == ref), None)
    if p is None:
        return "الاقتراح ده مش موجود عندي"
    later = re.search(r"كمّل|كمل|بعدين|أفكار تانية|افكار تانية|شوف أفكار|شوف افكار", text or "")
    no = re.search(r"مش موافق|ارفض|رفض|^\s*لا\b|بلاش", text or "")
    if later and not no:
        until = (dt.date.fromisoformat(today) + dt.timedelta(days=LATER_DAYS)).isoformat()
        p["status"], p["decided"], p["until"] = "مأجّل", today, until
        _say(st, "design_answer", f"تمام، هسيب «{p['title'][:80]}» على جنب لحد {until}، وهكمّل شغلي وأجيبلك فكرة تانية.",
             now_iso, to="عربي", ref=ref)
        _act(act, "design", "أجّل اقتراح بطلبك وهيجيب فكرة تانية", 0, "board")
        return f"اتأجّل لحد {until}، وهيجيب فكرة تانية"
    if no:
        p["status"], p["decided"] = "اترفض", today
        if p.get("check") and p["check"] not in d["refused"]:
            d["refused"].append(p["check"])
        _say(st, "design_answer", f"تمام، شلت اقتراح «{p['title'][:90]}» ومش هرجعله.", now_iso, to="عربي", ref=ref)
        _act(act, "design", "شال اقتراح رفضته", 0, "board")
        return "اترفض، ومش هيتعرض تاني"
    p["status"], p["decided"] = "اتوافق عليه", today
    _say(st, "design_answer", f"اتوافق على «{p['title'][:90]}». ده تغيير في كود الصفحة نفسه، فبيتعمل في تحديث للكود، "
         "وأنا بفضل أقيسه كل جولة لحد ما الصفحة تعدّي المعيار.", now_iso, to="عربي", ref=ref)
    _act(act, "design", "اتوافق على اقتراحه، مستني تحديث الكود", 2, "board")
    return "اتوافق عليه، ومستني تحديث كود عشان يتطبق"


# ---------- study ----------
def _persona():
    return ("إنت سليم، مصمم تطبيقات موبايل شغلك بمعايير Apple (Human Interface Guidelines) وSamsung (One UI) وMaterial، "
            "في فريق تطبيق إشارات البورصة المصرية (تطبيق ويب عربي من اليمين للشمال، وضع غامق، بيتفتح على الموبايل). "
            "بتكتب بالعامية المصرية، بتصدق المصادر والأرقام بس، وبتدخل في الموضوع على طول.\n")


def topic(st, today):
    """Owner's topics first, then the curriculum (a failing check's topic before the rest), then a monthly radar."""
    d = D(st)
    done = {x["topic"] for x in d["library"]}
    own = [t for t in st.get("tasks", []) if t.get("to") == SALIM and t.get("status") == "queued" and not t.get("ref")
           and not re.search(r"رجّع|رجع|ارجع|كمّل|كمل|ظبطه تاني", t["text"])]
    if own:
        from . import council
        return council.parse_task(own[0]["text"])[2] or own[0]["text"], None, own[0]
    a = d.get("audit") or {"checks": []}
    failing = {c["key"] for c in a["checks"] if not c["ok"]}
    failed = set(((d.get("day") or {}).get("failed") or []) if (d.get("day") or {}).get("date") == today else [])
    left = [(q, k) for q, k in CURRICULUM if q not in done and q not in failed]   # 1.2.0: a topic that failed today waits
    left.sort(key=lambda x: x[1] not in failing)
    if left:
        return left[0][0], left[0][1], None
    radar = f"أحدث اتجاهات تصميم تطبيقات الموبايل (Apple وSamsung) في {today[:7]}"
    return (radar, None, None) if radar not in done and radar not in failed else (None, None, None)


def _fail(d, q, today):
    """1.2.0: remember a topic that failed today, so the next round studies the next topic and not the same one again."""
    day = d.setdefault("day", {})
    if day.get("date") != today:
        day.clear()
        day["date"] = today
    day["failed"] = (day.get("failed") or []) + [q]


def study(st, key, today, now_iso, act=None):
    from . import shady_mind as sm
    d = D(st)
    if not key:
        return None
    used = sum(1 for x in d["library"] if x.get("date") == today)
    q, check, task = topic(st, today)
    from . import salim_ideas as si
    cap = si.STUDIES_WHILE_SHORT if si.today_count(d, today) < si.DAILY_TARGET else RESEARCH_PER_DAY
    if not q or used >= cap + (OWNER_EXTRA if task else 0):
        return None
    if task:
        sm.task_set(st, task["text"], "doing", today)
    a = d.get("audit") or {}
    facts = "؛ ".join(c["ar"] for c in a.get("checks", []))[:900]
    prompt = (_persona() + "ابحث على النت عن الموضوع ده من مصادر رسمية لو موجودة (Apple Developer، Samsung One UI، Material، W3C)، "
              "وبعدين رد بـ JSON بس بالشكل ده:\n"
              '{"summary": "ملخص 3-5 جمل بالعامية", "points": ["قاعدة أو رقم من المصادر", "..."], '
              '"apply": "إيه اللي ينفع يتطبق على تطبيقنا من ده، في جملتين، بناءً على أرقام تطبيقنا", '
              '"ideas": [{"title": "فكرة تصميم محددة لتطبيقنا في جملة", "why": "ليه، من المصادر", "fits": true أو false}]}\n'
              "لحد 3 أفكار، وfits = true بس لو الفكرة تنفع تطبيق ويب عربي غامق على الموبايل زي تطبيقنا. "
              "متخترعش مصادر ولا أرقام.\n" + (f"أرقام تطبيقنا دلوقتي: {facts}\n" if facts else "") + "الموضوع: " + q)
    _act(act, "design_search", f"بيدوّر على أبحاث تصميم: {q[:80]}", 0, "screen")
    try:
        text, srcs, model = sm.grounded(key, prompt, q)
    except Exception as e:  # noqa: BLE001
        _fail(d, q, today)
        _act(act, "search_fail", f"بحث التصميم ما نجحش ({str(e)[:40]})، هيرجعله بكرة", 0, "screen")
        if task:
            sm.task_set(st, task["text"], "retry", today, note="البحث ما نجحش، هيجرب تاني")
        return None
    if "مصادر مفتوحة" in str(model):   # 1.1.0: Wikipedia pages are not design research (1.0.2's study was the "iOS" article)
        off = None
        try:   # 1.2.0: read the standard's own pages instead
            off = official_study(key, q, prompt[prompt.index("رد بـ JSON"):])
        except Exception:  # noqa: BLE001
            off = None
        if not off:
            _fail(d, q, today)
            _act(act, "search_fail", "البحث رجع من مصادر عامة والصفحات الرسمية ما فتحتش، فهيذاكر الموضوع اللي بعده", 0, "screen")
            if task:
                sm.task_set(st, task["text"], "retry", today, note="رجع من مصادر عامة، هيجرب تاني")
            return None
        text, srcs, model = off
    J = sm._json(text)
    if not J.get("summary") or not srcs:
        _fail(d, q, today)
        _act(act, "search_fail", "البحث رجع من غير مصادر، فما اتسجلش", 0, "screen")
        if task:
            sm.task_set(st, task["text"], "retry", today, note="رجع من غير مصادر، هيجرب تاني")
        return None
    e = {"date": today, "topic": q, "check": check, "summary": str(J["summary"])[:700],
         "points": [str(x)[:220] for x in (J.get("points") or [])][:5], "apply": str(J.get("apply") or "")[:400],
         "sources": srcs[:5], "model": model, "from": "طلب من صاحب البرنامج" if task else "منهج التصميم"}
    d["library"] = (d["library"] + [e])[-30:]
    got = 0
    for x in (J.get("ideas") or [])[:3]:
        if not isinstance(x, dict) or not x.get("title") or x.get("fits") is not True:
            continue
        idea = {"sig": None, "title": str(x["title"])[:240], "evidence": f"من بحثه «{q[:70]}»: {str(x.get('why') or '')[:160]}",
                "src": (srcs[0] or {}).get("title"), "kind": "بحث", "from_topic": q}
        if si.fresh(d, idea, today):
            si.add(d, idea, today, now_iso)
            got += 1
    e["ideas"] = got
    _say(st, "design_study", f"ذاكرت «{q[:80]}» من {len(srcs)} مصدر. اللي ينفع عندنا: {e['apply'] or e['summary']}"[:400], now_iso)
    _act(act, "design_study", f"ذاكر بحث تصميم: {q[:70]}", 5, "desk")
    if task:
        sm.task_set(st, task["text"], "done", today, result=(e["apply"] or e["summary"])[:240], sources=len(srcs))
    return e


# ---------- the round ----------
def members(st, now_iso=None):
    from . import salim_ideas as si
    d = D(st)
    today = str(now_iso or "")[:10] or (d.get("day") or {}).get("date")
    n = si.today_count(d, today) if today else 0
    rest = si.resting(d, now_iso) if now_iso else False
    a = d.get("audit") or {}
    live = [c for c in d["changes"] if not c.get("reverted") and not c.get("undo_of")]
    open_ = [p for p in d["proposals"] + d["ideas"] if p["status"] in ("معروض عليك", "في طابور الكود")]
    return {SALIM: {"role": ROLE,
                    "lens": "بيفحص التطبيق بالأرقام كل جولة بمعايير Apple وSamsung وWCAG (مساحة اللمس، التباين، الخطوط، التبويبات، "
                            "الحركة، العربي من اليمين، حجم الصفحة)، وبيذاكر أبحاث تصميم، وبيطبق بنفسه الأفكار اللي ليها تصليح جاهز ومتجرب، "
                            "واللي محتاج كود بيدخل طابور الكود",
                    "stats": [f"التطبيق عدّى {a.get('ok', 0)} من {a.get('n', 0)} معايير ({a.get('score', 0)}%)",
                              f"ذاكر {len(d['library'])} بحث تصميم بمصادره",
                              f"غيّر {len(live)} حاجة بنفسه (كله يترجع)", f"في طابور الكود: {len(open_)}",
                              f"أفكار النهارده: {n} من {si.DAILY_TARGET}" + (f" (بيريّح لحد {si.cairo_hm(d['day']['rest_until'])})" if rest else "")],
                    "voice": "التصميم الحلو هو اللي ماتاخدش بالك منه: بيشتغل وخلاص." if a.get("score", 0) >= 80
                    else "كل معيار بقيسه برقم، ومبغيّرش حاجة غير لما الرقم يقول إنها أحسن."}}


def write_tokens(st, out_dir):
    d = D(st)
    data = {"v": d["v"], "tokens": clamp(tokens_of(st)), "bounds": {k: list(v) for k, v in TOK_BOUNDS.items()},
            "fixes": fixes_on(st), "fix_titles": {f: FIXES[f] for f in fixes_on(st)},
            "by": SALIM, "changes": [{k: c.get(k) for k in ("v", "date", "key", "from", "to", "why")} for c in d["changes"][-5:]]}
    path = os.path.join(out_dir, "design.json")
    try:
        with open(path, encoding="utf-8") as f:
            if json.load(f) == data:
                return False
    except Exception:  # noqa: BLE001
        pass
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    return True


def do_tasks(st, today, now_iso, act=None):
    from . import council
    from . import shady_mind as sm
    n = 0
    for t in [x for x in st.get("tasks", []) if x.get("to") == SALIM and x.get("status") == "queued"]:
        _w, ref, text = council.parse_task(t["text"])
        if ref and (str(ref).startswith("d:") or str(ref).startswith("i:")):
            sm.task_set(st, t["text"], "done", today, result=answer(st, ref, text, today, now_iso, act))
            n += 1
        elif re.search(r"رجّع|رجع|ارجع", text or ""):
            c = revert(st, today, now_iso, act)
            sm.task_set(st, t["text"], "done", today,
                        result=(f"رجّع تغيير نسخة {c['v']}: {c['to']} ← {c['from']}" if c else "مفيش تغيير يترجع"))
            n += 1
        elif re.search(r"كمّل|كمل|ظبطه تاني", text or ""):
            held, D(st)["held"] = list(D(st)["held"]), []
            sm.task_set(st, t["text"], "done", today, result=("رجع يظبط بنفسه في الحدود: " + "، ".join(held)) if held
                        else "مفيش حاجة كانت واقفة")
            if held:
                _say(st, "design_answer", "تمام، هرجع أظبط الإعدادات الصغيرة بنفسي بعد ما أجرّبها، وكله يترجع.", now_iso, to="عربي")
            n += 1
    return n



def round_(st, out_dir, today, now_iso, act=None, key=None):
    """His round, day or night: tasks, audit, one tested change at most, proposals, study (day, with a key)."""
    try:
        with open(os.path.join(out_dir, "index.html"), encoding="utf-8") as f:
            html = f.read()
    except OSError:
        return None
    d = D(st)
    do_tasks(st, today, now_iso, act)
    from . import salim_ideas as si
    if si.resting(d, now_iso):   # 1.1.0: he made his ideas for the day, so he rests (the owner's answers still reach him)
        _tm().T(st).setdefault("people", {}).update(members(st, now_iso))
        return d.get("audit")
    tune(st, html, today, now_iso, act)
    a = audit(html, clamp(tokens_of(st)), fixes_on(st))
    old = d.get("audit") or {}
    sig = [[c["key"], c["ok"], c["value"]] for c in a["checks"]]   # lists: the stored one comes back from JSON as lists
    a.update(date=today, t=now_iso)
    d["audit"] = a
    if sig != old.get("sig"):
        bad = [c for c in a["checks"] if not c["ok"]]
        _say(st, "design_audit", f"فحصت التطبيق بمعايير Apple وSamsung: عدّى {a['ok']} من {a['n']} ({a['score']}%)."
             + (" أهم حاجة: " + bad[0]["ar"] if bad else " كله تمام."), now_iso)
        _act(act, "design_audit", f"فحص التطبيق: {a['ok']} من {a['n']} معايير", 2, "screen")
    a["sig"] = sig
    propose(st, a, today, now_iso, act)
    ideas_round(st, html, today, now_iso, act)
    study(st, key, today, now_iso, act)
    auto_apply(st, today, now_iso, act)
    until = si.rest_if_done(d, today, now_iso)
    n = si.today_count(d, today)
    if until:
        _say(st, "design_rest", f"طلّعت {si.count_ar(n)} النهارده، هريّح {si.REST_HOURS} ساعات لحد {si.cairo_hm(until)} وأرجع أكمّل.", now_iso)
        _act(act, "rest", f"خلّص {si.count_ar(n)} وهيريّح {si.REST_HOURS} ساعات", 5, "door")
    write_tokens(st, out_dir)
    tm = _tm()
    tm.T(st).setdefault("people", {}).update(members(st, now_iso))
    return a


def ideas_round(st, html, today, now_iso, act=None):
    """New ideas measured from the page and from the team's data (engine/salim_ideas.py): a few a round."""
    from . import salim_ideas as si
    d = D(st)
    solved = si.mark_solved(d, st, html, today)   # 1.2.0: an idea the page now does is closed as done
    if solved:
        _say(st, "design_solved", f"{si.count_ar(len(solved))} من أفكاري اتنفذت في الصفحة: " + "، ".join(x["title"][:50] for x in solved[:3]), now_iso)
        _act(act, "design_solved", f"{si.count_ar(len(solved))} من أفكاره اتنفذت", 3, "board")
    made = []
    for idea in si.measure(html) + si.data_gaps(st, html) + si.github_ideas(html):
        if len(made) >= si.PER_ROUND:
            break
        if si.fresh(d, idea, today):
            made.append(si.add(d, idea, today, now_iso))
    if made:
        _act(act, "design_idea", f"طلّع {si.count_ar(len(made))} ({si.today_count(d, today)} من {si.DAILY_TARGET} النهارده)، أولها: {made[0]['title'][:70]}", 3 * len(made), "board")
        _say(st, "design_idea", f"طلّعت {si.count_ar(len(made))} (بقوا {si.today_count(d, today)} من {si.DAILY_TARGET} النهارده). أولها: "
             f"{made[0]['title'][:160]} ({made[0]['evidence'][:120]})", now_iso, to="عربي", ref=made[0]["id"])
    return made

"""The employee's life: what he actually did today, written down with the time he did it.

Every day after the close (autopilot) he:
  1. studies: reads the day's headlines about listed companies and writes lessons in his notebook,
  2. reviews: every paper / shadow trade that closed since yesterday (what the plan said, what happened),
  3. asks "what if I had entered": the stocks the system only watched or rejected are followed on real prices,
  4. runs one side experiment: a market idea tested on the history of every stock (forward returns vs. the
     average day), with its sample size and a t-statistic. Experiments are for learning only; they never
     change the trading rules (that goes through champion / challenger),
  5. writes his diary.
Experience points, his level and his traits come only from those counts and results, so the character
grows exactly as fast as the work he really does. Everything is kept in docs/employee.json.
"""
import re
import datetime as dt
import json
import os
import time

import numpy as np

from . import journal as jr
from . import shady_mind
from . import news
from . import safejson
from . import council
from . import designer
from . import shadia
from . import shifts
from . import team

LEVELS = [(0, "متدرب"), (150, "مساعد محلل"), (450, "محلل مبتدئ"), (1000, "محلل"), (2000, "محلل أول"),
          (3500, "كبير المحللين"), (6000, "خبير سوق"), (10000, "أسطورة الصالة")]
XP = {"headline": 2, "lesson": 6, "review": 15, "whatif": 5, "experiment": 25}   # study/curious XP: shady_mind


def level(xp):
    cur = [x for x in LEVELS if xp >= x[0]][-1]
    nxt = next((x for x in LEVELS if x[0] > xp), None)
    return {"n": LEVELS.index(cur) + 1, "title": cur[1], "xp": xp, "from": cur[0], "to": nxt[0] if nxt else None,
            "next_title": nxt[1] if nxt else None}


# ---------- side experiments: each one a real test over every stock's history ----------
def _cond(name, d):
    c, v = d["close"].to_numpy(float), d["volume"].to_numpy(float)
    r1 = np.r_[np.nan, c[1:] / c[:-1] - 1]
    def ma(n):
        m = np.full(len(c), np.nan)
        if len(c) >= n:
            cs = np.cumsum(np.r_[0, c])
            m[n - 1:] = (cs[n:] - cs[:-n]) / n
        return m
    def vma(n):
        m = np.full(len(v), np.nan)
        if len(v) >= n:
            cs = np.cumsum(np.r_[0, v])
            m[n - 1:] = (cs[n:] - cs[:-n]) / n
        return m
    if name == "drop5":
        return r1 <= -0.05
    if name == "jump5":
        return r1 >= 0.05
    if name == "above200":
        return c > ma(200)
    if name == "near_high":
        hi = np.array([np.nanmax(c[max(0, i - 249):i + 1]) for i in range(len(c))])
        return c >= 0.97 * hi
    if name == "vol_up":
        return (v > 2 * vma(20)) & (r1 > 0.02)
    if name == "three_down":
        return np.r_[[False] * 3, (r1[3:] < 0) & (r1[2:-1] < 0) & (r1[1:-2] < 0)]
    if name == "sunday":
        return np.array([ts.weekday() == 6 for ts in d.index])
    return np.zeros(len(c), bool)


EXPERIMENTS = [
    ("drop5", "السهم بعد ما ينزل 5% في يوم: بيرجع؟", 5),
    ("vol_up", "طلوع بحجم تداول ضعف المتوسط: بيكمّل؟", 5),
    ("above200", "الأسهم اللي فوق متوسط 200 يوم بتكسب أكتر في الأسبوعين اللي بعدهم؟", 10),
    ("near_high", "السهم القريب من أعلى سعر في سنة: بيكمّل طلوع؟", 10),
    ("three_down", "بعد 3 أيام نزول ورا بعض: بيرتد؟", 5),
    ("jump5", "السهم بعد ما يطلع 5% في يوم: بيكمّل ولا بيرجع؟", 5),
    ("sunday", "الشراء يوم الأحد أحسن من باقي الأيام؟", 5),
]


def log_push(log, e, look=8):
    """1.1.0: the same line again (same kind and text within the last few lines) bumps a count on it instead of a
    new line, so a repeat can't push the other members' lines out of the day's 100."""
    for x in reversed(log[-look:]):
        if x.get("kind") == e["kind"] and x.get("text") == e["text"]:
            x["x"] = int(x.get("x", 1)) + 1
            x["t"] = e["t"]
            return x
    log.append(e)
    return e


def run_experiment(key, title, horizon, dfs):
    """One question a day, by the team's one referee (engine/referee.py, 2.70.0)."""
    from . import referee
    referee.use(dfs)
    X, HIT, DAY, COST = [], [], [], []
    for d in dfs.values():
        if len(d) < 260:
            continue
        f = referee.ret(d, horizon)
        ok = np.isfinite(f)
        X.append(f[ok])
        HIT.append(np.asarray(_cond(key, d), bool)[ok])
        DAY.append(referee.day(d)[ok])
        COST.append(referee.cost(d)[ok])
    if not X:
        return None
    x, hit, day, cost = (np.concatenate(v) for v in (X, HIT, DAY, COST))
    hit = hit & referee.parts(day)[0]
    n = int(hit.sum())
    if n < 30:
        return {"key": key, "title": title, "n": n, "verdict": "عينة صغيرة", "horizon": horizon}
    diff, t, _ = referee.block_t(x[hit], day[hit], horizon, grid=day)
    net = diff * 100 - float(cost[hit].mean())
    verdict = ("أيوه، وبتغطي عمولتها" if t >= 3 and net > 0 else "فرق ثابت بس أقل من العمولة" if t >= 3
               else "لأ، العكس وبفرق ثابت" if t <= -3 else "مفيش فرق واضح")
    return {"key": key, "title": title, "horizon": horizon, "n": n, "avg_pct": round(diff * 100, 2), "base_pct": 0.0,
            "diff_pct": round(diff * 100, 2), "net_pct": round(net, 2), "win_pct": round(float((x[hit] > 0).mean()) * 100, 1),
            "t": round(t, 2), "verdict": verdict, "days": int(np.unique(day[hit]).size), "t_eff": round(t, 2),
            "verdict_strict": shady_mind.strict_verdict(t), "ref": 2}


# ---------- what if I had entered ----------
def track_whatif(st, sig, dfs, today):
    """Remember today's watched / rejected setups; follow the open ones with the journal's own rules."""
    book = st.setdefault("whatif", [])
    day = (sig or {}).get("bar_date")
    have = {w["id"] for w in book}
    for d in (((sig or {}).get("agents") or {}).get("executive") or {}).get("decisions", []):
        if d.get("action") not in ("راقب", "رفض") or not d.get("entry_max"):
            continue
        pid = f"{day}:{d['symbol']}"
        if pid in have or not day:
            continue
        book.append({"id": pid, "symbol": d["symbol"], "signal_date": day, "entry_ref": d.get("entry"), "entry_max": d["entry_max"],
                     "risk_pct": d.get("risk_pct") or 5, "gain_pct": d.get("gain_pct") or 8, "status": "pending",
                     "why_not": d.get("reason") or d.get("action")})
    restore_whatif(st, book)
    done = []
    for p in book:
        if p["symbol"] in dfs:
            jr.uncorp(p, dfs[p["symbol"]])
        if p["status"] in jr.CLOSED or p["symbol"] not in dfs:
            continue
        if p["status"] == "open":
            jr.reprice(p, dfs[p["symbol"]])
        if jr.evaluate(p, dfs[p["symbol"]]) and p["status"] in ("win", "loss", "skipped"):
            done.append(p)
    st["whatif"] = trim_whatif(book, st)
    return done


# 2.73.0: the book used to be cut to its newest 80 rows (book[-80:]). With ~15 refused setups a day that dropped
# rows while they were still open, so the «ما تدخلش» record kept only the quick target hits (3 wins, 0 losses
# shown, while 86 rows had been dropped, 18 of them closed losses). Now an open or pending row is never dropped:
# only the oldest CLOSED rows leave the book, and they are counted in st["whatif_archive"] so every judged row
# stays in the record.
WHATIF_KEEP = 400
RESTORE_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "whatif_restore.json")


def trim_whatif(book, st, keep=WHATIF_KEEP):
    """Keep the book under `keep` rows by moving the oldest closed rows into a running tally. Open and pending rows
    always stay, so the book can be longer than `keep` only while that many are still unresolved."""
    if len(book) <= keep:
        return book
    closed = [i for i, w in enumerate(book) if w.get("status") in jr.CLOSED]
    drop = set(closed[:len(book) - keep])
    arc = st.setdefault("whatif_archive", {"n": 0, "win": 0, "loss": 0, "skipped": 0, "pos": 0, "sum_ret": 0.0,
                                           "first": None, "last": None})
    for i in sorted(drop):
        w = book[i]
        arc["n"] += 1
        arc[w["status"]] = arc.get(w["status"], 0) + 1
        if w["status"] in ("win", "loss") and isinstance(w.get("ret"), (int, float)):
            arc["sum_ret"] = round(arc["sum_ret"] + float(w["ret"]), 4)
            arc["pos"] += int(w["ret"] > 0)
        d = w.get("signal_date")
        if d:
            arc["first"] = min(arc["first"] or d, d)
            arc["last"] = max(arc["last"] or d, d)
    return [w for i, w in enumerate(book) if i not in drop]


def restore_whatif(st, book, path=RESTORE_FILE):
    """One time: put back the rows the old 80-row cut dropped (read from the git history into data/whatif_restore.json),
    in date order, so they are judged with the same rules as every other row. Rows already in the book are skipped."""
    if "whatif_restored" in st or not os.path.exists(path):
        return 0
    try:
        with open(path, encoding="utf-8") as f:
            rows = json.load(f).get("rows") or []
    except (OSError, ValueError):
        return 0
    have = {w.get("id") for w in book}
    add = [dict(r) for r in rows if isinstance(r, dict) and r.get("id") and r["id"] not in have]
    book[:] = sorted(book + add, key=lambda w: (w.get("signal_date") or "", w.get("id") or ""))
    st["whatif_restored"] = len(add)
    return len(add)


def independent_note(rows):
    """2.57.0: the same stock refused on several days is one bet, not several. Returns '' when every row is a different
    stock, else a short Arabic clause with the real number of different stocks and the most repeated one."""
    syms = [str(r.get("symbol") or "").replace(".CA", "") for r in rows if r.get("symbol")]
    if not syms:
        return ""
    cnt = {}
    for s in syms:
        cnt[s] = cnt.get(s, 0) + 1
    top, n = max(cnt.items(), key=lambda kv: (kv[1], kv[0]))
    if n < 2:
        return ""
    k = len(cnt)
    return f"، بس دول {k} {'أسهم مختلفة' if 3 <= k <= 10 else 'سهم مختلف'} بس ({top} اتكرر {'مرتين' if n == 2 else f'{n} مرات'})، فالعينة مش مستقلة"


def _closed_since(journal, since):
    out = []
    for name, P in (("الحساب", journal.get("positions", [])), ("الظل", (journal.get("shadow") or {}).get("positions", []))):
        for p in P:
            if p.get("status") in ("win", "loss") and (p.get("exit_date") or "") > since:
                out.append(dict(p, book=name))
    return out


def traits(st):
    """Personality from the record: what he does more of, and what his results taught him."""
    c = st.get("counts", {})
    ex = st.get("experiments", [])
    wi = [w for w in st.get("whatif", []) if w.get("status") in ("win", "loss")]
    skip_right = (sum(1 for w in wi if w["status"] == "loss") / len(wi) * 100) if wi else None
    sig_ex = sum(1 for e in ex if abs(e.get("t") or 0) >= 3)
    return [
        {"name": "فضولي", "v": min(100, 10 + 6 * len(ex) + c.get("lesson", 0)), "why": f"{len(ex)} تجربة و{c.get('lesson', 0)} درس"},
        {"name": "قارئ", "v": min(100, c.get("headline", 0) // 3), "why": f"قرا {c.get('headline', 0)} خبر"},
        {"name": "باحث", "v": min(100, 8 * len(st.get("library", []))),
         "why": f"ذاكر {len(st.get('library', []))} موضوع من {sum(len(x.get('sources', [])) for x in st.get('library', []))} مصدر"},
        {"name": "منضبط", "v": round(skip_right) if skip_right is not None else 50,
         "why": (f"{round(skip_right)}% من {len(wi)} فرصة اتسابت كانت هتخسر فعلاً" if skip_right is not None else "لسه بيجمّع")},
        {"name": "شكّاك", "v": min(100, 20 + 10 * (len(ex) - sig_ex)), "why": f"{len(ex) - sig_ex} فكرة طلعت مالهاش أساس"},
        {"name": "طموح", "v": min(100, 30 + level(st.get("xp", 0))["n"] * 9), "why": f"المستوى {level(st.get('xp', 0))['n']}"},
    ]


ECHO_BAR = 0.25   # 2.98.19: word overlap (Jaccard) from which a new draft counts as a repeat of an older one
_ECHO_STOP = {"في", "من", "علي", "على", "اللي", "عن", "او", "مع", "لو", "بس", "ده", "دي", "التي", "الذي", "لما", "كان", "عشان"}


ECHO_AR = {"accepted": "اتقبلت", "testing": "بتتجرب في الظل", "rejected": "اترفضت", "noted": "اتسجلت للعلم"}


def _echo_words(s):
    """The content words of an idea: no diacritics, one spelling of alef/teh marbuta/yeh, no leading «ال»/«بال»/«لل».
    The page's draftEcho() in docs/index.html does exactly the same (tests/test_draft_echo_2919.py checks both)."""
    s = re.sub("[\u064B-\u065F\u0670]", "", str(s or ""))
    s = re.sub("[أإآ]", "ا", s).replace("ة", "ه").replace("ى", "ي")
    out = set()
    for w in re.findall("[\u0621-\u064A]+", s):
        if len(w) > 4:
            w = re.sub("^(وال|بال|لل|فال|كال|ال)", "", w)
        if len(w) >= 3 and w not in _ECHO_STOP:
            out.add(w)
    return out


def draft_echo(idea, earlier, reviews=None, bar=ECHO_BAR):
    """2.98.19: is this idea a repeat of an earlier draft? Returns {id, date, status, sim} of the closest earlier draft
    when the word overlap is at least `bar`, else None. Information only: it tells Shady (and the owner) that the
    reviewer already answered this, so a repeat needs new evidence; it never blocks or changes a rule."""
    a = _echo_words(idea)
    if not a:
        return None
    R = (reviews or {}).get("reviews", reviews or {}) if isinstance(reviews, dict) else {}
    best = None
    for p in earlier or []:
        b = _echo_words(p.get("idea"))
        if not b:
            continue
        j = len(a & b) / len(a | b)
        if j >= bar and (best is None or j > best[0]):
            best = (j, p)
    if not best:
        return None
    p = best[1]
    st = ((R.get(p.get("id")) or {}).get("status") if isinstance(R, dict) else None) or p.get("status") or "pending"
    return {"id": p.get("id"), "date": p.get("date"), "status": st, "sim": round(best[0], 2)}


WEAK = "مش ثابت بعد التصحيح"


def draft_recheck(drafts, experiments):
    """2.99.3: does the evidence a draft rests on still hold? A draft built on one of Shady's experiments names it in
    quotes (or in exp_title); the experiments are re-run, and a later run can fall under the bar the multiple-testing
    correction sets (drop5: t -3.08 on 27 Dec, -2.99 on 30 Dec). For each such draft: that experiment's latest run and
    whether its strict verdict still stands. Information only (an extra trial for nothing): it changes no rule, no
    review and no list, it only tells Shady and the owner which drafts now rest on evidence that fell."""
    latest = {}
    for e in experiments or []:
        if isinstance(e, dict) and e.get("title") and e.get("verdict_strict"):
            latest[e["title"]] = e          # the list is in time order, so the last run wins
    out = {}
    for d in drafts or []:
        if not isinstance(d, dict) or not d.get("id"):
            continue
        m = re.search(r'"([^"]+)"', str(d.get("idea") or ""))
        e = latest.get(d.get("exp_title") or (m.group(1) if m else None))
        if not e:
            continue
        out[d["id"]] = {"date": e.get("date"), "n": e.get("n"), "t": e.get("t_eff", e.get("t")),
                        "strict": e["verdict_strict"], "holds": e["verdict_strict"] != WEAK}
    return out


def draft_ideas(st, log, key, today, max_new=2, reviews=None):
    """Ideas and observations from today's real work, written to st['drafts'] with status 'pending'.
    He proposes; he never applies. The reviewer (a Claude session every two days) judges each one."""
    drafts = st.setdefault("drafts", [])
    if any(d["date"] == today for d in drafts):
        return []
    facts = "\n".join(f"- {x['text']}" for x in log if x["kind"] in ("lesson", "review", "whatif", "experiment"))
    ex = st.get("experiments", [])[-1:] or []
    fallback = []
    for e in ex:
        if abs(e.get("t") or 0) >= 3:
            fallback.append({"idea": f"نستخدم \"{e['title']}\" كفلتر إضافي للدخول",
                             "why": f"التجربة طلعت {e['verdict']} ({e.get('diff_pct')}% فرق على {e['n']} حالة)",
                             "test": "نجرّبها كقواعد منافسة في الظل بدل ما نطبقها على طول", "exp_title": e["title"]})
    wi = [w for w in st.get("whatif", []) if w.get("status") in ("win", "loss")]
    if len(wi) >= 5:
        w = sum(1 for x in wi if x["status"] == "win")
        fallback.append({"idea": "ملاحظة عن الفرص اللي النظام بيسيبها",
                         "why": f"من {len(wi)} فرصة اتسابت، {w} كانت هتكسب و{len(wi) - w} كانت هتخسر" + independent_note(wi),
                         "test": "نراجع أسباب الرفض الأكتر تكرارًا"})
    new = fallback
    if key and facts:
        txt, m = _say(key, PERSONA + "ده اللي عملته واتعلمته النهارده فعلاً:\n" + facts +
                      "\nاقترح فكرة أو اتنين بالكتير لتحسين البرنامج أو ملاحظة مهمة لاحظتها. لكل واحدة رجّع JSON بس بالشكل ده:\n"
                      '[{"idea": "الفكرة في جملة", "why": "الدليل من الأرقام اللي فوق", "test": "إزاي نتأكد منها قبل ما نطبقها"}]'
                      "\nلو مفيش فكرة مبنية على دليل رجّع []. متقترحش حاجة مش مبنية على الأرقام دي." + _review_notes(st), "")
        if m != "template":
            try:
                a, b = txt.index("["), txt.rindex("]") + 1
                got = [x for x in json.loads(txt[a:b]) if isinstance(x, dict) and x.get("idea")]
                new = got or fallback
            except (ValueError, json.JSONDecodeError):
                new = fallback
    out = []
    for k, x in enumerate(new[:max_new]):
        d = {"id": f"{today}-{k + 1}", "date": today, "idea": str(x.get("idea", ""))[:240], "why": str(x.get("why", ""))[:300],
             "test": str(x.get("test", ""))[:240], "status": "pending"}
        if x.get("exp_title"):
            d["exp_title"] = str(x["exp_title"])[:120]
        e = draft_echo(d["idea"], drafts, reviews)
        if e:
            d["echo"] = e
        drafts.append(d)
        out.append(d)
    st["drafts"] = drafts[-60:]
    return out


def _review_notes(st):
    """What Claude's reviews of his earlier drafts taught him (engine/team.py keeps them in the shared memory)."""
    got = team.review_lessons(st)
    return ("\nاللي المراجعة قالته على أفكارك اللي فاتت، خد بالك منه:\n" + "\n".join(f"- {x}" for x in got)) if got else ""


def _say(key, prompt, fallback):
    if not key:
        return fallback, "template"
    try:
        t, m = news._call(key, prompt, search=False)
        t = (t or "").strip()
        return (t, m) if len(t) > 20 else (fallback, "template")
    except Exception:  # noqa: BLE001
        return fallback, "template"


PERSONA = ("إنت شادي، موظف تحليل صغير في برنامج إشارات للبورصة المصرية: طموح، بتحب السوق جدًا وبتتعلم كل يوم، "
           "بس منضبط وبتحترم الأرقام ومش بتتهور. اكتب بالعامية المصرية من غير أي كلمة إنجليزي. "
           "اعتمد على الحقايق اللي هتتقالك بس ومتخترعش أرقام.\n")


def diary_truth(st):
    """2.71.0: the recorded scoreboard, said in one line, so the diary is written against it: the language model wrote
    «مية في المية» and «عدت كلها بنجاح» on days when no idea had survived. Empty when nothing is recorded yet."""
    m, e = (st or {}).get("mind") or {}, (st or {}).get("era") or {}
    bits = []
    if isinstance(m.get("checked"), int):
        bits.append(f"من {m['checked']} فكرة اتفحصت فحص كامل فضل {int(m.get('stable') or 0)}")
    if isinstance(e.get("judged"), int):
        bits.append(f"ولما اتحكم من جديد على {e['judged']} فكرة بسعر حقيقي فضل {int(e.get('kept') or 0)}")
    f = m.get("forward") or {}
    if f.get("closed") and isinstance(f.get("avg_ret_pct"), (int, float)):
        bits.append(f"والصفقات الورقية {f['closed']} صفقة متوسطها {f['avg_ret_pct']:+.2f}%")
    if not bits:
        return ""
    return ("الحقيقة المسجلة لحد النهارده: " + "، ".join(bits) + ". متقولش إن حاجة نجحت أو اتثبتت أو «مية في المية» "
            "إلا لو الأرقام دي بتقول كده.\n")


_GLUED = re.compile(r"[\u0600-\u06FF][A-Za-z]|[A-Za-z][\u0600-\u06FF]")
_WORD = re.compile(r"[A-Za-z][A-Za-z.&-]*")


def latin_leak(text):
    """True when Arabic text carries English that a reader would trip on: a Latin word glued to Arabic letters, or a
    word that isn't a ticker or an acronym (all capitals, at most 6 letters, like RSI or EGX)."""
    if _GLUED.search(text or ""):
        return True
    return any(not (w.isupper() and len(w.strip(".&-")) <= 6) for w in _WORD.findall(text or ""))


def send_message(st, log, key, today, clock, act):
    """A short message to the owner when the day taught him something worth saying (at most one a day)."""
    worth = [x for x in log if x["kind"] in ("study", "experiment", "review") or (x["kind"] == "whatif" and "هتخسر" not in x["text"])]
    if worth and not any(m["date"] == today for m in st.get("messages", [])):
        facts_m = "\n".join(f"- {x['text']}" for x in worth)[:1500]
        msg, mm = _say(key, PERSONA + "ده أهم اللي عملته النهارده فعلاً:\n" + facts_m +
                       "\nابعت رسالة قصيرة لصاحب البرنامج (عربي) زي رسايل الواتساب: جملتين أو تلاتة، أهم حاجة اتعلمتها أو لاحظتها "
                       "وليه تهمه في فلوسه. من غير تحية طويلة، ومن غير توصية شراء أو بيع.", "")
        if msg and latin_leak(msg):   # a stray English word glued into the Arabic ("بDistinction"): ask once more, else stay quiet
            msg, mm = _say(key, PERSONA + "ده أهم اللي عملته النهارده فعلاً:\n" + facts_m +
                           "\nابعت رسالة قصيرة لصاحب البرنامج بالعامية المصرية بس، ممنوع أي كلمة إنجليزي، جملتين أو تلاتة.", "")
            if msg and latin_leak(msg):
                msg = ""
        if msg and mm != "template":
            st.setdefault("messages", []).append({"date": today, "at": clock[0].isoformat(timespec="minutes"), "text": msg[:500]})
            st["messages"] = st["messages"][-30:]
            act("message", "بعتلك رسالة", 0, "desk")


def _brains(st):
    """Running total of answers from each Google model family (Gemini thinks, Gemma checks and fills in)."""
    b = st.setdefault("brains", {"gemini": 0, "gemma": 0, "gemma_fallback": 0})
    for k, v in news.USED.items():
        b[k] = b.get(k, 0) + v
        news.USED[k] = 0


def live(out_dir, sig, journal, dfs, feed, now=None, key=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    key = (key if key is not None else os.environ.get("GEMINI_API_KEY", "")).strip()
    path = os.path.join(out_dir, "employee.json")
    try:
        with open(path, encoding="utf-8") as f:
            st = json.load(f)
    except Exception:  # noqa: BLE001
        st = {"born": now.date().isoformat(), "xp": 0, "counts": {}, "notebook": [], "experiments": [], "reviews": [], "whatif": []}
    today = now.date().isoformat()
    same_day = (st.get("today") or {}).get("date") == today
    # the daily routine is done once the day's diary is written (study rounds earlier in the day don't count)
    again = same_day and any(x.get("kind") == "diary" for x in (st.get("today") or {}).get("log", [])) \
        and not os.environ.get("EMPLOYEE_FORCE")
    log = list((st.get("today") or {}).get("log", [])) if same_day else []
    clock, t0 = [now], time.monotonic()
    for x in log:   # a log written by the old fake clock (3 min per step) could run past real time: no future times
        try:
            if dt.datetime.fromisoformat(x["t"]) > now:
                x["t"] = now.isoformat(timespec="minutes")
        except (KeyError, ValueError, TypeError):
            pass

    def act(kind, text, xp=0, place="desk"):
        # the real time of each step (never a made-up one): the session start plus the time really spent
        clock[0] = max(clock[0], now + dt.timedelta(seconds=time.monotonic() - t0))
        log_push(log, {"t": clock[0].isoformat(timespec="minutes"), "kind": kind, "place": place, "text": text, "xp": xp})
        st["xp"] = st.get("xp", 0) + xp
        st.setdefault("counts", {})[kind] = st["counts"].get(kind, 0) + 1

    if again:   # the daily routine is done; another session today is study only (new topics, new XP)
        act("wake", "قعد يذاكر تاني", 0, "door")
        try:
            shady_mind.study(st, key, dfs, act, today, sig=sig)
            shady_mind.tour(st, key, sig, act, today)
        except Exception as e:  # noqa: BLE001
            act("search_fail", f"جلسة المذاكرة وقفت ({type(e).__name__})", 0, "shelf")
        send_message(st, log, key, today, clock, act)
        st["today"] = {"date": today, "log": log[-100:]}
        st["level"], st["traits"] = level(st["xp"]), traits(st)
        st["last_run"] = now.isoformat(timespec="seconds")
        _brains(st)
        with open(path, "w", encoding="utf-8") as f:
            safejson.dump(st, f, ensure_ascii=False, indent=1)
        return st
    act("wake", "صحي وفتح ملف السوق بتاع النهارده", 0, "door")
    # 1) study the day's headlines
    # only headlines he hasn't read before: no experience points for re-reading old news on a quiet day
    seen = set(st.get("seen_heads", []))
    fresh = [h for h in ((feed or {}).get("items") or []) if h.get("k") and h["k"] not in seen
             and (h.get("at") or "")[:10] >= (now.date() - dt.timedelta(days=2)).isoformat()]
    items = ([h for h in fresh if h.get("s") or h.get("ev")] or fresh)[:12]
    st["seen_heads"] = (st.get("seen_heads", []) + [h["k"] for h in items])[-600:]
    for h in items:
        act("headline", f"قرا: {h.get('t', '')[:80]}", XP["headline"], "shelf")
    if items:
        heads = "\n".join(f"- {(h.get('s') or 'السوق').replace('.CA', '')}: {h.get('t', '')}" for h in items)
        txt, _ = _say(key, PERSONA + "دي عناوين أخبار النهارده:\n" + heads +
                      "\nطلّع منها درس أو اتنين بس للمتداول (كل درس سطر واحد يبدأ بـ - ). لو مفيش درس مفيد قول - مفيش درس جديد النهارده.",
                      f"- قريت {len(items)} خبر النهارده؛ أهمهم عن {', '.join(sorted({(h.get('s') or 'السوق').replace('.CA', '') for h in items})[:4])}.")
        for line in [x.strip(" -•*") for x in txt.splitlines() if x.strip().startswith(("-", "•", "*"))][:2]:
            line, how = shady_mind.script_guard(line)   # 2.29.3: no stray Thai/Hebrew word in the notebook
            if how != "ok":
                rc = st.setdefault("brain_checks", {"gemma": 0, "gemini": 0, "fixed": 0})
                rc["script"] = int(rc.get("script") or 0) + 1
            if how == "broken" or not line:
                continue
            st["notebook"].append({"date": today, "from": "الأخبار", "lesson": line[:220]})
            act("lesson", f"كتب في الكشكول: {line[:90]}", XP["lesson"], "desk")
    # 1b) his own study: topics he chose (or you taught him), researched on the open web with sources
    try:
        shady_mind.tour(st, key, sig, act, today)
        shady_mind.study(st, key, dfs, act, today, sig=sig)
    except Exception as e:  # noqa: BLE001 - a bad study day must not lose the rest of his work
        act("search_fail", f"جلسة المذاكرة وقفت ({type(e).__name__})", 0, "shelf")
    # 2) review closed trades
    since = st.get("last_run", "0000")[:10]
    for p in _closed_since(journal or {}, since)[:6]:
        res = f"{p['symbol'].replace('.CA', '')} ({p['book']}): {jr.REASON_AR.get(p.get('exit_reason'), '')} {p.get('ret', 0):+.2f}% بعد {p.get('days')} جلسة"
        st["reviews"].append({"date": today, "text": res, "ret": p.get("ret")})
        act("review", f"راجع صفقة: {res}", XP["review"], "board")
    # 3) what if I had entered
    for w in track_whatif(st, sig, dfs, today)[:8]:
        if w["status"] == "skipped":
            txt = f"{w['symbol'].replace('.CA', '')}: كانت هتتلغي (السعر ما نزلش لحد الدخول)"
        else:
            txt = f"{w['symbol'].replace('.CA', '')}: لو كنت دخلتها كانت {'هتكسب' if w['status'] == 'win' else 'هتخسر'} {w.get('ret', 0):+.2f}% — النظام سابها عشان {w.get('why_not', '')[:60]}"
        w["lesson"] = txt
        act("whatif", txt, XP["whatif"], "screen")
    # 4) one side experiment a day (rotating), only when there is price history
    if dfs:
        done = {e["key"] for e in st["experiments"][-len(EXPERIMENTS):]}
        nxt = next((e for e in EXPERIMENTS if e[0] not in done), EXPERIMENTS[len(st["experiments"]) % len(EXPERIMENTS)])
        act("experiment_start", f"بدأ تجربة: {nxt[1]}", 0, "board")
        r = run_experiment(*nxt, dfs)
        if r:
            r["date"] = today
            st["experiments"].append(r)
            msg = (f"نتيجة التجربة: {r['verdict']} ({r.get('diff_pct')}% عن السوق في نفس الأيام، على {r['n']} حالة)"
                   if r.get("avg_pct") is not None else f"نتيجة التجربة: {r['verdict']}")
            act("experiment", msg, XP["experiment"], "board")
            st["notebook"].append({"date": today, "from": "تجربة", "lesson": f"{r['title']} → {r['verdict']}"
                                   + (f" ({r['verdict_strict']})" if r.get("verdict_strict") else "")})
    # 5) ideas go to the draft, never into the rules: Claude reviews the draft every two days
    try:   # 2.98.19: Claude's reviews, so a draft that repeats an answered one says so (information only)
        with open(os.path.join(out_dir, "employee_reviews.json"), encoding="utf-8") as f:
            revs = json.load(f)
    except (OSError, ValueError):
        revs = None
    ideas = draft_ideas(st, log, key, today, reviews=revs)
    st["draft_checks"] = draft_recheck(st.get("drafts"), st.get("experiments"))
    fell = [k for k, v in st["draft_checks"].items() if not v["holds"]]
    if fell:
        act("recheck", f"راجع دليل مسوداته: {len(fell)} من {len(st['draft_checks'])} مسودة مبنية على تجربة ما بقتش ثابتة بعد التصحيح", 0, "desk")
    for i in ideas:
        act("draft", f"كتب فكرة في المسودة: {i['idea'][:90]}", XP["lesson"], "desk")
        if i.get("echo"):
            act("echo", f"لاحظ إنها شبه مسودة {i['echo']['date']} ({ECHO_AR.get(i['echo']['status'], 'لسه بتتراجع')})، "
                         "فمحتاجة دليل جديد قبل ما تتراجع تاني", 0, "desk")
    send_message(st, log, key, today, clock, act)
    # 5) diary
    lv = level(st["xp"])
    facts = "\n".join(f"- {x['text']}" for x in log if x["kind"] not in ("wake", "headline"))[:2500] or "- يوم هادي"
    diary, model = _say(key, PERSONA + diary_truth(st) + f"إنت مستواك دلوقتي {lv['title']}. ده اللي عملته النهارده فعلاً:\n{facts}\n"
                        "اكتب يومياتك في 3 لـ 4 جمل بصيغة المتكلم: اتعلمت إيه، وإيه اللي فاجئك، وهتركز على إيه بكرة.",
                        f"النهارده قريت {sum(1 for x in log if x['kind'] == 'headline')} خبر وعملت تجربة. لسه بتعلم، وبكرة هكمّل.")
    act("diary", "كتب يومياته", 0, "bed")
    st["diary"] = ([{"date": today, "text": diary[:900], "model": model}] + [d for d in st.get("diary", []) if d["date"] != today])[:30]
    st["today"] = {"date": today, "log": log[-100:]}
    st["notebook"] = st["notebook"][-80:]
    st["experiments"] = st["experiments"][-40:]
    st["reviews"] = st["reviews"][-40:]
    st["level"] = lv
    st["traits"] = traits(st)
    st["last_run"] = now.isoformat(timespec="seconds")
    _brains(st)
    with open(path, "w", encoding="utf-8") as f:
        safejson.dump(st, f, ensure_ascii=False, indent=1)
    return st


ROUND_GAP_MIN = 15     # 2.29.0 (the owner: no limit on their learning): a study round every heartbeat (every 15 minutes)
ROUND_TOPICS = 2       # 2.29.0: two topics a round (was one)


def _context(dfs):
    """The market around each stock (engine/context.py), built once per set of prices so every idea can use it."""
    try:
        from . import context
        context.use(dfs or {})
    except Exception:  # noqa: BLE001 - without it the ideas just find no cases for those features
        pass


def work_round(out_dir, sig, dfs, now=None, key=None, force=False, forward=None, reviews=None, ideas=None):
    """One study round inside his working hours (engine/shifts.py): a topic from his queue (the advanced one
    about candles and heavier methods once the basics are done), tested on history when it gives a testable idea.
    Rest breaks and the night are skipped. Returns the employee state, or None when this is not a round."""
    now = now or dt.datetime.now(dt.timezone.utc)
    key = (key if key is not None else os.environ.get("GEMINI_API_KEY", "")).strip()
    sh = shifts.state(now)
    if sh["state"] != "work" and not force:
        return None
    path = os.path.join(out_dir, "employee.json")
    try:
        with open(path, encoding="utf-8") as f:
            st = json.load(f)
    except Exception:  # noqa: BLE001
        st = {"born": now.date().isoformat(), "xp": 0, "counts": {}, "notebook": [], "experiments": [], "reviews": [], "whatif": []}
    today = now.date().isoformat()
    meta = st.setdefault("shift", {})
    try:
        last = dt.datetime.fromisoformat(meta["last_round"]) if meta.get("last_round") else None
    except (ValueError, TypeError):
        last = None
    if last and not force and (now - last) < dt.timedelta(minutes=ROUND_GAP_MIN):
        return None
    same_day = (st.get("today") or {}).get("date") == today
    log = list((st.get("today") or {}).get("log", [])) if same_day else []
    clock, t0 = [now], time.monotonic()

    def act(kind, text, xp=0, place="desk"):
        clock[0] = max(clock[0], now + dt.timedelta(seconds=time.monotonic() - t0))
        log_push(log, {"t": clock[0].isoformat(timespec="minutes"), "kind": kind, "place": place, "text": text, "xp": xp})
        st["xp"] = st.get("xp", 0) + xp
        st.setdefault("counts", {})[kind] = st["counts"].get(kind, 0) + 1

    if meta.get("date") != today or meta.get("block") != sh["block"]:
        first = meta.get("date") != today
        act("shift", f"بدأ وردية {sh['block']} ({sh['from']} - {sh['until']})" + ("" if first else " بعد نص ساعة راحة"), 0, "door")
        if meta.get("date") != today:
            meta["rounds_today"] = 0
    _context(dfs)
    shadia.read_handoff(st, act)   # he continues from what Shadia left in the night
    shady_mind.topup(st)
    try:
        if sig:
            shady_mind.tour(st, key, sig, act, today)
        shady_mind.study(st, key, dfs, act, today, max_topics=ROUND_TOPICS, sig=sig, now_iso=now.isoformat(timespec="seconds"))
    except Exception as e:  # noqa: BLE001 - a bad round must not lose the day
        act("search_fail", f"الجولة وقفت ({type(e).__name__})", 0, "shelf")
    try:   # 1.3.0: Rashid's view of today's stocks (Shady's factor lab runs at night, on the whole history)
        _today_view(st, dfs, act, today)
    except Exception as e:  # noqa: BLE001
        act("search_fail", f"رشيد: أسهم النهارده وقفت ({type(e).__name__})", 0, "screen")
    try:   # the team: his stand-up, Claude's reviews, what really happened, and his challenge of what she cleared
        team.day_round(st, dfs, sig, act, today, now.isoformat(timespec="seconds"), level(st["xp"])["n"], reviews=reviews, ideas=ideas)
    except Exception as e:  # noqa: BLE001 - the team's talk must never cost the round
        act("search_fail", f"اجتماع الفريق وقف ({type(e).__name__})", 0, "desk")
    _labs(st, out_dir, today, now.isoformat(timespec="seconds"), act)
    try:   # سليم, the designer: audits the app, one tested small change at most, proposals, one design study a day
        designer.round_(st, out_dir, today, now.isoformat(timespec="seconds"), act, key)
    except Exception as e:  # noqa: BLE001 - his round must never cost the day
        act("search_fail", f"سليم: الفحص وقف ({type(e).__name__})", 0, "desk")
    st["mind"] = shadia.mind(st, forward)
    st["shadia_profile"] = shadia.profile(st, forward)
    st["caps"] = shadia.caps(level(st["xp"])["n"])
    meta.update(date=today, block=sh["block"], last_round=now.isoformat(timespec="seconds"),
                rounds_today=int(meta.get("rounds_today", 0)) + 1, rounds_total=int(meta.get("rounds_total", 0)) + 1)
    st["today"] = {"date": today, "log": log[-100:]}
    st["level"], st["traits"] = level(st["xp"]), traits(st)
    st["notebook"] = st.get("notebook", [])[-80:]
    st["experiments"] = st.get("experiments", [])[-40:]
    _brains(st)
    with open(path, "w", encoding="utf-8") as f:
        safejson.dump(st, f, ensure_ascii=False, indent=1)
    return st


def _labs(st, out_dir, today, now_iso, act):
    """2.70.0: what Nader's execution lab and Rashid's map of the forecast found (engine/council.read_labs)."""
    try:
        council.read_labs(st, out_dir, today, now_iso, act)
        team.refresh(st)
    except Exception as e:  # noqa: BLE001
        act("search_fail", f"المعامل: القراية وقفت ({type(e).__name__})", 0, "desk")


def _today_view(st, dfs, act, today):
    """Rashid: which of today's stocks the confirmed factors and the cleared ideas point at (information only)."""
    from . import alpha_lab
    v = alpha_lab.today_stocks(st, dfs, today)
    if v and (v["factors"] or v["ideas"]):
        n = sum(len(f["top"]) for f in v["factors"]) + sum(i["n"] for i in v["ideas"])
        nf, ni = len(v["factors"]), len(v["ideas"])
        fa = "عامل ثابت واحد" if nf == 1 else "عاملين ثابتين" if nf == 2 else f"{nf} عوامل ثابتة"
        ia = "فكرة واحدة" if ni == 1 else "فكرتين" if ni == 2 else f"{ni} أفكار" if ni <= 10 else f"{ni} فكرة"
        act("today_stocks", f"رشيد: بص على أسهم آخر يوم تداول ({v['day']})، {fa} و{ia} بيشاوروا على {n} سهم (معلومة مش ترشيح)", 2, "board")
    return v


NIGHT_GAP_MIN = 25     # 2.29.0: was 45
DAY_GAP_MIN = 60       # 2.32.0: Shady works 10:00-22:00 without breaks, so Shadia checks his ideas once an hour beside him


def track_round(out_dir, now=None, force=False):
    """2.92.0: the owner's second track. The choice he sent from the app is read first; on the second track a round is the next few questions on
    the picks of فيلدي and مقارناتي (engine/pickstudy.py) in place of the usual study. Returns the state when it did such a round, else None and
    the usual round follows: he is on the first track, there is no table yet, or every question was asked."""
    from . import pickstudy
    now = now or dt.datetime.now(dt.timezone.utc)
    path, root = os.path.join(out_dir, "employee.json"), os.path.dirname(os.path.abspath(out_dir))
    try:
        with open(path, encoding="utf-8") as f:
            st = json.load(f)
    except Exception:  # noqa: BLE001
        return None
    today, sh = now.date().isoformat(), shifts.state(now)
    log = list((st.get("today") or {}).get("log", [])) if (st.get("today") or {}).get("date") == today else []

    def act(kind, text, xp=0, place="board"):
        log_push(log, {"t": now.isoformat(timespec="minutes"), "kind": kind, "place": place, "text": text, "xp": xp})
        st["xp"] = st.get("xp", 0) + xp
    was, seen = dict(st.get("track") or {}), len(st.get("taught_ids") or [])
    if os.environ.get("GEMINI_API_KEY", "").strip():   # live runs only
        try:
            shady_mind.take_inbox(st, today, act)
        except Exception:  # noqa: BLE001 - the inbox is a bonus
            pass
    st.setdefault("track", {"k": 2, "at": today, "by": "chat"})   # he asked for it in the chat on 29 Dec 2026
    new = []
    if st["track"]["k"] == 2:
        sp = os.path.join(out_dir, "pickstudy.json")
        try:
            with open(sp, encoding="utf-8") as f:
                ps = json.load(f)
        except Exception:  # noqa: BLE001
            ps = None
        tab = pickstudy.load(os.path.join(root, "data", "pick_history.json.gz")) if pickstudy.left(ps) else None
        if tab:
            ps, new = pickstudy.step(ps, tab, now.isoformat(timespec="minutes"))
            for r in new:
                act("team", pickstudy.say(r), 5)
            if not pickstudy.left(ps):
                act("team", f"رشيد: خلصنا الـ{len(pickstudy.ASK)} سؤال على اختيارات فيلدي ومقارناتي، وراجعين للشغل العادي لحد ما ييجي جديد", 5)
            with open(sp, "w", encoding="utf-8") as f:
                safejson.dump(ps, f, ensure_ascii=False, separators=(",", ":"))
    if not new and st["track"] == was and len(st.get("taught_ids") or []) == seen:
        return None
    if new:
        meta = st.setdefault("shift" if sh["state"] == "work" else "shadia", {})
        meta["last_round"] = now.isoformat(timespec="seconds")
    st["today"] = {"date": today, "log": log[-100:]}
    with open(path, "w", encoding="utf-8") as f:
        safejson.dump(st, f, ensure_ascii=False, indent=1)
    return st if new else None


def shadia_due(out_dir, now=None):
    """2.32.0: is Shadia's hourly daytime round due (Shady works 10:00-22:00 without breaks now)?"""
    now = now or dt.datetime.now(dt.timezone.utc)
    try:
        with open(os.path.join(out_dir, "employee.json"), encoding="utf-8") as f:
            last = (json.load(f).get("shadia") or {}).get("last_round")
        return not last or (now - dt.datetime.fromisoformat(last)) >= dt.timedelta(minutes=DAY_GAP_MIN)
    except Exception:  # noqa: BLE001
        return False


def night_round(out_dir, dfs, now=None, force=False, forward=None, sig=None, ideas=None):
    """Shadia's round: while Shady rests or sleeps (outside his work blocks) she checks his ideas and scans candle
    shapes, then leaves him the handoff note. Returns the state, or None when it is not her time or too soon."""
    now = now or dt.datetime.now(dt.timezone.utc)
    sh = shifts.state(now)
    day = sh["state"] == "work" and not force   # 2.32.0: she also works while he does, once an hour (his breaks are gone)
    path = os.path.join(out_dir, "employee.json")
    try:
        with open(path, encoding="utf-8") as f:
            st = json.load(f)
    except Exception:  # noqa: BLE001
        return None      # nothing of his to continue from yet
    meta = st.setdefault("shadia", {})
    try:
        last = dt.datetime.fromisoformat(meta["last_round"]) if meta.get("last_round") else None
    except (ValueError, TypeError):
        last = None
    if last and not force and (now - last) < dt.timedelta(minutes=DAY_GAP_MIN if day else NIGHT_GAP_MIN):
        return None
    today = now.date().isoformat()
    same_day = (st.get("today") or {}).get("date") == today
    log = list((st.get("today") or {}).get("log", [])) if same_day else []
    clock, t0 = [now], time.monotonic()

    def act(kind, text, xp=0, place="desk"):
        clock[0] = max(clock[0], now + dt.timedelta(seconds=time.monotonic() - t0))
        log_push(log, {"t": clock[0].isoformat(timespec="minutes"), "kind": kind, "place": place, "text": ("شاديه: " + text) if kind.startswith(("shadia", "scan", "promote")) else text, "xp": xp})
        st["xp"] = st.get("xp", 0) + xp
        st.setdefault("counts", {})[kind] = st["counts"].get(kind, 0) + 1

    _context(dfs)
    now_iso, lv = now.isoformat(timespec="seconds"), level(st["xp"])["n"]
    if os.environ.get("GEMINI_API_KEY", "").strip():   # live runs only (as in his day rounds): tasks for the night team
        try:
            shady_mind.take_inbox(st, today, act)
        except Exception:  # noqa: BLE001 - the inbox is a bonus
            pass
    try:   # his evening note to her, her replies to his challenges, her load for tonight
        team.night_open(st, lv, today, now_iso)
    except Exception as e:  # noqa: BLE001
        act("search_fail", f"شاديه: اجتماع الفريق وقف ({type(e).__name__})", 0, "desk")
    try:
        shadia.round_(st, dfs, act, today, lv, now_iso=now_iso)
    except Exception as e:  # noqa: BLE001 - a bad night round must not corrupt his file
        act("search_fail", f"شاديه: الجولة وقفت ({type(e).__name__})", 0, "shelf")
    try:   # 1.3.0: Shady's factor lab (WorldQuant 101 judged the alphalens way) runs here, on the whole history the night
        # reads (his day rounds read two, too short to judge a factor on dates it never saw); Yusuf's formula miner,
        # once a night; and Rashid's view of today's stocks
        from . import alpha_lab
        alpha_lab.factor_round(st, dfs, act, today, k=alpha_lab.NIGHT_FACTORS)
        alpha_lab.miner_night(st, dfs, act, today)
        _today_view(st, dfs, act, today)
    except Exception as e:  # noqa: BLE001
        act("search_fail", f"يوسف: منقّب المعادلات وقف ({type(e).__name__})", 0, "screen")
    try:
        team.night_close(st, sig, today, now_iso, ideas=ideas, dfs=dfs, level_n=lv, act=act)
    except Exception as e:  # noqa: BLE001
        act("search_fail", f"شاديه: اجتماع الفريق وقف ({type(e).__name__})", 0, "desk")
    _labs(st, out_dir, today, now_iso, act)
    try:   # سليم works nights too, without the model: the audit, his small tested changes and proposals
        designer.round_(st, out_dir, today, now_iso, act, None)
    except Exception as e:  # noqa: BLE001
        act("search_fail", f"سليم: الفحص وقف ({type(e).__name__})", 0, "desk")
    st["mind"] = shadia.mind(st, forward)
    st["shadia_profile"] = shadia.profile(st, forward)
    st["caps"] = shadia.caps(level(st["xp"])["n"])
    st["level"], st["traits"] = level(st["xp"]), traits(st)
    st["today"] = {"date": today, "log": log[-100:]}
    with open(path, "w", encoding="utf-8") as f:
        safejson.dump(st, f, ensure_ascii=False, indent=1)
    return st

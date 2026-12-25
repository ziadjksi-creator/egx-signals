"""The program looking after itself: check, repair, and learn from what it has collected.

Runs daily after the close. Three jobs, in order:

1. CHECK   - is the pipeline healthy? (fresh bars, enough stocks, workflows producing output, alerts sane)
2. REPAIR  - the failures it can fix on its own: drop poisoned cache entries, re-fetch, prune dead symbols
3. LEARN   - measure what actually happened, from data the program itself collected:
             * every news event type -> what the stock did over the next 1/5/10 sessions, against the market
             * predicted confidence -> what those trades really returned (calibration)
             * company names the press uses that the matcher still misses

What it never does is change a trading rule on its own. Re-tuning entries, stops, targets or filters against
the same history is how a backtest starts lying, and it is the user's money. Everything learned here is
written to docs/learned.json for the page to show, and anything that would change a rule is reported, not applied.
"""
import datetime as dt
import glob
import gzip
import json
import os
import re
import sys

import numpy as np

from engine import employee, employee_life, agency, data, fair
from engine import safejson
from engine import journal as jr

ROOT = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(ROOT, "docs")
LIB = os.path.join(ROOT, "data", "library")
CACHE = os.path.join(ROOT, ".cache", "prices")
HOLDS = (1, 5, 10)
MIN_N = 20              # below this, a number is noise and is shown as "not enough yet"
STALE_CACHE_DAYS = 45


def _load(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return default


def check(sig, bt):
    """Everything that could be wrong, in the user's words. Each problem says whether the program can fix it."""
    problems, today = [], jr.cairo_today()
    if not sig:
        return [{"what": "ملف الإشارات مش موجود", "fix": "no"}], {}
    h = sig.get("health") or {}
    gen = sig.get("generated_at", "")[:10]
    age = (today - dt.date.fromisoformat(gen)).days if gen else None
    if age is not None and age >= 2:
        problems.append({"what": f"آخر تشغيلة للإشارات من {age} يوم", "fix": "no"})
    # a weekend is not stale data: count EGX sessions missed when the server sent them, else calendar days
    if h.get("stale_sessions") is not None:
        if h["stale_sessions"] >= 2:
            problems.append({"what": f"أسعار آخر {h['stale_sessions']} جلسات تداول ما وصلتش", "fix": "no"})
    elif (h.get("stale_days") or 0) >= 4:
        problems.append({"what": f"آخر أسعار من {h['stale_days']} يوم", "fix": "no"})
    if h.get("asked") and h.get("failed", 0) > max(8, 0.15 * h["asked"]):
        problems.append({"what": f"{h['failed']} سهم من {h['asked']} ما وصلتش أسعارهم", "fix": "cache"})
    if sig.get("errors") and len([e for e in sig["errors"] if "from TradingView" not in e and "from cache" not in e and ": adjusted " not in e]) > 10:
        problems.append({"what": "أخطاء كتير في تشغيلة الإشارات", "fix": "no"})
    if bt:
        rc = bt.get("run_check") or {}
        if rc.get("alarm"):
            problems.append({"what": "نتيجة الاختبار اتحركت من غير سبب واضح", "fix": "no"})
    feed = _load(os.path.join(DOCS, "news_feed.json")) or {}
    if feed.get("fetched_at"):
        fa = dt.datetime.fromisoformat(feed["fetched_at"])
        hrs = (dt.datetime.now(dt.timezone.utc) - fa).total_seconds() / 3600
        if hrs > 24:
            problems.append({"what": f"الأخبار واقفة من {hrs:.0f} ساعة", "fix": "no"})
    return problems, h


def repair(problems):
    """Only safe, reversible repairs: throw away cached prices that are too old to be trusted, so the next
    run re-downloads instead of quietly working on stale bars."""
    done = []
    if any(p["fix"] == "cache" for p in problems) and os.path.isdir(CACHE):
        cut = dt.datetime.now().timestamp() - STALE_CACHE_DAYS * 86400
        dropped = 0
        for f in glob.glob(os.path.join(CACHE, "*.csv.gz")):
            if os.path.basename(f).startswith("_"):
                continue
            try:
                if os.path.getmtime(f) < cut:
                    os.remove(f)
                    dropped += 1
            except OSError:
                pass
        if dropped:
            done.append(f"مسحت {dropped} نسخة أسعار قديمة عشان تتحمل من الأول")
    return done


def roll_up_library(today=None):
    """Days of past months are finished: gzip each once (the reader takes both forms), so the working tree
    stays small while git keeps one compressed copy per day instead of one per 15-minute run."""
    month = (today or jr.cairo_today()).strftime("%Y/%m")
    done = 0
    for f in glob.glob(os.path.join(LIB, "**", "*.jsonl"), recursive=True):
        rel = os.path.relpath(f, LIB).replace(os.sep, "/")
        if rel.startswith(month):
            continue
        with open(f, "rb") as src, gzip.open(f + ".gz", "wb") as dst:
            dst.write(src.read())
        os.remove(f)
        done += 1
    return done


def _library():
    """Every stored headline, once each (old days were .jsonl.gz with repeats, new days are plain .jsonl)."""
    rows, seen = [], set()
    files = glob.glob(os.path.join(LIB, "**", "*.jsonl.gz"), recursive=True) + glob.glob(os.path.join(LIB, "**", "*.jsonl"), recursive=True)
    for f in sorted(files):
        try:
            with (gzip.open(f, "rt", encoding="utf-8") if f.endswith(".gz") else open(f, encoding="utf-8")) as fh:
                for line in fh:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    k = r.get("k") or (r.get("t"), r.get("at"))
                    if k in seen:
                        continue
                    seen.add(k)
                    rows.append(r)
        except OSError:
            continue
    return rows


def event_study(rows, dfs):
    """What a stock actually did after each kind of news, measured against the market the same days.

    Entry is the average price of the session after the headline (2.69.0: the feed's open is yesterday's close on most days, a price
    from before the news), so it is a result the user could have had. The market leg is
    the equal-weight average of every stock that day, which takes the whole market's move out."""
    if not dfs:
        return {"events": [], "note": "مفيش أسعار"}
    mkt = {}
    for h in HOLDS:
        rets = {}
        for df in dfs.values():
            o, c = fair.price(df).to_numpy(float), df["close"].to_numpy(float)
            for i in range(len(df) - h - 1):
                if o[i + 1] > 0:
                    rets.setdefault(df.index[i].date(), []).append(c[i + h] / o[i + 1] - 1)
        mkt[h] = {d: float(np.mean(v)) for d, v in rets.items() if len(v) >= 10}
    by = {}
    for r in rows:
        s, ev, at = r.get("s"), r.get("ev"), r.get("at")
        if not s or not ev or not at or s not in dfs:
            continue
        try:
            day = dt.datetime.fromisoformat(at).date()
        except ValueError:
            continue
        df = dfs[s]
        idx = [i for i, t in enumerate(df.index) if t.date() >= day]
        if not idx:
            continue
        i = idx[0]
        for h in HOLDS:
            if i + h >= len(df):
                continue
            entry = float(fair.price(df.iloc[i + 1:i + 2]).iloc[0])
            if not entry:
                continue
            ret = float(df["close"].iloc[i + h]) / entry - 1
            m = mkt[h].get(df.index[i].date())
            if m is None:
                continue
            by.setdefault((ev, h), []).append((ret - m) * 100)
    out = []
    for ev in sorted({k[0] for k in by}):
        row = {"event": ev}
        for h in HOLDS:
            v = by.get((ev, h), [])
            row[f"d{h}"] = {"n": len(v), "avg": round(float(np.mean(v)), 2) if v else None,
                            "win": round(float(np.mean([x > 0 for x in v]) * 100), 1) if v else None,
                            "enough": len(v) >= MIN_N}
        out.append(row)
    return {"events": out, "min_n": MIN_N, "headlines": len(rows)}


def calibration(journal):
    """Did the confidence shown on the card mean anything in real paper trades?"""
    closed = [p for p in (journal or {}).get("positions", []) if p.get("status") in ("win", "loss") and p.get("ret") is not None]
    buckets = {"أقل من 45": [], "45-55": [], "55+": []}
    for p in closed:
        c = (p.get("at_entry") or {}).get("conf")
        if c is None:
            continue
        buckets["أقل من 45" if c < 45 else "45-55" if c < 55 else "55+"].append(p["ret"])
    rows = [{"band": k, "n": len(v), "avg": round(float(np.mean(v)), 2) if v else None,
             "win": round(float(np.mean([x > 0 for x in v]) * 100), 1) if v else None} for k, v in buckets.items()]
    return {"closed": len(closed), "rows": rows, "enough": len(closed) >= MIN_N, "min_n": MIN_N}


QUOTED = re.compile(r"[«\"'“”]([^»\"'“”]{4,40})[»\"'“”]")
# a quoted phrase is only a candidate company when the headline is about a company doing something
ACTS = ("تعلن", "أعلنت", "تحقق", "حققت", "توزع", "أرباح", "نتائج", "رأسمال", "رأس المال", "سهم", "أسهم",
        "تستحوذ", "استحواذ", "صفقة", "تطرح", "طرح", "مجلس الإدارة", "عمومية")
NOT_A_COMPANY = ("المركزي", "الرقابه الماليه", "البورصه", "الحكومه", "الشورت سيلينج", "الشورت سيلينغ",
                 "شورت سيلينج", "egx", "صندوق النقد", "الفيدرالي", "التحول الاقتصادي")


def name_candidates(rows, idx, universe):
    """Company names the press keeps using that the matcher still does not know. Collected, counted and
    reported - never added on their own, because a wrong name would tie a stock to someone else's news."""
    known = {n for n, _ in idx}
    seen = {}
    for r in rows[-4000:]:
        t = r.get("t") or ""
        if r.get("s") or agency.match(t, idx, universe):
            continue
        tn = agency._norm(t)
        if not any(agency._norm(a_) in tn for a_ in ACTS):
            continue
        for m in QUOTED.findall(t):
            k = agency._norm(m)
            if len(k) >= 4 and k not in known and not k.isdigit() and not any(agency._norm(x) in k for x in NOT_A_COMPANY):
                seen[k] = seen.get(k, 0) + 1
    return [{"name": k, "seen": v} for k, v in sorted(seen.items(), key=lambda x: -x[1]) if v >= 2][:12]


def diary(out, prev, sig, bt, adjusted):
    """One readable Arabic entry per run in data/learning_log.md: what the program checked, fixed and learned.
    Only facts measured this run; nothing in here changes a trading rule."""
    prev = prev or {}
    day = out["at"][:10]
    L = [f"\n## {day} (الإصدار {out['version']})"]
    if out["problems"]:
        L.append("- مشاكل لقاها: " + "، ".join(p["what"] for p in out["problems"]))
    else:
        L.append("- فحص البيانات والتشغيل: سليم.")
    if out["repaired"]:
        L.append("- صلّح لوحده: " + "، ".join(map(str, out["repaired"])))
    if adjusted:
        L.append(f"- أسهم منحة/تجزئة اتعدّلت في الأسعار ({len(adjusted)}): " + "، ".join(adjusted[:12]))
    ev = out["events"].get("events") or []
    L.append(f"- مكتبة الأخبار: {out['events'].get('headlines', 0)} خبر. " +
             (f"أنواع أخبار ليها أثر مقاس: {len(ev)}." if ev else f"لسه مفيش نوع خبر وصل {out['events'].get('min_n')} مرة عشان نحكم على أثره."))
    old = {c["name"] for c in prev.get("name_candidates", [])}
    new = [c["name"] for c in out["name_candidates"] if c["name"] not in old]
    if new:
        L.append("- أسماء شركات جديدة ظهرت في الأخبار ومش متربطة بسهم: " + "، ".join(new[:8]))
    cal = out["calibration"]
    L.append(f"- الصفقات الورقية المقفولة: {cal['closed']} من {cal['min_n']} المطلوبين لأول حكم.")
    sh = ((sig or {}).get("journal") or {}).get("shadow") or {}
    if sh:
        L.append(f"- دفتر الظل: {sh.get('open', 0)} مفتوحة، {sh.get('closed', 0)} مقفولة"
                 + (f"، نسبة كسب {sh['win_rate_pct']}%" if sh.get("win_rate_pct") is not None else "") + ".")
    s_ = dict((bt or {}).get("system") or {})
    lk = (bt or {}).get("luck") or {}
    if lk.get("cagr_median") is not None:   # the realistic number (luck median), not one trade sequence
        s_["cagr_pct"], s_["max_drawdown_pct"] = lk["cagr_median"], lk.get("dd_median", s_.get("max_drawdown_pct"))
    if s_.get("cagr_pct") is not None:
        line = (f"- آخر بحث: عائد سنوي واقعي {s_['cagr_pct']}%"
                + (f" (من {lk['cagr_p10']}% لـ {lk['cagr_p90']}%)" if lk.get("cagr_p10") is not None else "")
                + f"، أقصى هبوط {s_.get('max_drawdown_pct')}%، ثقة {(bt or {}).get('trust_score')}.")
        if prev.get("bt_cagr") is not None and abs(prev["bt_cagr"] - s_["cagr_pct"]) >= 2:
            line += f" (اتغيّر من {prev['bt_cagr']}%)"
        L.append(line)
    out["bt_cagr"] = s_.get("cagr_pct")
    path = os.path.join(ROOT, "data", "learning_log.md")
    head = not os.path.exists(path)
    with open(path, "a", encoding="utf-8") as f:
        if head:
            f.write("# سجل تعلّم البرنامج\n\nكل يوم بعد الإقفال البرنامج بيكتب هنا اللي فحصه وصلّحه واتعلّمه. "
                    "مفيش أي قاعدة تداول بتتغيّر من هنا لوحدها: التغيير بييجي بس من بحث جديد على بيانات ما اتشافتش.\n")
        f.write("\n".join(L) + "\n")
    return L


def main(out_dir=None, provider="yahoo"):
    out_dir = out_dir or DOCS
    sig = _load(os.path.join(DOCS, "signals.json"))
    bt = _load(os.path.join(DOCS, "backtest.json"))
    journal = _load(os.path.join(DOCS, "journal.json")) or {}
    problems, health = check(sig, bt)
    fixed = repair(problems)
    syms = sorted((sig or {}).get("quotes", {}) or {}) or None
    # 2.70.0: ten years, for the employee's daily experiment (engine/referee.py judges it before the seal). The rest reads two
    full, _, _, errs = data.fetch_universe(provider, "10y", syms, with_index=False,
                                           cache_dir=CACHE if provider == "yahoo" else None)  # never cache test data
    dfs = {s: d.iloc[-500:] for s, d in full.items()}
    prev = _load(os.path.join(out_dir, "learned.json")) or {}
    rolled = roll_up_library()
    rows = _library()
    idx = agency.name_index(((_load(os.path.join(DOCS, "universe.json")) or {}).get("profiles")) or {})
    out = {"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "version": open(os.path.join(ROOT, "VERSION")).read().strip(),
           "problems": problems, "repaired": fixed, "health": health,
           "events": event_study(rows, dfs), "calibration": calibration(journal),
           "name_candidates": name_candidates(rows, idx, set(dfs)),
           "errors": [e for e in errs if "from TradingView" not in e][:20]}
    adjusted = [e.split(":")[0] + e.split("adjusted", 1)[1] for e in errs if "adjusted" in e]
    out["adjusted"] = adjusted
    if rolled:
        out["repaired"] = list(out["repaired"]) + [f"ضغط {rolled} يوم أخبار من الشهور اللي خلصت"]
    diary(out, prev, sig, bt, adjusted)
    with open(os.path.join(out_dir, "learned.json"), "w", encoding="utf-8") as f:
        safejson.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    hist = os.path.join(ROOT, "data", "autopilot.jsonl")
    try:   # the employee's daily report (Gemini when the key is set, a template otherwise)
        b = employee.write(out_dir, sig, None, out, bt, _load(os.path.join(DOCS, "news_feed.json")))
        print("brief:", b["model"], (b.get("error") or ""))
    except Exception as e:  # noqa: BLE001
        print("brief failed:", type(e).__name__, str(e)[:100])
    try:   # the employee's day: study, reviews, what-ifs, one side experiment, diary (docs/employee.json)
        L = employee_life.live(out_dir, sig, journal, full, _load(os.path.join(DOCS, "news_feed.json")))
        print("employee:", L["level"]["title"], "xp", L["xp"], "actions", len(L["today"]["log"]))
    except Exception as e:  # noqa: BLE001
        print("employee failed:", type(e).__name__, str(e)[:100])
    with open(hist, "a", encoding="utf-8") as f:
        f.write(json.dumps({"at": out["at"], "problems": len(problems), "repaired": len(fixed),
                            "headlines": out["events"].get("headlines"), "closed": out["calibration"]["closed"]},
                           ensure_ascii=False) + "\n")
    print(f"autopilot: problems={len(problems)} repaired={len(fixed)} headlines={out['events'].get('headlines')} "
          f"events={len(out['events'].get('events', []))} closed_trades={out['calibration']['closed']} "
          f"name_candidates={len(out['name_candidates'])}")
    for p in problems:
        print("  problem:", p["what"])
    for r in fixed:
        print("  repaired:", r)
    return out


if __name__ == "__main__":
    main(provider="synthetic" if "--synthetic" in sys.argv else "yahoo")

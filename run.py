"""Live run (every 15 min): Scout -> Analyst -> Executive -> docs/signals.json, journal follow-up.

During the session the decisions are a PREVIEW (the day's bar is not closed yet). After the close the run
is FINAL: that decision is what the backtest tested (signal at the close, enter at the next open), so only
final decisions go to the phone notifications and to the paper-trading journal.
"""
import json, os, re, sys, datetime as dt, urllib.request
from zoneinfo import ZoneInfo
from engine.features import NAMES
from engine import agency, archive, burst, livetest, registry, shadia, calendar_egx, champion, confidence, data, employee, events, knowledge, market_view, momentum, news, stock_view, universe, whobuys, journal as jr
from engine import safejson
from engine.agents import Scout, Analyst, Executive, restate_breadth

ROOT = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(ROOT, "docs")
KEEP = ("symbol", "entry", "entry_max", "target", "target2", "stop", "score", "risk_pct", "gain_pct", "rr", "shadow_ok", "paper_ok", "gated",
        "patterns_ar", "expected_edge", "hist_win_rate", "shares", "fee_pct", "fee_egp", "net_gain_pct", "risk_egp",
        "warn", "profile", "adv", "conf", "conf_base", "conf_ref", "conf_rank", "conf_real", "beats_pct", "exp_ret", "exp_ret_ref", "hold", "why_up", "why_down", "news", "conf_notes", "committee", "peers", "insight")


# set on the reference-cost numbers (conf_rank, exp_ret_ref) when they were chosen: the alert fires exactly as before,
# while the card and the alert text show the same setup at Thndr's real cost
STRONG = {"beats_pct": 90, "exp_ret_ref": 1.5, "conf_rank": 52}


def close_bar_day(cn):
    """The finished session whose daily bar TradingView can supply while Yahoo's is late: today after 14:50 on a
    trading weekday, otherwise the last Sunday-to-Thursday before today (2.38.1: from Cairo midnight until Yahoo
    published the bar, 144 of 168 stocks fell back a day and the night's forecasts stopped refreshing)."""
    if cn.weekday() in (6, 0, 1, 2, 3) and cn.time() >= dt.time(14, 50):
        return cn.date()
    d = cn.date() - dt.timedelta(days=1)
    while d.weekday() not in (6, 0, 1, 2, 3):
        d -= dt.timedelta(days=1)
    return d


def _ref(c, k):
    """The reference-cost value of a card field; cards made before 0.83.0 only have the field itself."""
    if k in ("exp_ret_ref", "exp_ret"):
        return c.get("exp_ret_ref", c.get("exp_ret"))
    if k in ("conf_rank", "conf"):
        return c.get("conf_rank", c.get("conf"))
    return c.get(k)


def mom_paper(state, mom_now, quotes, dfs, now, session):
    """Paper record of the monthly strategy in the real market: on the first session of each month (after the
    open) it 'buys' the top 2 at the live price; at the next month's start it 'sells' them, books the result
    after Thndr-level costs, and buys the new top 2. Shows whether the strategy works live, before real money."""
    from engine import costs as _c
    rec = state.setdefault("mom_paper", {"months": [], "equity": 100.0})
    cairo = now.astimezone(ZoneInfo("Africa/Cairo"))
    month = cairo.strftime("%Y-%m")
    price = lambda s_: ((quotes or {}).get(s_) or {}).get("price") or (float(dfs[s_]["close"].iloc[-1]) if s_ in dfs else None)
    cur = rec["months"][-1] if rec["months"] else None
    if mom_now and session == "open" and (not cur or cur["month"] != month):
        if cur and not cur.get("closed"):
            rets = []
            for p_ in cur["picks"]:
                px = price(p_["symbol"])
                if px and p_["entry"]:
                    rets.append(px / p_["entry"] - 1)
                    p_["exit"] = round(px, 3)
            r = sum(rets) / len(rets) - _c.round_trip_pct(2500) / 100 if rets else 0.0   # a month in cash trades nothing and pays nothing
            cur.update(closed=True, ret_pct=round(r * 100, 2))
            rec["equity"] = round(rec["equity"] * (1 + r), 2)
        picks = [{"symbol": p_["symbol"], "entry": price(p_["symbol"])} for p_ in mom_now["picks"][:3]] if mom_now.get("market_ok") else []
        rec["months"].append({"month": month, "date": str(cairo.date()), "picks": [p_ for p_ in picks if p_["entry"]],
                              "cash": not picks})
        rec["months"] = rec["months"][-24:]
    out = dict(rec)
    cur = rec["months"][-1] if rec["months"] else None
    if cur and not cur.get("closed") and cur["picks"]:
        rets = [price(p_["symbol"]) / p_["entry"] - 1 for p_ in cur["picks"] if price(p_["symbol"]) and p_["entry"]]
        out["open_ret_pct"] = round(sum(rets) / len(rets) * 100, 2) if rets else None
    return out


def session_before(dfs, bar_date):
    """The session before `bar_date`, as most of the followed stocks have it ("" when nobody knows)."""
    from collections import Counter
    c = Counter(str(x.date()) for d_ in dfs.values() for x in d_.index[-3:] if str(x.date()) < bar_date)
    return max((k for k, n in c.items() if n >= 0.5 * len(dfs)), default="9999")


def _load_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return None


def decision_alert(state, final, now):
    """Phone alarm whenever "today's decision" changes (a new decision, stocks added or removed). The alert stays in the feed for 6 hours with a stable id, so each phone rings once."""
    wl = (final or {}).get("watchlist") or []
    sig = "|".join(w["symbol"] for w in wl)  # symbols only: intraday prices can't make it ring again
    sig = f"{(final or {}).get('date')}#{sig}"
    if state.get("decision_sig") != sig:
        first = "decision_sig" not in state
        state["decision_sig"], state["decision_changed_at"] = sig, now.isoformat(timespec="seconds")
        if first:  # first run with this feature: remember, don't ring for the old decision
            state["decision_changed_at"] = "2000-01-01T00:00:00+00:00"
    t = dt.datetime.fromisoformat(state["decision_changed_at"])
    if (now - t).total_seconds() > 6 * 3600:
        return []
    import hashlib
    hid = hashlib.md5(sig.encode()).hexdigest()[:10]
    if wl:
        parts = [f"{w['symbol'].replace('.CA', '')} ({(w.get('committee') or {}).get('verdict') or 'راقب'})" for w in wl]
        body = "قرار اليوم بقى: " + "، ".join(parts) + ". افتح التطبيق وشوف التفاصيل."
    else:
        body = "قرار اليوم بقى: مفيش صفقات. الانتظار أحسن دلوقتي."
    return [{"id": f"decision:{hid}", "type": "entry", "symbol": "", "at": 0, "title": "🔔 قرار اليوم اتحدث", "body": body}]


def committee(c, gate_closed):
    """Three independent experts look at the same card from different sides; each votes ok / caution / no.
    The speculator reads price action (the tested system), the fundamental analyst reads the company's books,
    the risk manager reads the market, the calendar and liquidity and can veto. Verdict: enter only if nobody
    says no and at least two say ok. Only the speculator's side is backtested; the other two are expert rules."""
    v = []
    # 1) speculator: the backtested technical setup and how it ranks among past setups
    # the vote uses the reference-cost average its thresholds were set on; the text shows the real-cost one
    b, e, er = c.get("beats_pct"), _ref(c, "exp_ret"), c.get("exp_ret")
    if b is not None and b >= 60 and (e or 0) > 0.8:
        v.append(("spec", "ok", f"الفرصة أقوى من {b}% من الفرص اللي اتجربت، والشبيهة كسبت {er:+.2f}% بعد عمولة ثاندر"))
    elif b is not None and b < 25:
        v.append(("spec", "caution", f"الإشارة موجودة بس أضعف من {100 - b}% من الفرص اللي اتجربت"))
    else:
        v.append(("spec", "ok" if (e or 0) > 0.5 else "caution",
                  "النمط الفني اتأكد" + (f"، والشبيهة كسبت {er:+.2f}% بعد عمولة ثاندر" if er is not None else "")))
    # 2) fundamental analyst: profitable, sensibly priced, efficient, not over-borrowed
    pr = c.get("profile") or {}
    ni, pe, roe, de = (pr.get(k) for k in ("net_income", "price_earnings_ttm", "return_on_equity", "debt_to_equity"))
    checks = [("الشركة بتكسب", ni is not None and ni > 0, ni is not None),
              ("مكرر الربحية معقول", pe is not None and 0 < pe <= 25, pe is not None),
              ("العائد على حقوق الملكية فوق 10%", roe is not None and roe >= 10, roe is not None),
              ("المديونية مش عالية", de is not None and de <= 1.5, de is not None),
              ("الإيرادات بتنمو", (pr.get("rev_growth") or 0) > 0, pr.get("rev_growth") is not None),
              ("الأرباح بتنمو", (pr.get("ni_growth") or 0) > 0, pr.get("ni_growth") is not None)]
    pe_med = (c.get("peers") or {}).get("pe_med")
    if pe_med and pe is not None and pe > 0:
        checks.append((f"أرخص من متوسط قطاعه (مكرر {pe:g} مقابل {pe_med:g})", pe <= pe_med, True))
    known = [(n, ok) for n, ok, k in checks if k]
    good = [n for n, ok in known if ok]
    bad = [n for n, ok in known if not ok]
    if ni is not None and ni <= 0:
        v.append(("fund", "no", "الشركة بتخسر في آخر 12 شهر"))
    elif len(known) < 2:
        v.append(("fund", "caution", "بيانات القوائم المالية ناقصة"))
    elif len(good) >= max(2, -(-2 * len(known) // 3)):   # two thirds of the known checks
        v.append(("fund", "ok", "، ".join(good)))
    else:
        v.append(("fund", "caution", "مش كويس في: " + "، ".join(bad)))
    # 3) risk manager: market gate, price vs plan, calendar, volatility, liquidity (can veto)
    warn = " ".join(c.get("warn") or [])
    if gate_closed:
        v.append(("risk", "no", gate_closed if isinstance(gate_closed, str) else "السوق هابط واتساعه ضعيف"))
    elif "نتائج" in warn:
        v.append(("risk", "no", "نتائج أعمال قريبة: السعر ممكن يقفز في أي اتجاه"))
    elif "قفزة غير طبيعية" in warn:
        v.append(("risk", "no", "بيانات السعر فيها قفزة غير طبيعية قريبة، والاختبار نفسه بيستبعد الفترة دي"))
    else:
        notes = []
        if "البنك المركزي" in warn:
            notes.append("اجتماع البنك المركزي خلال الصفقة")
        if "توزيع أرباح" in warn:
            notes.append("توزيع أرباح خلال الصفقة: الوقف ممكن يتضرب بسبب نزول التوزيع")
        if (c.get("risk_pct") or 0) > 6:
            notes.append(f"الوقف بعيد {c['risk_pct']:.1f}%")
        if c.get("adv") and c["adv"] < 2_000_000:
            notes.append("السيولة ضعيفة")
        v.append(("risk", "caution" if notes else "ok", "، ".join(notes) or "السوق والتوقيت والسيولة مناسبين"))
    oks = sum(1 for _, x, _ in v if x == "ok")
    nos = sum(1 for _, x, _ in v if x == "no")
    verdict = "ادخل" if nos == 0 and oks >= 2 else ("ابعد" if nos else "راقب")
    return {"votes": [{"who": w, "vote": x, "why": y} for w, x, y in v], "verdict": verdict, "agree": oks}


def strong_alerts(final, exe, session):
    """A phone alarm when a final decision is among the strongest setups the model has seen (top 10% on the
    unseen years, similar setups averaged >= 1.5% a trade) AND the executive let it through. Nothing here is
    guaranteed; it's the best the tested system can rank."""
    if session != "closed" or not final or exe.get("gate_closed"):
        return []
    out = []
    for w in final.get("watchlist") or []:
        if all((_ref(w, k) or 0) >= v for k, v in STRONG.items()) and (w.get("committee") or {}).get("verdict") == "ادخل":
            sym = w["symbol"].replace(".CA", "")
            out.append({"id": f"strong:{final['date']}:{w['symbol']}", "type": "entry", "symbol": w["symbol"], "at": 0,
                        "title": f"⭐ فرصة قوية: {sym}",
                        "body": f"من أقوى {100 - w['beats_pct']}% من الفرص في الاختبار. الشبيهة كسبت {w['exp_ret']:+.2f}% في المتوسط. "
                                f"ادخل لحد {w.get('entry_max')} • وقف {w.get('stop')} • هدف {w.get('target')}. مفيش صفقة مضمونة."})
    return out


def jump_warning(df, n=60):
    """A one-day move beyond any EGX price limit in the last n sessions: an unadjusted corporate action or bad data.
    The backtest leaves these windows out, so the live card must not trust its indicators either."""
    if df is None or len(df) < 3:
        return []
    c, o = df["close"].iloc[-(n + 1):], df["open"].iloc[-(n + 1):]
    r1, g1 = c / c.shift(1), o / c.shift(1)
    j = (r1 > knowledge.JUMP_UP) | (r1 < knowledge.JUMP_DOWN) | (g1 > knowledge.JUMP_UP) | (g1 < knowledge.JUMP_DOWN)
    if not j.any():
        return []
    day = str(j[j].index[-1].date())
    return [f"قفزة غير طبيعية في سعر السهم يوم {day} (غالبًا أسهم مجانية أو تجزئة ما اتظبطتش في البيانات): "
            "المؤشرات الفنية للسهم ده مش دقيقة لمدة 3 شهور بعدها"]


def add_peers(cards, profiles, min_peers=3):
    """Median P/E and P/B of the card's industry (profitable companies only), for the fundamental analyst."""
    import statistics
    by = {}
    for s_, p in profiles.items():
        ind = p.get("industry")
        if ind:
            by.setdefault(ind, []).append((s_, p))
    for c in cards:
        pr = c.get("profile") or profiles.get(c["symbol"]) or {}
        peers = [p for s_, p in by.get(pr.get("industry"), []) if s_ != c["symbol"]]
        pes = [p["price_earnings_ttm"] for p in peers if isinstance(p.get("price_earnings_ttm"), (int, float)) and 0 < p["price_earnings_ttm"] < 100]
        pbs = [p["pb"] for p in peers if isinstance(p.get("pb"), (int, float)) and 0 < p["pb"] < 30]
        c["peers"] = {"industry": pr.get("industry"),
                      "pe_med": round(statistics.median(pes), 2) if len(pes) >= min_peers else None, "pe_n": len(pes),
                      "pb_med": round(statistics.median(pbs), 2) if len(pbs) >= min_peers else None, "pb_n": len(pbs)}


def add_insight(cards, kb, dfs, profiles):
    """Two numbers on top of every card. Understanding: how much the system has to go on for this stock (history,
    liquidity, clean data, company numbers, past signals). Prediction: how often the system's signals on THIS
    stock worked in the past, pulled toward the market-wide rate when there were few of them."""
    track, overall = (kb or {}).get("stock_track") or {}, (kb or {}).get("stock_track_all") or {}
    val = {}
    for s_, df in dfs.items():
        if len(df) >= 20:
            val[s_] = float((df["close"] * df["volume"]).iloc[-20:].mean())
    ranked = sorted(val, key=val.get)
    pct = {s_: (i + 1) / len(ranked) for i, s_ in enumerate(ranked)}
    for c in cards:
        sym = c["symbol"]
        tr = track.get(sym) or {}
        pr = c.get("profile") or (profiles or {}).get(sym) or {}
        years = tr.get("years") or (round(len(dfs[sym]) / 248, 1) if sym in dfs else 0)
        clean = not jump_warning(dfs.get(sym), n=500)
        fund = sum(pr.get(k) is not None for k in ("price_earnings_ttm", "pb", "return_on_equity", "rev_growth", "ni_growth"))
        n = tr.get("n", 0)
        parts = {"history": round(min(years / 8, 1) * 25), "liquidity": round(pct.get(sym, 0) * 25),
                 "clean": 15 if clean else 0, "fundamentals": round(fund / 5 * 15), "signals": round(min(n / 30, 1) * 20)}
        # shown at Thndr's real cost on 5,000 EGP when the research run has stored it (from 0.83.0 on)
        tr_r, ov_r = knowledge.real_track(tr, overall) if tr else (None, None)
        T, O = (tr_r, ov_r) if tr_r else (tr, overall)
        win, avg = knowledge.shrunk(T, O) if tr else (None, None)
        c["insight"] = {"know": int(sum(parts.values())), "parts": parts, "years": years, "clean": clean,
                        "predict": int(round(win)) if win is not None else None, "avg": avg, "n": n,
                        "raw_win": round(100 * T["wins"] / n, 1) if n else None, "market_win": O.get("win_pct"),
                        "real_cost": bool(tr_r)}


def score_cards(cards, dfs, kb, today=None, news_map=None, gate_closed=False, profiles=None):
    """Attach the confidence model (patterns + market + trend + strength + volume + ... -> calibrated chance
    of a profitable trade), the expected holding days, and the judgement adjustments the backtest can't
    test (news, earnings soon, a loss-making company), each written next to the card."""
    model = (kb or {}).get("confidence")
    ev = events.warnings(today) if today else []
    for c in cards:
        c["warn"] = list(dict.fromkeys((c.get("warn") or []) + ev + jump_warning(dfs.get(c["symbol"]))))
    add_peers(cards, profiles or {})
    try:
        add_insight(cards, kb, dfs, profiles)
    except Exception:  # noqa: BLE001 - extra information only
        pass
    if not model or not cards:
        for c in cards:
            c["committee"] = committee(c, gate_closed)
        return
    syms = {c["symbol"] for c in cards}
    stocks = []
    for s, df in dfs.items():
        try:
            st = knowledge.prepare(s, df)
            st["risk"], st["gain"] = knowledge.exits(st["close"], st["atr"])
            stocks.append(st)
        except Exception:  # noqa: BLE001
            continue
    if not stocks:
        for c in cards:
            c["committee"] = committee(c, gate_closed)
        return
    mkt = knowledge.market(stocks)
    mkt = confidence.add_sectors(stocks, mkt, {s: p.get("industry") for s, p in (profiles or {}).items() if p.get("industry")})
    mkt = confidence.add_hmm(mkt, model.get("hmm"))
    sel = kb.get("live_selection") or {}
    for st in stocks:
        if st["sym"] not in syms:
            continue
        X, _, _ = confidence.matrix(st, mkt, sel)
        x = X[-1].copy()
        atrp = float(st["atr"][-1] / st["close"][-1]) if st["close"][-1] > 0 else None
        for c in cards:
            if c["symbol"] != st["sym"]:
                continue
            if c.get("gain_pct") and c.get("risk_pct"):
                x[confidence.KEYS.index("rr")] = min(c["gain_pct"] / c["risk_pct"], 5)
            info = confidence.card(model, x, atrp)
            notes, conf = [], info["conf"]
            for w in c.get("warn") or []:
                if "نتائج" in w:
                    conf -= 5; notes.append("-5 نتائج أعمال قريبة")
                elif "خسار" in w:
                    conf -= 5; notes.append("-5 الشركة بتخسر")
            nw = (news_map or {}).get(st["sym"])
            if nw and nw.get("score") is not None:
                adj = int(round(max(-1, min(1, nw["score"])) * 8))
                if adj:
                    conf += adj; notes.append(f"{adj:+d} الأخبار")
                c["news"] = nw
            delta = conf - info["conf"]
            c.update(info, conf_base=info["conf"], conf=int(max(1, min(99, conf))), conf_notes=notes,
                     conf_rank=int(max(1, min(99, info["conf_ref"] + delta))))
    for c in cards:
        c["committee"] = committee(c, gate_closed)


def shady_tick(out_dir, now, session, scout, exe, quotes, alerts):
    """Shady during the session: one real observation per run (biggest liquid mover, breadth, new alerts),
    so his room shows what he is doing now. Kept for today only, in docs/shady_live.json."""
    p = os.path.join(out_dir, "shady_live.json")
    live_ = _load(p) or {}
    today = now.astimezone(ZoneInfo("Africa/Cairo")).date().isoformat()
    if live_.get("date") != today:
        live_ = {"date": today, "ticks": []}
    m = scout.get("market") or {}
    obs = []
    movers = [(s_, (quotes.get(s_) or {}).get("change_pct")) for s_ in quotes]
    movers = [x for x in movers if isinstance(x[1], (int, float))]
    if movers:
        up = max(movers, key=lambda x: x[1])
        dn = min(movers, key=lambda x: x[1])
        obs.append(f"{up[0].replace('.CA', '')} أكتر سهم طالع ({up[1]:+.1f}%)، و{dn[0].replace('.CA', '')} أكتر نازل ({dn[1]:+.1f}%)")
    prev = live_["ticks"][-1] if live_["ticks"] else {}
    b = m.get("breadth50")
    if b is not None:
        d_ = f" ({b - prev['breadth']:+.1f} من آخر مرة)" if prev.get("breadth") is not None else ""
        obs.append(f"{b}% من الأسهم فوق متوسط 50 يوم{d_}")
    new_alerts = [a.get("title") for a in alerts if a.get("id") not in set(prev.get("alert_ids", []))][:2]
    if new_alerts:
        obs.append("تنبيه جديد: " + "، ".join(t for t in new_alerts if t))
    kind = "watch" if session == "open" else "decide"
    if session != "open":
        obs.insert(0, exe.get("summary_ar") or "")
    live_["ticks"].append({"t": now.isoformat(timespec="minutes"), "kind": kind, "place": "screen",
                           "text": " • ".join(o for o in obs if o)[:300], "breadth": b,
                           "alert_ids": [a.get("id") for a in alerts][:80]})
    live_["ticks"] = live_["ticks"][-60:]
    with open(p, "w", encoding="utf-8") as f:
        safejson.dump(live_, f, ensure_ascii=False, separators=(",", ":"))


def _brief(out_dir, sig=None, bt=None):
    """The employee's latest daily report (docs/brief.json). `fresh` says whether its numbers match this run's."""
    b = _load(os.path.join(out_dir, "brief.json")) or {}
    if not b.get("text"):
        return None
    out = {k: b.get(k) for k in ("at", "date", "model", "text")}
    if sig is not None:
        out["fresh"] = employee.matches(b, sig, {"problems": [{"what": p} for p in (b.get("facts") or {}).get("problems") or []]}, bt)
    return out


def refresh_brief(out_dir, sig, bt, errors):
    """After the close, the report is written again from the final numbers whenever they moved, so the
    report and the card can never disagree. Problems are checked fresh, not taken from yesterday's file."""
    if not sig.get("final"):
        return
    try:
        try:
            import autopilot
            problems = autopilot.check(sig, bt)[0]
        except Exception:  # noqa: BLE001
            problems = []
        feed = _load(os.path.join(out_dir, "news_feed.json")) or {}
        employee.refresh_if_stale(out_dir, sig, bt, feed, problems)
    except Exception as e:  # noqa: BLE001
        errors.append(f"brief: {type(e).__name__}: {str(e)[:80]}")


def brief_alert(brief, bar_date):
    """Ring once when today's report is out."""
    if not brief or not bar_date or brief.get("date") != bar_date:
        return []
    first = next((re.sub(r"\*+", "", x).strip() for x in brief["text"].splitlines() if x.strip()), "")
    return [{"id": f"brief:{bar_date}", "type": "decision", "symbol": "", "at": 0,
             "title": "📝 تقرير الموظف لآخر النهارده", "body": first[:160] + " • افتح التطبيق وشوف التقرير كامل."}]


def myfield_alert(mf, bar_date, session, hour=18, on=None):
    """One ring a night with فيلدي's main stock and backup, never during the session and never called sure.
    Only between 3 PM and 11 PM Cairo time, so a late run never wakes anyone."""
    t = (mf or {}).get("today") or {}
    if session == "open" or not (15 <= hour < 23) or not bar_date or t.get("date") != bar_date or not t.get("main") or not t.get("backup"):
        return []
    m, b, sm = t["main"], t["backup"], ((mf.get("study") or {}).get("main") or {})
    th = ((m.get("think") or {}).get("h") or {}).get("10")
    tk_ = lambda s: str(s).replace(".CA", "")
    up = (m.get("h5") or {}).get("up")
    body = (f"الأساسي {tk_(m['s'])} بسعر {m['px']:g}" + (f"، يطلع في 5 جلسات {up:.0f}%" if up is not None else "") +
            (f" ويسبق السوق بكرة {m['beat']:.0f}%" if m.get("beat") is not None else "") +
            f". الاحتياطي {tk_(b['s'])}. " +
            (f"مش مضمون: من {m['think']['n']:,} حالة شبهه، {th['up']} من كل 100 كسبوا بعد 10 جلسات و{th['bad']} خسروا 5% أو أكتر." if th else
             f"مش مضمون: في الاختبار نزل أكتر من 5% في {sm.get('bad5', 12):.0f} من 100 أسبوع، فحط وقف خسارة."))
    out_ = sorted({tk_(d[r]["s"]) for d in mf.get("days") or [] for r in ("main", "backup") if ((d.get(r) or {}).get("f") or {}).get("act") == "sell"})
    if out_:   # 2.74.0: every past pick is looked at again each night
        body = f"🔔 وقت بيع اختيار قديم: {'، '.join(out_[:4])}. " + body
    return [{"id": f"myfield:{bar_date}", "type": "decision", "symbol": m["s"], "at": 0, "title": "⭐ فيلدي الليلة" if on is not False else "⭐ فيلدي الليلة: للمتابعة بس، السوق واقع", "body": body[:300]}]


def book_alert(st, state, bar_date, session, now):
    """One ring when the book's market rule opens or closes, so nobody has to open the app every day to wait for it. It stays in
    the feed for 20 hours under one id, is never sent during a session or at night, and the first run only remembers."""
    t = (st or {}).get("tonight") or {}
    if not bar_date or t.get("date") != bar_date or t.get("on") is None:
        return []
    on, m = bool(t["on"]), state.get("book_rule")
    if not m or m.get("on") != on:
        state["book_rule"] = m = {"on": on, "date": bar_date, "at": now.isoformat(timespec="seconds") if m else "2000-01-01T00:00:00+00:00"}
    hour = now.astimezone(ZoneInfo("Africa/Cairo")).hour
    if session == "open" or not (8 <= hour < 23) or (now - dt.datetime.fromisoformat(m["at"])).total_seconds() > 20 * 3600:
        return []
    if on:
        ti, body = "✅ السوق رجع فوق متوسطه", ("قاعدة الشرا فتحت للجلسة الجاية. افتح «فلوسك الحقيقية» وشوف حدودك قبل أي أمر. "
                                              "ده مش ضمان مكسب، وفلوس السلفة والمصاريف ما تدخلش.")
    else:
        ti, body = "⛔ السوق نزل تحت متوسطه", "القاعدة قفلت: مفيش شرا جديد، وأسهم الدفتر تتباع الجلسة الجاية. افتح «فلوسك الحقيقية»."
    return [{"id": f"decision:book:{m['date']}:{int(on)}", "type": "decision", "symbol": "", "at": 0, "title": ti, "body": body}]


def _keep_feed(now_, before, since):
    """This run's {sym: [[date, value], ...]} from Yahoo, with last run's list for a stock Yahoo did not answer for this time, so one
    missed download never takes a dividend or a split away from an open trade."""
    out = {}
    for s_ in set(now_) | set(before or {}):
        v = [[str(x[0]), x[1]] for x in (now_.get(s_) or (before or {}).get(s_) or []) if str(x[0]) >= since]
        if v:
            out[s_] = v
    return out


def _corp_actions(adjusted, splits=None):
    """'ADIB.CA 2025-05-26 x1/2' -> {'ADIB.CA': [{'date': '2025-05-26', 'ratio': 0.5}]}: the price after the
    action is `ratio` times the price before it (so shares held become shares / ratio). splits: the ones the feed adjusted by
    itself (2.69.0; until then a trade typed in before such a day showed a false loss)."""
    out = {}
    for a in adjusted:
        try:
            sym, day, frac = a.split()[:3]
            n, d = frac.lstrip("x").split("/")
            ratio = round(int(n) / int(d), 6)       # parse first: a bad line must not leave an empty entry behind
            out.setdefault(sym, []).append({"date": day, "ratio": ratio})
        except (ValueError, ZeroDivisionError):
            continue
    for sym, v in (splits or {}).items():
        for day, ratio in v:
            near = [a for a in out.get(sym, []) if abs((dt.date.fromisoformat(a["date"]) - dt.date.fromisoformat(day)).days) <= 10]
            if ratio > 0 and abs(1 - ratio) >= 0.04 and not near:      # smaller ones are rights issues, where the shares held stay the same
                out.setdefault(sym, []).append({"date": day, "ratio": ratio})
    return out


def _jsonable(o):
    """numpy scalars -> plain Python (json can't write numpy bool/int)."""
    import numpy as np
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def _load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _save(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        safejson.dump(obj, f, ensure_ascii=False, indent=1, default=_jsonable)


def strategy_validated(out_dir):
    """True only if the latest research run showed the full system beating random picks on unseen data."""
    b = _load(os.path.join(out_dir, "backtest.json"))
    return bool(b and b.get("validated") is True)


# server push (ntfy.sh): reaches the phone even when Android has stopped the app. The alerts carry only the
# system's public decisions (the same as signals.json); your own trades and capital never leave the phone.
# On ntfy.sh the topic NAME is the password: whoever knows it can post to it. v0.70 stops writing the topic
# names into the public signals.json; set the repo secrets NTFY_TOPIC and SHADY_TEACH_TOPIC to private names
# and subscribe to those. Until then the old public names keep working (and the page says they're public).
DEFAULT_NTFY_TOPIC = "egx-signals-58254d5ee5"
PRIO = {"exit": 5, "risk": 4, "entry": 4, "decision": 3}


def push_topic():
    return os.environ.get("NTFY_TOPIC") or DEFAULT_NTFY_TOPIC


def push_alerts(alerts, state, now_ms, errors):
    """Send every alert that is due and not sent before (ids remembered in state['pushed'])."""
    topic = push_topic()
    sent = state.setdefault("pushed", [])
    n = 0
    for a in alerts:
        if a.get("at") and a["at"] > now_ms or a["id"] in sent:
            continue
        body = json.dumps({"topic": topic, "title": a.get("title") or "EGX", "message": a.get("body") or "",
                           "priority": PRIO.get(a.get("type"), 3), "tags": ["chart_with_upwards_trend"],
                           "click": "https://ziadjksi-creator.github.io/egx-signals/"}, ensure_ascii=False).encode("utf-8")
        try:
            urllib.request.urlopen(urllib.request.Request("https://ntfy.sh/", data=body,
                                                          headers={"Content-Type": "application/json"}), timeout=15)
            sent.append(a["id"])
            n += 1
        except Exception as e:  # noqa: BLE001
            errors.append(f"push: {type(e).__name__}: {str(e)[:60]}")
            break
    state["pushed"] = sent[-300:]
    return n


def _bootstrap_final(state, prev):
    """First v0.5 run: adopt the last v0.4 decision if it was made after the close."""
    if state.get("final") or not prev or "agents" not in prev or not prev.get("watchlist"):
        return None
    t = dt.datetime.fromisoformat(prev["generated_at"].replace("Z", "+00:00"))
    if jr.market_session(t) != "closed":
        return None
    day = jr.last_trading_day(t.astimezone(ZoneInfo("Africa/Cairo")).date())
    state["final"] = {"date": day, "watchlist": prev["watchlist"], "generated_at": prev["generated_at"]}
    return day


def block_mismatched(exe, symbols):
    """Two price sources disagree by more than the tolerance for these stocks: one of them is wrong (bad tick,
    unadjusted split, stale bar). No new entry is taken on a price we cannot trust, whatever the signal says."""
    bad, n = set(symbols or []), 0
    if not bad:
        return 0
    for d in exe.get("decisions", []):
        if d["symbol"] in bad and (d["action"] in ("ادخل", "مؤهل") or d.get("shadow_ok") or d.get("paper_ok")):
            d.update(action="راقب", reason="مصدرين الأسعار مختلفين عن بعض (ياهو وتريدنج فيو)، فمستنيين يتأكد السعر قبل أي دخول",
                     shadow_ok=False, paper_ok=False, price_mismatch=True)
            n += 1
    exe["eligible"] = [e for e in exe.get("eligible", []) if e["symbol"] not in bad]
    if n:   # the headline must say what the cards say
        left = sum(1 for d in exe.get("decisions", []) if d["action"] == "ادخل")
        tail = " (وضع تجريبي: النظام لسه ما أثبتش تفوقه على اختيار عشوائي.)" if exe.get("mode") == "trial" else ""
        if left == 0:
            exe["summary_ar"] = "القرار: انتظار. سعر السهم المرشح مختلف بين ياهو وتريدنج فيو، فالدخول موقوف لحد ما السعر يتأكد." + tail
        else:
            import re
            exe["summary_ar"] = re.sub(r"القرار: \d+ صفقة", f"القرار: {left} صفقة", exe.get("summary_ar", ""), count=1)
    return n


SOURCE_MIN = 0.5   # the check says it worked only when at least half of the stocks it could compare were compared


def source_check(dfs, quotes, tol=2.0, tv_bar=(), tv_hist=(), is_td=None, exdays=None, before=None):
    """Yahoo's close against TradingView's price for the same session, stock by stock: which differ by more than tol %.

    2.99.0: it compared only when Yahoo already had tonight's bar, so on most evenings it compared nothing and still looked clean, and at
    night it compared TradingView's own histories with TradingView. Now: a stock whose whole history came from TradingView (tv_hist) is
    never counted, and when Yahoo's last own bar is the session before the quote (tv_bar, or an open session) it is compared with the
    quote's previous close. `of` is how many could have been compared, `low` that fewer than half were, `last_ok` the last day it worked."""
    out, compared, prev_n, of, days = [], 0, 0, 0, set()
    for s_, q in (quotes or {}).items():
        df = dfs.get(s_)
        if df is None or s_ in tv_hist or not isinstance(q, dict) or not q.get("day"):
            continue
        of += 1
        own = df.iloc[:-1] if s_ in tv_bar else df
        if not len(own):
            continue
        day, want = str(own.index[-1].date()), q.get("price")
        if day != q["day"]:
            if is_td is None or day > q["day"] or (exdays or {}).get(s_) == q["day"]:
                continue        # nothing to hold it against, or its previous close is counted with the dividend on one side only
            d = dt.date.fromisoformat(q["day"]) - dt.timedelta(days=1)
            while not is_td(d) and str(d) > day:
                d -= dt.timedelta(days=1)
            if str(d) != day:
                continue
            want, prev_n = q.get("prev_close"), prev_n + 1
        try:
            y, t = float(own["close"].iloc[-1]), float(want)
        except (TypeError, ValueError):
            continue
        if not (y > 0 and t > 0):
            continue
        compared += 1
        days.add(day)
        d = (y / t - 1) * 100
        if abs(d) > tol:
            out.append({"symbol": s_, "yahoo": round(y, 3), "tradingview": round(t, 3), "diff_pct": round(d, 1)})
    out.sort(key=lambda x: -abs(x["diff_pct"]))
    low = compared < SOURCE_MIN * of or not of
    return {"compared": compared, "of": of, "low": bool(low), "on": max(days) if days else None,
            "last_ok": (before or {}).get("last_ok") if low else max(days), "mismatch": out[:20], "tol_pct": tol}


def main(provider="yahoo", capital=None, out_dir=None, period="2y", now=None):
    out_dir = out_dir or DOCS
    version = open(os.path.join(ROOT, "VERSION")).read().strip()
    capital = float(capital or os.environ.get("CAPITAL") or 5000)
    now = now or dt.datetime.now(dt.timezone.utc)
    os.makedirs(out_dir, exist_ok=True)
    kb = _load(os.path.join(out_dir, "patterns.json"))
    bt = _load(os.path.join(out_dir, "backtest.json")) or {}
    uni = _load(os.path.join(out_dir, "universe.json"))
    state_p, journal_p = os.path.join(out_dir, "state.json"), os.path.join(out_dir, "journal.json")
    state = _load(state_p) or {}
    state.setdefault("sent", [])
    journal = _load(journal_p) or jr.new_journal()
    prev = _load(os.path.join(out_dir, "signals.json"))
    boot_day = _bootstrap_final(state, prev)
    if boot_day:
        jr.record(journal, [{k: d.get(k) for k in KEEP} for d in prev.get("picks", [])], boot_day)

    liquid = (uni or {}).get("liquid") or None
    if provider == "yahoo":
        symbols = list(dict.fromkeys((liquid or universe.ALL) + [p["symbol"] for p in jr.active(journal)]))
    else:
        symbols = [f"S{i}.CA" for i in range(30)]
    cache_dir = os.path.join(ROOT, ".cache", "prices") if provider == "yahoo" else None
    dfs, _, _, errors = data.fetch_universe(provider, period, symbols, with_index=False, cache_dir=cache_dir)
    # Yahoo's daily bar for today often arrives hours after the close (sometimes the next day). After the close,
    # TradingView's session bar IS the final daily bar, so build today's bar from it: the after-close decision
    # then comes right after 2:30 instead of the next morning. Yahoo's bar replaces it on later runs.
    cn = now.astimezone(ZoneInfo("Africa/Cairo"))
    tv_bar = set()   # stocks whose latest bar was built from TradingView (not comparable with TradingView)
    sday = close_bar_day(cn)   # 2.38.1: after Cairo midnight the last session's bar is still Yahoo-less until morning
    if provider == "yahoo" and dfs and sday:
        missing = [s_ for s_, d_ in dfs.items() if d_.index[-1].date() < sday]
        if len(missing) > 0.5 * len(dfs):
            try:
                bars = data.tradingview_live(missing, sday)
                for s_, b_ in bars.items():
                    dfs[s_] = data.with_live_bar(dfs[s_], sday, b_)
                    tv_bar.add(s_)
                if bars:
                    errors.append(f"today's bar from TradingView for {len(bars)} stocks (Yahoo not out yet)")
            except Exception as e:  # noqa: BLE001
                errors.append(f"close bars: {type(e).__name__}: {str(e)[:80]}")
    # the trading calendar: known holidays + ones announced in the news + weekdays that had no trading
    cal_notes = []
    try:
        feed_items = (_load(os.path.join(out_dir, "news_feed.json")) or {}).get("items") or []
        cal, cal_notes = calendar_egx.learn(out_dir, feed_items, dfs if provider == "yahoo" else None,
                                            now.astimezone(ZoneInfo("Africa/Cairo")).date())
    except Exception as e:  # noqa: BLE001
        cal = calendar_egx.Calendar(calendar_egx.load(out_dir))
        errors.append(f"calendar: {type(e).__name__}: {str(e)[:80]}")
    jr.set_calendar(cal)
    since_ = str(now.astimezone(ZoneInfo("Africa/Cairo")).date() - dt.timedelta(days=400))
    divs_, splits_ = _keep_feed(data.DIVIDENDS, (prev or {}).get("dividends"), since_), _keep_feed(data.SPLITS, (prev or {}).get("splits"), max(since_, "2026-12-25"))   # from this release on: older ones may be corrected by hand already
    scout = Scout().run(dfs, liquid=set(liquid) if liquid and provider == "yahoo" else None)
    analyst = Analyst(kb).run(scout)
    validated = strategy_validated(out_dir)
    today_cairo = now.astimezone(ZoneInfo("Africa/Cairo")).date()
    # the money rules the daily research tested for this capital (slots, 2% risk cap, fee filter, breaker)
    money_cfg = dict((bt.get("money") or {}), capital=capital)
    if (bt.get("money") or {}).get("capital") not in (None, capital):
        money_cfg.pop("slots", None)  # tested for another capital: fall back to the default slots
    # champion / challenger: a rule change the research proposes is followed in the shadow before it goes live
    champ_note, champ_st, chal_cfg = None, {}, None
    try:
        champ_st, champ_cfg, chal_cfg, champ_note = champion.update(champion.load(out_dir), bt.get("money") or {}, journal,
                                                                    str(today_cairo))
        money_cfg.update(champ_cfg)
    except Exception as e:  # noqa: BLE001
        errors.append(f"champion: {type(e).__name__}: {str(e)[:80]}")
    act = jr.active(journal)
    account = {"active": len(act), "held": [p["symbol"] for p in act], "paused_until": jr.paused_until(journal, today_cairo),
               "today": str(today_cairo)}
    if (bt.get("fair") or {}).get("ok") is False and not account["paused_until"]:
        # 2.62.0: at a price a person can get the patterns lose money, so they open nothing new for the account. The signals
        # still go to the shadow book, so the record that could prove them right keeps growing.
        account["paused_until"] = "إثبات الأنماط"
        account["pause_reason"] = "أنماط الدخول خسرت في الاختبار لما اتحسبت بسعر شراء حقيقي. الدخول بيها متوقف، والإشارات بتتسجل على الورق بس."
    drift = jr.drift(journal, (bt.get("system") or {}).get("trade_list"))
    if drift["pause"] and not account["paused_until"]:   # live trading clearly worse than the backtest: stop new entries
        account["paused_until"] = "مراجعة الأداء"
        account["pause_reason"] = (f"الصفقات الورقية ({drift['n']}) متوسطها {drift['live_mean']:+.2f}% مقابل {drift['bt_mean']:+.2f}% "
                                   "في الاختبار، وده فرق مش صدفة. الدخول متوقف لحد ما الأداء يرجع قريب من الاختبار.")
    exe = Executive(kb).run(analyst, scout, capital, validated, money_cfg=money_cfg, account=account,
                            profiles=(uni or {}).get("profiles") or {})
    exe_ch = None
    if chal_cfg:   # the same day under the challenger's rules, for its own shadow book only
        try:
            exe_ch = Executive(kb).run(analyst, scout, capital, validated, money_cfg=dict(money_cfg, **chal_cfg),
                                       account=account, profiles=(uni or {}).get("profiles") or {})
        except Exception as e:  # noqa: BLE001
            errors.append(f"challenger: {type(e).__name__}: {str(e)[:80]}")
    slots = exe["money"]["slots"]
    bar_date = str(max(df.index[-1] for df in dfs.values()).date()) if dfs else None
    health = {"asked": len(symbols), "got": len(dfs),
              "from_tv": sum(1 for e in errors if ": from TradingView" in e),
              "from_cache": sum(1 for e in errors if ": from cache" in e)}
    health["failed"] = max(0, health["asked"] - health["got"])
    # bonus issues / splits the feed left unadjusted and engine/corp.py repaired: information, not errors
    health["adjusted"] = [e.split(": adjusted ")[0] + " " + e.split(": adjusted ")[1] for e in errors if ": adjusted " in e]
    errors = [e for e in errors if ": adjusted " not in e]
    health["stale_days"] = None
    if bar_date:
        import datetime as _d
        health["stale_days"] = (today_cairo - _d.date.fromisoformat(bar_date)).days
        # what "old" means for a market that is shut Fri/Sat: sessions that closed without their prices here
        health["stale_sessions"] = cal.missed_sessions(bar_date, now.astimezone(ZoneInfo("Africa/Cairo")))
    session = jr.market_session(now)
    eligible = [{k: e.get(k) for k in KEEP} for e in exe["eligible"]]

    # the all-signals paper book starts from the snapshots already archived (once)
    arc_root = os.environ.get("ARCHIVE_DIR") or (os.path.join(ROOT, "data", "archive") if out_dir == DOCS
                                                 else os.path.join(out_dir, "archive"))
    try:
        seeded = jr.seed_from_archive(journal, archive.load_all(arc_root))
        if seeded:
            errors.append(f"signals book: started with {seeded} archived signals")
    except Exception as e:  # noqa: BLE001
        errors.append(f"signals seed: {type(e).__name__}: {str(e)[:80]}")
    # follow up every position with fresh prices, then record today's final picks

    live = {}
    lagging = [p["symbol"] for p in jr.active(journal)
               if p["symbol"] in dfs and dfs[p["symbol"]].index[-1].date() < today_cairo]
    cairo_now = now.astimezone(ZoneInfo("Africa/Cairo"))
    if provider == "yahoo" and lagging and cairo_now.weekday() in (6, 0, 1, 2, 3) and cairo_now.time() >= dt.time(10, 16):
        try:  # Yahoo has no EGX intraday and its daily bar lags: follow open trades on TradingView's session bar
            live = data.tradingview_live(lagging, today_cairo)
        except Exception as e:  # noqa: BLE001 - the live feed must never break the run
            errors.append(f"live: {type(e).__name__}: {str(e)[:80]}")
        for sym, bar in live.items():
            dfs[sym] = data.with_live_bar(dfs[sym], today_cairo, bar)

    def follow():
        for pos in (journal["positions"] + (journal.get("shadow") or {}).get("positions", [])
                    + (journal.get("challenger") or {}).get("positions", [])
                    + (journal.get("burst") or {}).get("positions", [])
                    + (journal.get("ideas") or {}).get("positions", [])
                    + (journal.get("signals") or {}).get("positions", [])):
            df = dfs.get(pos["symbol"])
            if df is not None:
                partial = session == "open" and df.index[-1].date() == today_cairo
                if not any(pos is p for p in journal["positions"]):      # the paper books only: what the phone was told stays as it was
                    jr.reprice(pos, df)
                    jr.uncorp(pos, df)
                jr.evaluate(pos, df, final_bar=not partial)
        for b in ("shadow", "challenger", "burst", "ideas", "signals"):
            jr.one_at_a_time((journal.get(b) or {}).get("positions", []))

    follow()
    # accurate prices on every card: TradingView's last price for every stock we show (Yahoo lags a day)
    quotes = {}
    show = list(dict.fromkeys([e["symbol"] for e in exe["eligible"][:12]] + [d["symbol"] for d in exe["decisions"]]
                              + [p["symbol"] for p in journal["positions"] if p["status"] in ("pending", "open")]
                              + [w["symbol"] for w in (state.get("final") or {}).get("watchlist", [])]))
    # plus every liquid stock, so a trade you started yourself from the page always has a live price
    show = list(dict.fromkeys(show + sorted(dfs)))
    if provider == "yahoo" and show:
        try:
            quotes = data.tradingview_quotes(show)
        except Exception as e:  # noqa: BLE001
            errors.append(f"quotes: {type(e).__name__}: {str(e)[:80]}")
    if quotes:   # 2.41.0: فيلدي through the session: open, now/close and a point per run for the two picks
        try:
            from engine import myfield
            mfp = os.path.join(out_dir, "myfield.json")
            mst = _load_json(mfp)
            if mst and mst.get("today"):
                myfield.track(mst, quotes)
                with open(mfp, "w", encoding="utf-8") as f:
                    safejson.dump(mst, f, ensure_ascii=False, separators=(",", ":"))
        except Exception as e:  # noqa: BLE001
            errors.append(f"myfield track: {type(e).__name__}: {str(e)[:80]}")
        try:   # 2.63.1 دفتر التوقع: the prices really seen today for the names in its plan
            from engine import book
            bkp = os.path.join(out_dir, "book.json")
            bst_ = _load_json(bkp)
            if bst_ and bst_.get("plan"):
                old_ = json.dumps(bst_.get("seen"))
                if json.dumps(book.watch(bst_, quotes).get("seen")) != old_:
                    with open(bkp, "w", encoding="utf-8") as f:
                        safejson.dump(bst_, f, ensure_ascii=False, separators=(",", ":"))
        except Exception as e:  # noqa: BLE001
            errors.append(f"book watch: {type(e).__name__}: {str(e)[:80]}")
        try:   # 2.70.0 معمل التنفيذ: the price really seen today for last night's ten, against the price the tests assume
            from engine import execution
            exp_ = os.path.join(out_dir, "execution.json")
            est = _load_json(exp_) or {}
            old_ = json.dumps(est, sort_keys=True)
            execution.track(est, (_load_json(os.path.join(out_dir, "top10.json")) or {}).get("tonight"), quotes)
            if session != "open":
                execution.settle(est)
            if json.dumps(est, sort_keys=True) != old_:
                with open(exp_, "w", encoding="utf-8") as f:
                    safejson.dump(est, f, ensure_ascii=False, separators=(",", ":"))
        except Exception as e:  # noqa: BLE001
            errors.append(f"execution: {type(e).__name__}: {str(e)[:80]}")
    # two independent sources for the same session: Yahoo's daily bar vs TradingView's last price. A big gap
    # means one of them is wrong (bad tick, unadjusted split, stale bar): say which stocks, so no card or trade
    # silently rests on a wrong price
    # up/down count on the same prices the cards (and Thndr) show: raw close vs raw previous close. The bar-based
    # count uses dividend-adjusted closes, which flips a few stocks on ex-dividend days and gave 85/82 vs 82/78
    qd = [v.get("change_pct") for v in (quotes or {}).values()
          if isinstance(v, dict) and isinstance(v.get("change_pct"), (int, float)) and v.get("day") == bar_date]
    if bar_date and len(qd) >= 0.9 * max(1, scout["market"].get("stocks_scanned") or 0):
        scout["market"]["advancers"] = sum(1 for x in qd if x > 0)
        scout["market"]["decliners"] = sum(1 for x in qd if x < 0)
        scout["market"]["breadth_source"] = "quotes"
        scout["summary_ar"] = restate_breadth(scout.get("summary_ar"), scout["market"]["advancers"], scout["market"]["decliners"])
    if provider == "yahoo":
        exd = {s_: str(today_cairo) for s_, v in divs_.items() if any(str(x[0]) == str(today_cairo) for x in v)}
        exd.update({s_: q_["day"] for s_, q_ in (quotes or {}).items() if isinstance(q_, dict) and any(str(x[0]) == q_.get("day") for x in divs_.get(s_) or [])})
        health["source_check"] = source_check(dfs, quotes, tv_bar=tv_bar, tv_hist={e.split(":")[0] for e in errors if ": from TradingView (" in e or ": from cache" in e},
                                              is_td=cal.is_trading_day, exdays=exd, before=((prev or {}).get("health") or {}).get("source_check"))
    else:
        health["source_check"] = {"compared": 0, "of": 0, "low": False, "mismatch": [], "tol_pct": 2.0}
    health["source_check"]["blocked"] = block_mismatched(exe, [m["symbol"] for m in health["source_check"]["mismatch"]])
    names = {s: (p.get("description") or "") for s, p in ((uni or {}).get("profiles") or {}).items()}
    # cards first, then open trades, then the stocks being watched (at most 8 per request, cached 3 h)
    news_syms = list(dict.fromkeys([e["symbol"] for e in exe["eligible"][:4]]
                                   + [p["symbol"] for p in journal["positions"] if p["status"] in ("pending", "open")]
                                   + [d["symbol"] for d in sorted(exe["decisions"], key=lambda d: -(d.get("score") or 0))]))[:8]
    news_map, news_status = news.check(news_syms, os.path.join(out_dir, "news.json"),
                                       names, now, errors) if provider == "yahoo" else ({}, "off")
    try:
        score_cards(exe["eligible"] + exe["decisions"] + list((state.get("final") or {}).get("watchlist") or []),
                    dfs, kb, today_cairo, news_map, ((exe.get("gate_reason_ar") or True) if exe.get("gate_closed") else False), (uni or {}).get("profiles"))
    except Exception as e:  # noqa: BLE001 - confidence is extra information, never a reason to stop
        errors.append(f"confidence: {type(e).__name__}: {str(e)[:100]}")
    idx, market_extra, levels = None, None, {}
    if provider == "yahoo":  # the official EGX30 for beta / relative strength: Yahoo first, then TradingView
        try:
            idx = data.yahoo(data.INDEX_SYMBOL, "1y")["close"]
            if len(idx) < 70:
                raise ValueError("short")
        except Exception:  # noqa: BLE001
            try:
                from engine import tvhist
                h_ = tvhist.history("EGX30.CA", 300)
                idx = data._clean(h_)["close"] if h_ is not None and len(h_) > 70 else None
            except Exception:  # noqa: BLE001
                idx = None
    try:
        market_extra = market_view.overview(dfs, (uni or {}).get("profiles") or {}, idx)
        market_extra["index"] = "EGX30" if idx is not None else None
        if provider == "yahoo":  # context only: an independent EGX study found these don't predict stock moves
            macro = []
            for tk_, ar in (("EGP=X", "الدولار بالجنيه"), ("GC=F", "الدهب (أوقية بالدولار)"), ("BZ=F", "بترول برنت")):
                try:
                    c_ = data.yahoo(tk_, "3mo")["close"]
                    if len(c_) > 21:
                        macro.append({"key": tk_, "ar": ar, "last": round(float(c_.iloc[-1]), 2),
                                      "d1": round(float(c_.iloc[-1] / c_.iloc[-2] - 1) * 100, 2),
                                      "d20": round(float(c_.iloc[-1] / c_.iloc[-21] - 1) * 100, 1),
                                      "date": str(c_.index[-1].date())})
                except Exception:  # noqa: BLE001
                    continue
            market_extra["macro"] = macro
    except Exception as e:  # noqa: BLE001
        errors.append(f"market_view: {type(e).__name__}: {str(e)[:80]}")
    card_syms = set([e["symbol"] for e in exe["eligible"][:12]] + [d["symbol"] for d in exe["decisions"]]
                    + [w["symbol"] for w in (state.get("final") or {}).get("watchlist", [])]
                    + [p["symbol"] for p in journal["positions"] if p["status"] in ("pending", "open")])
    for s_ in card_syms:
        if s_ in dfs:
            try:
                levels[s_] = dict(market_view.levels(dfs[s_]), **market_view.beta_rs(dfs[s_], idx))
            except Exception as e:  # noqa: BLE001
                errors.append(f"levels {s_}: {type(e).__name__}: {str(e)[:60]}")
    # every stock's page (technical rating, fundamental checks, tips, system stop/target) for the stocks list,
    # the plan calculator and the stock sheet: a separate file so the 15-minute signals file stays small
    try:
        prof = (uni or {}).get("profiles") or {}
        med = stock_view.medians(prof, list(dfs))
        stocks = {}
        for s_, df_ in dfs.items():
            try:
                snap = stock_view.snapshot(s_, df_, prof.get(s_), med, idx, today_cairo)
                if snap:
                    sc_ = (scout.get("stocks") or {}).get(s_) or {}   # 2.51.4: today's indicator events, for the signal card
                    snap["ev"] = [[k, NAMES[k][0]] for k in (sc_.get("active") or []) if k in NAMES][:6]
                    snap["bev"] = [[k, NAMES[k][0]] for k in (sc_.get("bear_recent") or []) if k in NAMES][:4]
                    stocks[s_] = snap
            except Exception as e:  # noqa: BLE001
                errors.append(f"stock_view {s_}: {type(e).__name__}: {str(e)[:60]}")
        with open(os.path.join(out_dir, "registry.json"), "w", encoding="utf-8") as f:   # what the system is + what changed
            safejson.dump(registry.build(now.isoformat(timespec="seconds").replace("+00:00", "Z"), version), f,
                          ensure_ascii=False, separators=(",", ":"))
        with open(os.path.join(out_dir, "stocks.json"), "w", encoding="utf-8") as f:   # compact: the page downloads it
            safejson.dump({"version": version, "generated_at": now.isoformat(), "bar_date": bar_date, "medians": med,
                       "stocks": stocks}, f, ensure_ascii=False, separators=(",", ":"), default=_jsonable)
    except Exception as e:  # noqa: BLE001
        errors.append(f"stocks.json: {type(e).__name__}: {str(e)[:80]}")
    try:  # 2.44: a year of closes per stock for the stock sheet's price chart (its own file, loaded on demand)
        with open(os.path.join(out_dir, "hist.json"), "w", encoding="utf-8") as f:
            safejson.dump({"version": version, "bar_date": bar_date, "stocks": stock_view.history(dfs)}, f,
                          ensure_ascii=False, separators=(",", ":"))
    except Exception as e:  # noqa: BLE001
        errors.append(f"hist.json: {type(e).__name__}: {str(e)[:80]}")
    try:  # 2.64: highs, lows and volume for the candles; only once the session is over, so the file changes once a day
        op = os.path.join(out_dir, "ohlc.json")
        if session == "closed" or not os.path.exists(op):
            with open(op, "w", encoding="utf-8") as f:
                safejson.dump({"bar_date": bar_date, "stocks": stock_view.ohlc(dfs)}, f, ensure_ascii=False, separators=(",", ":"))
    except Exception as e:  # noqa: BLE001
        errors.append(f"ohlc.json: {type(e).__name__}: {str(e)[:80]}")
    mom_now = None
    try:  # the monthly strategy's current ranking (it trades once a month; the page shows what it would hold)
        sts = []
        for s_, df_ in dfs.items():
            try:
                sts.append(knowledge.prepare(s_, df_))
            except Exception:  # noqa: BLE001
                pass
        mp = ((bt.get("momentum") or {}).get("params")) or {}
        if len(sts) >= 10:
            mom_now = dict(momentum.current_picks(sts, knowledge.market(sts), k=3, **mp),
                           active=bool((bt.get("momentum") or {}).get("active")))
    except Exception as e:  # noqa: BLE001
        errors.append(f"momentum: {type(e).__name__}: {str(e)[:80]}")
    try:
        paper_m = mom_paper(state, mom_now, quotes, dfs, now, session) if provider == "yahoo" else None
    except Exception as e:  # noqa: BLE001
        paper_m = None
        errors.append(f"mom_paper: {type(e).__name__}: {str(e)[:80]}")
    if ((kb or {}).get("confidence") or {}).get("rank_by_model"):
        exe["eligible"].sort(key=lambda e: -(e.get("conf_ref", e.get("conf_base")) or 0))   # same order as before 0.83
    elif ((kb or {}).get("confidence") or {}).get("rank_by_blend"):  # patterns + model percentile (tested blend)
        exe["eligible"].sort(key=lambda e: -((e.get("expected_edge") or 0) + (e.get("beats_pct") or 0) / 100))
    # 2.62.0: patterns that lose at a fair price are never announced as today's decision (they still go to the shadow books)
    eligible = [] if (bt.get("fair") or {}).get("ok") is False else [{k: e.get(k) for k in KEEP} for e in exe["eligible"]]
    if session == "closed" and bar_date:
        fresh = {k: v for k, v in dfs.items() if str(v.index[-1].date()) == bar_date}   # no stale bar as today's signal
        # 2.69.0: the evening's models rank tonight inside the whole market, as they were trained and tested. Until then they were
        # given only the followed 70%, then dropped the bottom of those again, and the place of every stock came out different
        everyone, fresh_all = dict(dfs), dict(fresh)
        if provider == "yahoo":
            try:
                skip = set(dfs) | set((uni or {}).get("bad_data") or [])
                bars_ = session_before(dfs, bar_date)
                rest, notes_ = data.rest_of_market([s_ for s_ in universe.ALL if s_ not in skip], bar_date, bars_, cache_dir)
                everyone.update(rest)
                errors += [n_ for n_ in notes_ if "does not fit" in n_][:8]
                fresh_all.update({k: v for k, v in rest.items() if str(v.index[-1].date()) == bar_date})
                health["models_pool"] = [len(fresh_all), len(everyone)]
            except Exception as e:  # noqa: BLE001
                errors.append(f"rest of the market: {type(e).__name__}: {str(e)[:80]}")
        state["final"] = {"date": bar_date, "watchlist": eligible[:4],
                          "generated_at": now.isoformat(timespec="seconds").replace("+00:00", "Z")}
        # the journal (and the phone alarms) follow the executive's decisions for CAPITAL: the trades you'd make
        approved_now = [{k: d.get(k) for k in KEEP} for d in exe["decisions"] if d["action"] == "ادخل"]
        jr.record(journal, approved_now, bar_date, max_pos=slots, capital=capital)
        # every approved signal, slots or not: the signal's own record, which fills far faster than the account's
        jr.record_shadow(journal, [{k: d.get(k) for k in KEEP} for d in exe["decisions"] if d.get("shadow_ok")], bar_date)
        if exe_ch:
            jr.record_shadow(journal, [{k: d.get(k) for k in KEEP} for d in exe_ch["decisions"] if d.get("shadow_ok")],
                             bar_date, book_name="challenger")
        # every signal of good quality, market gate or not: the fastest honest forward test of the picks
        jr.record_shadow(journal, [{k: d.get(k) for k in KEEP} for d in exe["decisions"] if d.get("paper_ok")],
                         bar_date, book_name="signals", keep=600)
        try:   # forward test of the momentum-burst rule, paper only (its own book, never the account)
            jr.record_shadow(journal, burst.candidates(fresh, scout["market"]), bar_date, book_name="burst")
        except Exception as e:  # noqa: BLE001
            errors.append(f"burst: {type(e).__name__}: {str(e)[:80]}")
        try:   # تنبؤ: tonight's most likely 5%+ jumps, written down and judged next session (engine/jumpcast.py)
            from engine import jumpcast
            jm_ = jumpcast.load(os.path.join(ROOT, "data", "jumpcast_model.pkl") if out_dir == DOCS else os.path.join(out_dir, "jumpcast_model.pkl"))
            jrep_ = _load_json(os.path.join(out_dir, "jumpcast_study.json")) or {}
            jpath = os.path.join(out_dir, "jumpcast.json")
            jst = _load_json(jpath) or {}
            pool_ = (len(fresh), len(dfs))
            full_ = jumpcast.pool_ok(*pool_)   # a list from a partial pool (night data gap) is not booked nor shown
            picks_ = jumpcast.today(jm_, fresh_all, jrep_, bar_date, only=set(fresh)) if jm_ is not None and full_ else []
            jst = jumpcast.log(jst, bar_date, picks_, dfs)
            jst["pool_check"] = {"date": bar_date, "n": pool_[0], "of": pool_[1], "ok": full_}
            if picks_:
                jst["tonight"] = jumpcast.tonight(jst, bar_date, picks_, pool=pool_)
            jst["study"] = {k: jrep_.get(k) for k in ("trained_until", "judged_from", "refit", "oos_days", "base_rate_pct", "auc", "top", "jump_pct", "per_day", "fee_pct")}
            with open(jpath, "w", encoding="utf-8") as f:
                safejson.dump(jst, f, ensure_ascii=False, indent=1)
        except Exception as e:  # noqa: BLE001
            errors.append(f"jumpcast: {type(e).__name__}: {str(e)[:80]}")
        try:   # 2.0 التوقع بالأرقام: each stock's expected move, ranges and chances (1 and 5 sessions), booked and judged
            from engine import forecast
            fmodel = _load_json(os.path.join(ROOT, "data", "forecast_model.json") if out_dir == DOCS else os.path.join(out_dir, "forecast_model.json"))
            frep = _load_json(os.path.join(out_dir, "forecast_study.json")) or {}
            fpath = os.path.join(out_dir, "forecast.json")
            fst = _load_json(fpath) or {}
            full_f = jumpcast.pool_ok(len(fresh), len(dfs))
            told_ = forecast.settled(fst.get("tonight"), bar_date, cairo_now)   # 2.92.0: the night's answer does not change after it was told
            fp_ = [] if not (fmodel and full_f) else fst["tonight"]["preds"] if told_ else forecast.today(fmodel, fresh_all, frep, bar_date, only=set(fresh))
            if fp_ and not told_:
                fst["tonight"] = {"date": bar_date, "preds": fp_, "pool": {"n": len(fresh), "of": len(dfs)},
                                  "model_gen": frep.get("generated"), "at": cairo_now.isoformat(timespec="minutes")}
            try:   # 2.10: tonight's market rule is booked with the night, so the real daily record follows it
                mk_now = forecast.market_now(fresh_all) if fresh_all else None
            except Exception:  # noqa: BLE001
                mk_now = None
            try:   # 2.79.1: a price no session can make is left out of the market's average, and named here
                errors += [f"{s_}: moved {x_:+d}% on {d_}, left out of the market's average" for s_, d_, x_ in forecast.bad_prices(fresh_all)[:8]]
            except Exception as e:  # noqa: BLE001
                errors.append(f"bad prices: {type(e).__name__}: {str(e)[:60]}")
            try:   # 2.65.0 الرئيسية: the ten best to enter, their confidence and prices, booked and judged (engine/top10.py). It also
                # gives every stock's 5-session range its learned spread, so every page shows one and the same range
                from engine import book as _bk, top10
                tmodel = _bk.load_model(os.path.join(ROOT, "data", "top10_model.json.gz") if out_dir == DOCS else os.path.join(out_dir, "top10_model.json.gz"))
                tpath = os.path.join(out_dir, "top10.json")
                if tmodel:
                    tst = top10.update(_load_json(tpath), bar_date, fresh_all, fp_, tmodel, bool(_bk.market(fresh_all).iloc[-1]), everyone)
                    try:   # 2.70.0: the kinds each of the ten belongs to (engine/faults.py): information beside it, the order does not move
                        from engine import faults
                        kinds_ = faults.tag(everyone, [x["s"] for x in tst["tonight"]["ten"]])
                        for x in tst["tonight"]["ten"]:
                            x["kinds"] = kinds_.get(x["s"]) or []
                    except Exception as e:  # noqa: BLE001
                        errors.append(f"faults: {type(e).__name__}: {str(e)[:80]}")
                    with open(tpath, "w", encoding="utf-8") as f:
                        safejson.dump(tst, f, ensure_ascii=False, separators=(",", ":"))
            except Exception as e:  # noqa: BLE001
                errors.append(f"top10: {type(e).__name__}: {str(e)[:80]}")
            fst = forecast.judge(forecast.log(fst, bar_date, fp_, fst["tonight"].get("model_gen") if fp_ else frep.get("generated"),
                                              on=(mk_now or {}).get("on") if fp_ else None,
                                              on_b=(mk_now or {}).get("b_on") if fp_ else None), dfs)
            fst["pool_check"] = {"date": bar_date, "n": len(fresh), "of": len(dfs), "ok": full_f}
            fst["study"] = forecast.summary(frep)
            try:   # 2.7.0 التداول اليومي: the rotation's record on unseen years and tonight's market rule
                fst["day"] = {"rec": frep.get("day"), "mkt": mk_now}
            except Exception as e:  # noqa: BLE001
                errors.append(f"forecast day: {type(e).__name__}: {str(e)[:80]}")
            fst["study_meta"] = {k: frep.get(k) for k in ("trained_until", "n_feats", "embargo", "fee_rt_pct", "generated")}
            with open(fpath, "w", encoding="utf-8") as f:
                safejson.dump(fst, f, ensure_ascii=False, separators=(",", ":"))
        except Exception as e:  # noqa: BLE001
            errors.append(f"forecast: {type(e).__name__}: {str(e)[:80]}")
        try:   # 2.62.0 دفتر التوقع: the paper account that trades the forecast at a fair price (engine/book.py)
            from engine import book, jumpcast  # noqa: F811
            bmodel = book.load_model(os.path.join(ROOT, "data", "book_model.json.gz") if out_dir == DOCS else os.path.join(out_dir, "book_model.json.gz"))
            bpath = os.path.join(out_dir, "book.json")
            if bmodel and jumpcast.pool_ok(len(fresh), len(dfs)):
                bst = book.update(_load_json(bpath), bar_date, everyone, bmodel, bool(book.market(fresh_all).iloc[-1]), fresh=fresh_all, div=_keep_feed(data.DIVIDENDS, divs_, since_))
                with open(bpath, "w", encoding="utf-8") as f:
                    safejson.dump(bst, f, ensure_ascii=False, separators=(",", ":"))
        except Exception as e:  # noqa: BLE001
            errors.append(f"book: {type(e).__name__}: {str(e)[:80]}")
        try:   # توقع بكرة: every liquid stock's calibrated chance to beat the market tomorrow (engine/nextday.py),
            # booked once per evening and judged next session: the live error rate shown beside the backtest one
            from engine import jumpcast, nextday  # noqa: F811
            nmodel = _load_json(os.path.join(ROOT, "data", "nextday_model.json") if out_dir == DOCS else os.path.join(out_dir, "nextday_model.json"))
            nrep = _load_json(os.path.join(out_dir, "nextday_study.json")) or {}
            npath = os.path.join(out_dir, "nextday.json")
            nst = _load_json(npath) or {}
            full_n = jumpcast.pool_ok(len(fresh), len(dfs))   # same night data-gap guard as تنبؤ
            # 2.38.0: the next-day trees' scores tonight (from the forecast just above) rank "beat the market"
            tree_ = {x["s"]: (x.get("h1") or {}).get("score") for x in (locals().get("fp_") or [])}
            told_ = forecast.settled(nst.get("tonight"), bar_date, cairo_now)
            preds_ = [] if not (nmodel and full_n) else nst["tonight"]["preds"] if told_ else nextday.today(nmodel, fresh_all, nrep, bar_date, tree=tree_, only=set(fresh))
            nst = nextday.log(nst, bar_date, preds_, dfs)
            nst["pool_check"] = {"date": bar_date, "n": len(fresh), "of": len(dfs), "ok": full_n}
            if preds_ and not told_:
                nst["tonight"] = {"date": bar_date, "preds": preds_, "pool": {"n": len(fresh), "of": len(dfs)}, "at": cairo_now.isoformat(timespec="minutes")}
            nst["study"] = nrep
            with open(npath, "w", encoding="utf-8") as f:
                safejson.dump(nst, f, ensure_ascii=False, separators=(",", ":"))
        except Exception as e:  # noqa: BLE001
            errors.append(f"nextday: {type(e).__name__}: {str(e)[:80]}")
        try:   # 2.40.0: فيلدي: tonight's main stock and backup, booked and judged after 1 and 5 sessions
            from engine import myfield
            mfp = os.path.join(out_dir, "myfield.json")
            from engine import think
            mst = myfield.update(_load_json(mfp) or {}, bar_date, locals().get("fp_") or [],
                                 locals().get("preds_") or [], dfs, fdays=(locals().get("fst") or {}).get("days"), market=everyone,
                                 lib=think.load(os.path.join(ROOT, "data", "myfield_cases.json.gz") if out_dir == DOCS else os.path.join(out_dir, "myfield_cases.json.gz")),
                                 lab=_load_json(os.path.join(out_dir, "myfield_lab.json")))
            with open(mfp, "w", encoding="utf-8") as f:
                safejson.dump(mst, f, ensure_ascii=False, separators=(",", ":"))
        except Exception as e:  # noqa: BLE001
            errors.append(f"myfield: {type(e).__name__}: {str(e)[:80]}")
        try:   # 2.83.0 «مقارناتي»: the night's first two side by side, each followed to its end, and the next stock when one fails
            from engine import duo
            dup = os.path.join(out_dir, "duo.json")
            ml_ = _load_json(os.path.join(out_dir, "myfield_lab.json")) or {}
            dst = duo.update(_load_json(dup), bar_date, everyone, (locals().get("fst") or {}).get("days"),
                             think.load(os.path.join(ROOT, "data", "myfield_cases.json.gz") if out_dir == DOCS else os.path.join(out_dir, "myfield_cases.json.gz")),
                             dict(ml_.get("duo") or {}, cuts=ml_.get("cuts")), locals().get("fp_") or [], locals().get("preds_") or [],
                             ready=bool(locals().get("fp_")), old=(_load_json(os.path.join(out_dir, "myfield.json")) or {}).get("days"))
            if dst.get("today"):
                with open(dup, "w", encoding="utf-8") as f:
                    safejson.dump(dst, f, ensure_ascii=False, separators=(",", ":"))
        except Exception as e:  # noqa: BLE001
            errors.append(f"duo: {type(e).__name__}: {str(e)[:80]}")
        try:   # 2.88.0 المستقبل: where each stock stands for the next three months, and a list a week that is judged when they are over
            from engine import longview
            lvp = os.path.join(out_dir, "longview.json")
            lm_, lr_ = longview.load(os.path.join(ROOT, "data", "longview.json.gz") if out_dir == DOCS else os.path.join(out_dir, "longview.json.gz"))
            if lm_:
                lst_ = longview.update(_load_json(lvp), bar_date, fresh_all, lm_, lr_, only=set(fresh))
                if lst_.get("tonight"):
                    with open(lvp, "w", encoding="utf-8") as f:
                        safejson.dump(lst_, f, ensure_ascii=False, separators=(",", ":"))
        except Exception as e:  # noqa: BLE001
            errors.append(f"longview: {type(e).__name__}: {str(e)[:80]}")
        try:   # 2.89.0 المنافس في الظل: a second order of the same names, written down and judged beside the running one. It chooses nothing
            from engine import world
            wop = os.path.join(out_dir, "world.json")
            wm_ = world.load(os.path.join(ROOT, "data", "world_model.json.gz") if out_dir == DOCS else os.path.join(out_dir, "world_model.json.gz"))
            if wm_:
                wst_ = world.update(_load_json(wop), bar_date, fresh_all, everyone, (locals().get("fst") or {}).get("days"), wm_,
                                    ((locals().get("dst") or {}).get("book")), locals().get("fp_") or [])
                if wst_.get("today"):
                    with open(wop, "w", encoding="utf-8") as f:
                        safejson.dump(wst_, f, ensure_ascii=False, separators=(",", ":"))
        except Exception as e:  # noqa: BLE001
            errors.append(f"world: {type(e).__name__}: {str(e)[:80]}")
        try:   # 2.92.0 مراجعة نادر: the picks of فيلدي and مقارناتي against what happened, and ten things that must be true. It changes nothing
            from engine import pickcheck
            pcp = os.path.join(out_dir, "pickcheck.json")
            if locals().get("mst") and locals().get("dst"):
                pst_ = pickcheck.update(_load_json(pcp), bar_date, mst, dst, locals().get("fst"), everyone, _load_json(os.path.join(out_dir, "myfield_lab.json")),
                                        at=now.isoformat(timespec="minutes"))
                with open(pcp, "w", encoding="utf-8") as f:
                    safejson.dump(pst_, f, ensure_ascii=False, separators=(",", ":"))
        except Exception as e:  # noqa: BLE001
            errors.append(f"pickcheck: {type(e).__name__}: {str(e)[:80]}")
        try:   # 2.77.0 «اسأل فيلدي عن أي سهم»
            aq_ = myfield.ask(bar_date, locals().get("fp_") or [], locals().get("preds_") or [], everyone,
                              think.load(os.path.join(ROOT, "data", "myfield_ask_cases.json.gz") if out_dir == DOCS else os.path.join(out_dir, "myfield_ask_cases.json.gz")),
                              _load_json(os.path.join(out_dir, "myfield_lab.json")), myfield.falling(everyone))
            if aq_:
                with open(os.path.join(out_dir, "myfield_ask.json"), "w", encoding="utf-8") as f:
                    safejson.dump(aq_, f, ensure_ascii=False, separators=(",", ":"))
        except Exception as e:  # noqa: BLE001
            errors.append(f"myfield ask: {type(e).__name__}: {str(e)[:80]}")
        try:   # ideas Shady found and Shadia cleared (level 3+): followed forward on paper in their own book
            pipe = (_load_json(os.path.join(out_dir, "employee.json")) or {}).get("pipeline") or []
            mk = scout["market"]
            closed_gate = mk.get("regime") == "bear" and (mk.get("breadth50") if mk.get("breadth50") is not None else 100) < burst.GATE_BREADTH
            jr.record_shadow(journal, shadia.idea_signals(pipe, fresh, gated=closed_gate), bar_date, book_name="ideas")
        except Exception as e:  # noqa: BLE001
            errors.append(f"ideas: {type(e).__name__}: {str(e)[:80]}")
        follow()  # a pick recorded today has no bars after it yet; harmless
        try:  # the day's point-in-time snapshot (what the system knew today), kept for long-term learning
            arc_root = os.environ.get("ARCHIVE_DIR") or (os.path.join(ROOT, "data", "archive") if out_dir == DOCS
                                                         else os.path.join(out_dir, "archive"))
            archive.save(arc_root, bar_date, dfs, (uni or {}).get("profiles") or {},
                         [{k: d.get(k) for k in KEEP + ("action",)} for d in exe["decisions"]]
                         + [e for e in eligible if e["symbol"] not in {d["symbol"] for d in exe["decisions"]}],
                         market=scout["market"], market_extra=market_extra, levels=levels, version=version)
        except Exception as e:  # noqa: BLE001
            errors.append(f"archive: {type(e).__name__}: {str(e)[:80]}")
    final = state.get("final") or {"date": None, "watchlist": []}
    jsum = jr.summary(journal, (bt.get("system") or {}).get("avg_ret_pct"))
    exits = jr.recent_exits(journal, bar_date or str(now.date()))
    approved = [d for d in exe["decisions"] if d["action"] == "ادخل"]

    out = {"version": version, "generated_at": now.isoformat(timespec="seconds").replace("+00:00", "Z"),
           "provider": provider, "validated": validated, "mode": exe["mode"], "regime": scout["market"]["regime"],
           "session": session, "final": session == "closed", "bar_date": bar_date, "health": health,
           "app": _load_json(os.path.join(DOCS, "apk.json")),   # so the phone knows a newer app exists
           "calendar": dict(cal.export(today_cairo), learned=cal_notes[:10]),
           # bonus issues / splits repaired in the prices: the page re-scales your trades held over them
           "corp_actions": _corp_actions(health.get("adjusted") or [], splits_), "splits": splits_,
           # cash dividends of the last ~13 months (ex-date, EGP per share): the page credits them to your trades
           "dividends": divs_,
           "decision_date": final["date"], "live": live, "quotes": quotes,
           "spark": {s_: [round(float(x), 3) for x in dfs[s_]["close"].iloc[-63:]] for s_ in show if s_ in dfs
                     and s_ in set([e["symbol"] for e in exe["eligible"][:12]] + [d["symbol"] for d in exe["decisions"]]
                                   + [w["symbol"] for w in final.get("watchlist", [])]
                                   + [p["symbol"] for p in journal["positions"] if p["status"] in ("pending", "open")])},
           # open/high/low of the same 63 sessions: the app's "what if I had entered" test checks the stop and the
           # target inside each day (and a gap open below the stop), not only at the close
           "spark_ohl": {s_: [[round(float(o), 3), round(float(h), 3), round(float(lo), 3)] for o, h, lo in
                              zip(dfs[s_]["open"].iloc[-63:], dfs[s_]["high"].iloc[-63:], dfs[s_]["low"].iloc[-63:])]
                         for s_ in show if s_ in dfs and all(k in dfs[s_] for k in ("open", "high", "low"))
                         and s_ in set([e["symbol"] for e in exe["eligible"][:12]] + [d["symbol"] for d in exe["decisions"]]
                                       + [w["symbol"] for w in final.get("watchlist", [])]
                                       + [p["symbol"] for p in journal["positions"] if p["status"] in ("pending", "open")])},
           "spark_d": {s_: [str(x)[:10] for x in dfs[s_]["close"].iloc[-63:].index] for s_ in show if s_ in dfs
                       and s_ in set([e["symbol"] for e in exe["eligible"][:12]] + [d["symbol"] for d in exe["decisions"]]
                                     + [w["symbol"] for w in final.get("watchlist", [])]
                                     + [p["symbol"] for p in journal["positions"] if p["status"] in ("pending", "open")])},
           "levels": levels, "market_extra": market_extra,
           "selected": sorted(((kb or {}).get("live_selection") or {}).keys()), "momentum_now": mom_now, "momentum_paper": paper_m, "news_status": news_status,
           "confidence_test": ((kb or {}).get("confidence") or {}).get("test"),
           "stock_track_test": (kb or {}).get("stock_track_test"),
           "universe_size": scout["market"]["stocks_scanned"], "capital": capital, "market": scout["market"],
           "money": exe["money"],
           "account": {"paused_until": account.get("paused_until"), "pause_reason": account.get("pause_reason"),
                       "drawdown_pct": jsum.get("drawdown_pct"),
                       "active": len(jr.active(journal)), "slots": slots},
           "agents": {
               "scout": {"summary_ar": scout["summary_ar"], "patterns_today": scout["patterns_today"],
                         "bearish_today": scout["bearish_today"]},
               "analyst": {k: analyst[k] for k in ("summary_ar", "basis", "good_patterns", "setups", "pending")},
               "executive": {k: exe[k] for k in ("summary_ar", "mode", "gate_closed", "gate_reason_ar", "decisions", "rules")}},
           "watchlist": final["watchlist"],               # FINAL decision: what the phone notifies
           "preview": eligible[:4] if session == "open" else [],
           "exits": exits,
           "alerts": jr.alerts(journal, session, bar_date, int(now.timestamp() * 1000)) + strong_alerts(
               state.get("final"), exe, session) + decision_alert(state, state.get("final"), now) + (
               [{"id": "pause:" + account["paused_until"], "type": "risk", "symbol": "", "at": 0,
                 "title": "إيقاف مؤقت للدخول",
                 "body": (account.get("pause_reason") or f"سجل النظام خسر {exe['money']['kill_dd'] * 100:g}% من أعلى رصيد. "
                          f"مفيش صفقات جديدة لحد {account['paused_until']}").rstrip(".") + "، والصفقات المفتوحة بتكمل على خطتها."}]
               if account.get("paused_until") else []),
           "brief": None,
           "champion": {"status_ar": champion.status_ar(champ_st), "note": champ_note, "champion": champ_st.get("champion"),
                        "challenger": champ_st.get("challenger"), "score": champ_st.get("score"),
                        "history": (champ_st.get("history") or [])[-5:]},
           "drift": drift, "push_private": bool(os.environ.get("NTFY_TOPIC")),
           "journal": {"summary": jsum, "by_factor": jr.by_factor(journal),
                       "shadow": jr.shadow_summary(journal, (bt.get("system") or {}).get("avg_ret_pct")),
                       "burst": jr.shadow_summary(journal, book_name="burst"),
                       "ideas": jr.shadow_summary(journal, book_name="ideas"),
                       "signals": jr.paper_summary(journal, "signals", (bt or {}).get("signals_bench")),
                       "live_test": livetest.evaluate(journal, (bt or {}).get("system")),
                       "active": [p for p in journal["positions"] if p["status"] in ("pending", "open")],
                       "history": [p for p in journal["positions"] if p["status"] in jr.CLOSED][-20:]},
           "picks": approved, "errors": (errors + scout["errors"])[:60],
           "kb_date": (kb or {}).get("generated_at"), "disclaimer": "اشارات تحليلية وليست نصيحة مالية"}

    if provider == "yahoo" and session == "closed" and final.get("date") == bar_date and str(today_cairo) == str(bar_date):
        # booked the same evening only: a weekend of news before a Thursday-close booking would leak into the test
        try:   # the analyst desk: an AI picks from the most liquid stocks, judged forward only (engine/desk.py)
            from engine import desk
            dk = desk.run(os.path.join(out_dir, "desk.json"), os.environ.get("GEMINI_API_KEY", "").strip(), bar_date,
                          locals().get("stocks") or {}, (uni or {}).get("profiles") or {}, news_map,
                          {s_: d_["close"] for s_, d_ in dfs.items()}, [d["symbol"] for d in exe["decisions"]], out["errors"])
            out["desk"] = dk.get("summary")
        except Exception as e:  # noqa: BLE001
            out["errors"].append(f"desk: {type(e).__name__}: {str(e)[:80]}")
    if provider == "yahoo":
        refresh_brief(out_dir, out, bt, out["errors"])
    out["brief"] = _brief(out_dir, out, bt)
    out["alerts"] += brief_alert(out.get("brief"), bar_date)
    bk_ = _load(os.path.join(out_dir, "book.json")) or {}
    try:   # 2.67.0: the market rule opened or closed
        out["alerts"] += book_alert(bk_, state, bar_date, session, now)
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"book alert: {type(e).__name__}: {str(e)[:60]}")
    try:   # 2.40.7: tonight's فيلدي pick rings once, after the close
        out["alerts"] += myfield_alert(_load(os.path.join(out_dir, "myfield.json")), bar_date, session,
                                      now.astimezone(ZoneInfo("Africa/Cairo")).hour, (bk_.get("tonight") or {}).get("on"))
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"myfield alert: {type(e).__name__}: {str(e)[:60]}")
    try:   # Shady's latest message rings once on the phone
        emp = _load(os.path.join(out_dir, "employee.json")) or {}
        msgs = emp.get("messages") or []
        if msgs and msgs[-1].get("date") == (bar_date or ""):
            mm_ = msgs[-1]
            out["alerts"].append({"id": f"shady:{mm_['date']}", "type": "decision", "symbol": "", "at": 0,
                                  "title": "💬 رسالة من شادي", "body": mm_["text"][:220]})
    except Exception:  # noqa: BLE001
        pass
    if provider == "yahoo":   # the news desk: market feed, stock headlines, event alerts, the library
        try:
            watch = set(card_syms) | {p["symbol"] for p in journal["positions"] if p["status"] in ("pending", "open")}
            _, news_alerts = agency.run(out_dir, os.path.join(ROOT, "data", "library"), (uni or {}).get("profiles") or {},
                                        set(dfs), watch, now, out["errors"])
            out["alerts"] += [{k: v for k, v in a.items() if k != "made"} for a in news_alerts]
        except Exception as e:  # noqa: BLE001
            out["errors"].append(f"news desk: {type(e).__name__}: {str(e)[:80]}")
    try:   # 2.83.0 «مقارناتي»: what to sell, the gift, and (2.85.0) a headline to read about one of its names, from the news just read
        from engine import duo
        dup_ = os.path.join(out_dir, "duo.json")
        dst_ = _load(dup_)
        if dst_ and dst_.get("today"):
            nf_ = _load(os.path.join(out_dir, "news_feed.json")) or {}
            was_ = json.dumps(dst_.get("flags"), sort_keys=True)
            if json.dumps(duo.flag(dst_, (nf_.get("stock_items") or []) + (nf_.get("items") or []), now.strftime("%Y-%m-%d")).get("flags"), sort_keys=True) != was_:
                with open(dup_, "w", encoding="utf-8") as f:
                    safejson.dump(dst_, f, ensure_ascii=False, separators=(",", ":"))
            told_ = [d[r]["s"] for d in (_load(os.path.join(out_dir, "myfield.json")) or {}).get("days") or [] for r in ("main", "backup")
                     if ((d.get(r) or {}).get("f") or {}).get("act") == "sell"]
            out["alerts"] += duo.alerts(dst_, bar_date, session, now.astimezone(ZoneInfo("Africa/Cairo")).hour, told=told_)
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"duo alert: {type(e).__name__}: {str(e)[:60]}")
    if provider == "yahoo":
        try:   # who bought and who sold: market flows by investor group + per-company events (information only)
            whobuys.run(out_dir, os.path.join(ROOT, "data", "whobuys"), set(dfs), now, out["errors"])
        except Exception as e:  # noqa: BLE001
            out["errors"].append(f"who bought: {type(e).__name__}: {str(e)[:80]}")
    if provider == "yahoo":
        if "pushed" not in state:   # first run with server push: don't replay alerts that were already due
            state["pushed"] = [a["id"] for a in out["alerts"] if not a.get("at") or a["at"] <= int(now.timestamp() * 1000)]
        out["pushed"] = push_alerts(out["alerts"], state, int(now.timestamp() * 1000), out["errors"])
    state["sent"] = state.get("sent", [])[-200:]
    try:   # Shady watches the session with you (his room shows it live)
        cn_ = now.astimezone(ZoneInfo("Africa/Cairo"))
        if cn_.weekday() in (6, 0, 1, 2, 3) and dt.time(9, 45) <= cn_.time() <= dt.time(15, 30):
            shady_tick(out_dir, now, session, scout, exe, quotes or {}, out["alerts"])
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"shady: {type(e).__name__}: {str(e)[:60]}")
    out["teach_private"] = bool(os.environ.get("SHADY_TEACH_TOPIC"))
    if champ_st:
        champion.save(out_dir, champ_st)
    try:   # the team's scoreboard: each member's forward record with its sample size, information only (engine/scoreboard.py)
        from engine import daychange, scoreboard
        sb_p, jc_ = os.path.join(out_dir, "scoreboard.json"), _load(os.path.join(out_dir, "jumpcast.json"))
        sb_ = scoreboard.build(out, _load(os.path.join(out_dir, "employee.json")), jc_,
                               _load(os.path.join(out_dir, "desk.json")), now=now, nd=_load(os.path.join(out_dir, "nextday.json")))
        try:   # the team's "what changed since the last session" note (engine/daychange.py), information only
            sb_["daychange"] = daychange.update((_load(sb_p) or {}).get("daychange"), out, jc_)
        except Exception as e:  # noqa: BLE001
            out["errors"].append(f"daychange: {type(e).__name__}: {str(e)[:80]}")
        _save(sb_p, sb_)
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"scoreboard: {type(e).__name__}: {str(e)[:80]}")
    _save(os.path.join(out_dir, "signals.json"), out)
    _save(state_p, state)
    _save(journal_p, journal)
    print(f"v{version} [{exe['mode']}/{session}] bar {bar_date} | final decision of {final['date']}: "
          f"{[w['symbol'] for w in final['watchlist']]}")
    print(" ", scout["summary_ar"]); print("  analyst:", analyst["summary_ar"]); print("  executive:", exe["summary_ar"])
    print("  journal:", jsum, "| exits:", exits)
    return out


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["yahoo"]))

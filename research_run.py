"""Daily research (GitHub Actions): every EGX stock, 10 years of history ->
docs/patterns.json (what works on EGX), docs/backtest.json (3-agent system on unseen data), docs/universe.json."""
import json, os, re, sys, time, datetime as dt
import numpy as np
import pandas as pd
from engine import archive, confidence, momentum, movers, overfit, costs, data, knowledge, money, strategy, universe
from engine import safejson

ROOT = os.path.dirname(os.path.abspath(__file__))


def unexplained_move(max_cagr_move, changed, limit=10):
    """True only for a big result move that nothing in the run fingerprint explains."""
    return bool(max_cagr_move > limit and not changed)


def _jsonable(o):
    """numpy scalars -> plain Python (json can't write numpy bool/int)."""
    import numpy as np
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


# Risk-free alternative: CBE overnight deposit rate (20% since 1 Nov 2026). Update when the CBE moves it.
BANK_RATE_PCT = 20.0
BANK_RATE_NOTE = "عائد الإيداع لليلة واحدة في البنك المركزي (20% من 1 نوفمبر 2026)"
CAPITALS = [1000, 2500, 5000, 10000, 25000, 50000, 100000]
RULES = {"slippage": costs.SLIPPAGE_PCT, "risk_cap": money.RISK_CAP, "min_ratio": money.MIN_GAIN_COST,
         "kill_dd": money.KILL_DD}


def verdict_ar(sysr, capital=None, wf=None, fair_t=None):
    if fair_t and fair_t.get("ok") is False:   # 2.62.0: at a price a person can get, the patterns have no edge
        f, w = fair_t, fair_t.get("wf_summary") or {}
        return (f"بسعر تقدر تشتري بيه فعلًا (متوسط سعر الجلسة الجاية) أنماط النظام ما بتكسبش: {w.get('cagr_pct', 0):g}% في السنة على "
                f"{w.get('years', 0)} سنين، كسبان في {w.get('positive', 0)} منهم، ونجح {f['passed_fair']} نمط من {f['tested']}. "
                f"الأرقام القديمة كانت بتشتري بسعر الفتح في البيانات، وهو نفس إقفال امبارح في {f.get('stale_open_pct') or 0:g}% من الأيام. "
                "ما تشتريش بإشارات النظام ده بفلوس حقيقية.")
    if not sysr.get("trades"):
        return "مفيش نمط نجح بشكل مؤكد في الجزء الأول من التاريخ، فالنظام ما دخلش صفقات في فترة الاختبار."
    if sysr["validated"]:
        v = "النظام تفوّق على اختيار أسهم عشوائية في نفس الأيام، على فترة ما شافهاش قبل كده، والفرق مؤكد إحصائيًا."
    elif (sysr.get("edge_pct") or 0) > 0:
        v = "النظام كسب أكتر من متوسط السوق في نفس الأيام، لكن الفرق لسه مش مؤكد إحصائيًا."
    else:
        return "النظام ما تفوّقش على اختيار أسهم عشوائية في نفس الأيام، ومحتاج تعديل قبل الاعتماد عليه."
    if capital and sysr.get("cagr_pct") is not None:
        c = sysr["cagr_pct"]
        if c < BANK_RATE_PCT:
            v += f" لكن بعد عمولات ثاندر الحقيقية على {capital:,.0f} جنيه، عائده السنوي ({c:g}%) أقل من فايدة البنك ({BANK_RATE_PCT:g}%)."
        else:
            v += f" وبعد عمولات ثاندر الحقيقية على {capital:,.0f} جنيه، عائده السنوي في الاختبار {c:g}% مقابل {BANK_RATE_PCT:g}% في البنك."
        ix = sysr.get("index_cagr_pct")
        if ix is not None and c is not None and ix > c:
            v += (f" لكن لازم تعرف إن شراء كل الأسهم بالتساوي والاحتفاظ بيها في نفس الفترة عمل {ix:g}% في السنة، يعني أعلى من النظام. "
                  f"المقارنة بالتفصيل في تاب الثقة.")
        elif ix is not None and c is not None:
            v += f" والسوق كله في نفس الفترة عمل {ix:g}% في السنة."
    ws = wf_summary(wf) if wf else None
    if ws and ws.get("cagr_pct") is not None and ws["years"] >= 3:
        w = ws["cagr_pct"]
        v += (f" الأهم: في الاختبار سنة بسنة (أنماط كل سنة اتختارت من السنين اللي قبلها بس، زي ما النظام بيشتغل فعلًا) "
              f"عائده {w:g}% في السنة على {ws['years']} سنين، كسبان في {ws['positive']} منهم"
              + (f"، يعني أقل من فايدة البنك النهارده ({BANK_RATE_PCT:g}%). اعتبره أداة مساعدة مش مصدر دخل مضمون."
                 if w < BANK_RATE_PCT else "."))
    return v


def capital_grid(stocks, mkt, kb, C, industry=None):
    """Real-cost results for several account sizes and 1 or 2 positions: how much money the system needs."""
    rows = []
    for cap in CAPITALS:
        best = None
        for slots in ((1, 2, 3) if cap >= 10000 else (1, 2)):   # big accounts: a 3rd slot (liquidity caps each order)
            r = knowledge.system_backtest(stocks, mkt, kb, max_pos=slots, capital=cap, cands=C, n_random=20,
                                          slippage=RULES["slippage"], risk_cap=RULES["risk_cap"],
                                          min_ratio=RULES["min_ratio"], kill_dd=RULES["kill_dd"], industry=industry)
            row = {"capital": cap, "slots": slots, "trades": r.get("trades", 0), "avg_ret_pct": r.get("avg_ret_pct"),
                   "avg_cost_pct": r.get("avg_cost_pct"), "win_rate_pct": r.get("win_rate_pct"),
                   "cagr_pct": r.get("cagr_pct"), "max_drawdown_pct": r.get("max_drawdown_pct"),
                   "avg_value_egp": r.get("avg_value_egp"), "profit_factor": r.get("profit_factor"),
                   "sharpe": r.get("sharpe"), "expectancy_pct": r.get("expectancy_pct"),
                   "avg_win_pct": r.get("avg_win_pct"), "avg_loss_pct": r.get("avg_loss_pct"),
                   "cagr_wo_top5_pct": (r.get("without_top5") or {}).get("cagr_pct"), "top5_share_pct": r.get("top5_share_pct"),
                   "mtm_max_drawdown_pct": r.get("mtm_max_drawdown_pct"), "exposure_pct": r.get("exposure_pct")}
            row["beats_bank"] = bool(row["cagr_pct"] is not None and row["cagr_pct"] > BANK_RATE_PCT)
            row["per_year"] = knowledge.per_year(r.get("trade_list", []))
            rows.append(row)
        best = _pick([x for x in rows if x["capital"] == cap and x["trades"]])
        if best:
            best["best"] = True
    good = [r for r in rows if r.get("best") and r["trades"] >= 30 and (r["cagr_pct"] or -99) >= BANK_RATE_PCT + 10]
    return rows, (min(r["capital"] for r in good) if good else None)


MAX_DD_OK = -25.0   # an experienced trader won't accept a strategy that historically lost a quarter of the account


def _pick(rows):
    """Best setting for one capital: the highest annual return among those whose worst drawdown stayed
    above MAX_DD_OK; if none did, the best return per unit of drawdown."""
    if not rows:
        return None
    safe = [r for r in rows if (r["max_drawdown_pct"] or -100) >= MAX_DD_OK]
    if safe:
        return max(safe, key=lambda r: r["cagr_pct"] or -99)
    return max(rows, key=lambda r: (r["cagr_pct"] or -99) / max(abs(r["max_drawdown_pct"] or 100), 1))


def best_slots(rows, capital):
    """Slots for the user's capital: the better of 1/2 at the nearest tested capital not above it."""
    caps = sorted({r["capital"] for r in rows})
    near = max([c for c in caps if c <= capital] or caps[:1])
    b = [r for r in rows if r["capital"] == near and r.get("best")]
    return b[0]["slots"] if b else 2


def usd_view(sysr, kb, provider):
    """Same results in US dollars (EGP=X): separates real gains from the pound's devaluation."""
    if provider != "yahoo" or not sysr.get("trades"):
        return None
    try:
        fx = data.yahoo("EGP=X", "10y")["close"]
    except Exception:
        return None
    f0 = fx[fx.index >= kb["_split"]]
    if f0.empty:
        return None
    k = float(f0.iloc[-1] / f0.iloc[0])
    yrs = sysr["years"]
    tot = (1 + sysr["total_return_pct"] / 100) / k - 1
    idx = (1 + sysr["index_buy_hold_pct"] / 100) / k - 1
    return {"egp_per_usd_start": round(float(f0.iloc[0]), 2), "egp_per_usd_end": round(float(f0.iloc[-1]), 2),
            "system_total_usd_pct": round(tot * 100, 1), "system_cagr_usd_pct": round(((1 + tot) ** (1 / yrs) - 1) * 100, 1),
            "index_total_usd_pct": round(idx * 100, 1)}


VARIANT_EQ = {}   # every system variant judged this run -> month-end equity (for the overfitting checks)


def _keep(key, r):
    if r and r.get("monthly_eq"):
        VARIANT_EQ[key] = r["monthly_eq"]


def _real(stocks, mkt, kb, C, capital, slots, n_random=20, **kw):
    args = dict(slippage=RULES["slippage"], risk_cap=RULES["risk_cap"], min_ratio=RULES["min_ratio"],
                kill_dd=RULES["kill_dd"])
    args.update(kw)
    return knowledge.system_backtest(stocks, mkt, kb, max_pos=slots, capital=capital, cands=C, n_random=n_random, **args)


EXTRA_TRIALS = 12 + 2 + 1 + 4 + 3 + 1 + 2 + 6   # + idle cash in the market + 2 new-information signals + 1.4.0 (RS rank x3, RS filter, 52w filter, 200d gate)


def chase_cands(stocks, kb, C, jump=0.05, vol=1.5, near_high=None, vol_up=False):
    """Candidates for 'buy the big riser': a 5%+ day on 1.5x volume, ranked by the jump; same validity,
    stop-size and next-open rules as the system's own candidates.
    near_high=0.3: Stockbee's momentum burst - the close is in the top 30% of the day's range (no fade);
    vol_up: volume above the day before."""
    from collections import defaultdict
    split, cands = kb["_split"], defaultdict(list)
    for si, st in enumerate(stocks):
        c = st["close"]
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.r_[np.nan, c[1:] / c[:-1] - 1]
            ok = (st["valid"] & np.asarray(st["dates"] >= split) & st["gap_ok"] & (r >= jump)
                  & (st["vol_ratio"] >= vol) & (st["risk"] <= 8))
            if near_high is not None:
                rng = st["high"] - st["low"]
                ok = ok & ((rng <= 0) | (st["close"] >= st["high"] - near_high * rng))
            if vol_up:
                v = st["volume"]
                ok = ok & (v > np.r_[np.nan, v[:-1]])
        for i in np.flatnonzero(ok):
            cands[st["dates"][i]].append((float(r[i]), si, i))
    return {"cands": cands, "pool": C["pool"], "sel": C["sel"], "bear": C["bear"], "end": None, "trend": None}


def year_kbs(stocks, mkt, kb, min_years=3):
    """Pattern selection redone at the start of each calendar year with only the years before it."""
    base = kb["_base"]
    first, last = base.index[0], mkt["ew"].index[-1]
    out = []
    for y in range(first.year + min_years, last.year + 1):
        split, end = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y + 1}-01-01")
        if (split - first).days < min_years * 365:
            continue
        out.append((y, {"patterns": knowledge.pattern_table(stocks, base, split), "_base": base, "_split": split}, end))
    return out


def walk_forward(stocks, mkt, kb, capital, slots, min_years=3, ykbs=None, trend=None, industry=None):
    """Each calendar year traded with patterns re-selected on ALL earlier years only (never on that year)."""
    last = mkt["ew"].index[-1]
    rows = []
    for y, kby, end in (ykbs if ykbs is not None else year_kbs(stocks, mkt, kb, min_years)):
        C = knowledge._candidates(stocks, kby, True, end=end, trend=trend)
        r = _real(stocks, mkt, kby, C, capital, slots, n_random=100, industry=industry)
        rows.append({"year": y, "patterns": len(C["sel"]), "trades": r.get("trades", 0),
                     "avg_ret_pct": r.get("avg_ret_pct"), "win_rate_pct": r.get("win_rate_pct"),
                     "account_pct": r.get("total_return_pct"), "index_pct": r.get("index_buy_hold_pct"),
                     "max_drawdown_pct": r.get("max_drawdown_pct"), "beats_random_pct": r.get("beats_random_pct"),
                     "partial": bool(end > last)})
    return rows


def wf_summary(wf):
    full = [y for y in wf if not y["partial"] and y["trades"]]
    eq = 1.0
    for y in wf:
        eq *= 1 + (y["account_pct"] or 0) / 100
    eqf = 1.0
    for y in full:
        eqf *= 1 + (y["account_pct"] or 0) / 100
    cagr = round((eqf ** (1 / len(full)) - 1) * 100, 1) if full and eqf > 0 else None
    return {"years": len(full), "positive": sum(1 for y in full if (y["account_pct"] or 0) > 0), "total_pct": round((eq - 1) * 100, 1),
            "cagr_pct": cagr}


def monte_carlo(sysr, months=12, n=4000, seed=11):
    """Reshuffle the tested trades into thousands of possible years: the range of results and drawdowns."""
    L, rate = sysr.get("trade_list") or [], sysr.get("trades_per_month") or 0
    if not L or not rate:
        return None
    rng = np.random.default_rng(seed)
    finals, dds = np.empty(n), np.empty(n)
    for s in range(n):
        eq = peak = 1.0
        mdd = 0.0
        for idx in rng.integers(0, len(L), rng.poisson(rate * months)):
            x = L[idx]
            eq *= 1 + x["r"] / 100 * x.get("w", 0.5)
            peak = max(peak, eq)
            mdd = min(mdd, eq / peak - 1)
        finals[s], dds[s] = eq - 1, mdd
    q = lambda a, p: round(float(np.percentile(a, p)) * 100, 1)
    return {"months": months, "paths": n, "median_pct": q(finals, 50), "p10_pct": q(finals, 10), "p90_pct": q(finals, 90),
            "p_loss_pct": round(float((finals < 0).mean() * 100), 1),
            "p_below_bank_pct": round(float((finals * 100 < BANK_RATE_PCT * months / 12).mean() * 100), 1),
            "dd_median_pct": q(dds, 50), "dd_bad_pct": q(dds, 10), "p_dd20_pct": round(float((dds <= -0.20).mean() * 100), 1)}


def robustness(stocks, mkt, kb, C, capital, slots, industry=None):
    """Same picks with 9 different stop/target settings: a real edge shouldn't hinge on one setting."""
    rows = []
    for sm in (1.0, 1.5, 2.0):
        for tm in (2.0, 2.5, 3.0):
            r = _real(stocks, mkt, kb, knowledge.exit_variant(stocks, C, sm, tm), capital, slots, n_random=10,
                      industry=industry)
            rows.append({"stop_atr": sm, "target_atr": tm, "trades": r.get("trades", 0), "avg_ret_pct": r.get("avg_ret_pct"),
                         "cagr_pct": r.get("cagr_pct"), "max_drawdown_pct": r.get("max_drawdown_pct")})
    return rows


VARIANTS = [("base", None, False), ("trend200", "sma200", False), ("trend100", "sma100", False),
            ("industry", None, True), ("trend200+industry", "sma200", True)]
VARIANT_AR = {"base": "النظام الحالي", "trend200": "+ السهم فوق متوسط 200 يوم", "trend100": "+ السهم فوق متوسط 100 يوم",
              "industry": "+ صفقة واحدة في كل قطاع", "trend200+industry": "+ فوق متوسط 200 + قطاع واحد"}


def ab_tests(stocks, mkt, kb, capital, slots, ykbs, industry_map):
    """Each candidate filter is judged on walk-forward years, drawdown and robustness against the current
    system, and adopted only if it does at least as well on all three (otherwise the system stays as is)."""
    rows = []
    for name, trend, ind in VARIANTS:
        if ind and not industry_map:
            continue
        imap = industry_map if ind else None
        C = knowledge._candidates(stocks, kb, True, trend=trend)
        r = _real(stocks, mkt, kb, C, capital, slots, n_random=50, industry=imap)
        wfs = wf_summary(walk_forward(stocks, mkt, kb, capital, slots, ykbs=ykbs, trend=trend, industry=imap))
        rob = robustness(stocks, mkt, kb, C, capital, slots, industry=imap)
        rows.append({"name": name, "label_ar": VARIANT_AR[name], "trend": trend, "industry_guard": ind,
                     "trades": r.get("trades", 0), "avg_ret_pct": r.get("avg_ret_pct"), "cagr_pct": r.get("cagr_pct"),
                     "max_drawdown_pct": r.get("max_drawdown_pct"), "wf_years": wfs["years"],
                     "wf_positive": wfs["positive"], "wf_total_pct": wfs["total_pct"],
                     "robust": sum(1 for x in rob if (x["cagr_pct"] or -99) > 0)})
    base, adopted = rows[0], rows[0]
    for r in rows[1:]:
        if (r["trades"] >= 30 and r["wf_positive"] >= base["wf_positive"] and r["robust"] >= base["robust"] - 1
                and (r["max_drawdown_pct"] or -100) >= (base["max_drawdown_pct"] or -100) - 2
                and r["wf_total_pct"] > adopted["wf_total_pct"]):
            adopted = r
    for r in rows:
        r["adopted"] = r is adopted
    return rows, adopted


def luck(stocks, mkt, kb, C, capital, slots, industry=None, n=30):
    """The same system run 30 times, each time missing a random 10% of its signals (orders that didn't fill):
    one different trade changes which stock takes the next free slot, so this shows how much of a single
    backtest number is the luck of the exact trade sequence."""
    rs = [_real(stocks, mkt, kb, C, capital, slots, n_random=5, industry=industry, jitter=k) for k in range(n)]
    cg = np.array([r.get("cagr_pct") if r.get("cagr_pct") is not None else np.nan for r in rs], float)
    dd = np.array([r.get("max_drawdown_pct") if r.get("max_drawdown_pct") is not None else np.nan for r in rs], float)
    if np.isnan(cg).all():
        return None
    q = lambda a, p: round(float(np.nanpercentile(a, p)), 1)
    return {"runs": n, "cagr_p10": q(cg, 10), "cagr_median": q(cg, 50), "cagr_p90": q(cg, 90),
            "dd_median": q(dd, 50), "dd_p10": q(dd, 10), "share_above_bank_pct": round(float(np.nanmean(cg > BANK_RATE_PCT) * 100), 1)}


def trust_checks(sysr, wf, mc, rob, stress, fdr_n, capital, min_cap, lk=None, ov=None):
    """Plain pass/fail list an experienced trader would ask for before risking real money."""
    out = []

    def add(key, ok, label, detail):
        out.append({"key": key, "ok": bool(ok), "label_ar": label, "detail_ar": detail})

    add("random", sysr.get("validated"), "التفوق على الاختيار العشوائي",
        f"أحسن من {sysr.get('beats_random_pct', 0):g}% من 300 اختيار عشوائي في نفس الأيام (t = {sysr.get('t')})")
    full = [y for y in wf if not y["partial"] and y["trades"]]
    pos = [y for y in full if (y["account_pct"] or 0) > 0]
    add("years", full and len(pos) >= 2 * len(full) / 3, "الكسب سنة بسنة",
        f"كسبان في {len(pos)} من {len(full)} سنة، وكل سنة اتختارت أنماطها من السنين اللي قبلها بس" if full else "مفيش سنين كفاية")
    if len(full) >= 3:
        last, prev = full[-1]["avg_ret_pct"] or 0, np.mean([y["avg_ret_pct"] or 0 for y in full[:-1]])
        add("decay", last >= 0.5 * prev, "ثبات الميزة مع الوقت",
            f"متوسط الصفقة آخر سنة كاملة {last:+.2f}% مقابل {prev:+.2f}% قبلها")
    add("bank", (sysr.get("cagr_pct") or -99) > BANK_RATE_PCT, f"المقارنة بالبنك ({BANK_RATE_PCT:g}%) على {capital:,.0f} جنيه",
        f"العائد السنوي بعد العمولات الحقيقية {sysr.get('cagr_pct')}%")
    add("stress", (stress.get("cagr_pct") or -99) > BANK_RATE_PCT, "تحمل تنفيذ أسوأ من المتوقع",
        f"لو فرق التنفيذ 2.5 ضعف: العائد السنوي {stress.get('cagr_pct')}%")
    if mc:
        add("drawdown", mc["p_dd20_pct"] < 25, "احتمال الخسارة الكبيرة",
            f"احتمال هبوط 20% أو أكتر خلال سنة: {mc['p_dd20_pct']:g}% (من {mc['paths']} سيناريو)")
    good = [r for r in rob if (r["cagr_pct"] or -99) > 0]
    add("robust", len(good) >= 6, "عدم الاعتماد على إعداد واحد محظوظ",
        f"{len(good)} من {len(rob)} إعدادات وقف/هدف مختلفة كسبانة")
    if lk:
        add("luck", lk["cagr_p10"] > 0 and lk["cagr_median"] > BANK_RATE_PCT, "النتيجة مش ضربة حظ",
            f"لو {lk['runs']} مرة فاتتك 10% من الإشارات عشوائيًا: العائد السنوي غالبًا {lk['cagr_median']:g}% "
            f"(من {lk['cagr_p10']:g}% لـ {lk['cagr_p90']:g}%)")
    wo = sysr.get("without_top5") or {}
    if wo:
        add("concentration", (wo.get("cagr_pct") or -99) > 0 and (sysr.get("top5_share_pct") or 100) < 50,
            "النتيجة مش معتمدة على كام صفقة",
            f"من غير أكبر 5 صفقات: العائد السنوي {wo.get('cagr_pct')}%، والـ5 دول لوحدهم جابوا "
            f"{sysr.get('top5_share_pct')}% من المكسب")
    if ov and ov.get("pbo") and ov.get("dsr"):
        P, D = ov["pbo"]["pbo"], ov["dsr"]["dsr"]
        add("overfit", P < 0.5 and D >= 0.95, "مش أحسن إعداد بالصدفة",
            f"احتمال إن الإعداد المختار محظوظ (PBO): {P * 100:.0f}% من {ov['pbo']['splits']} تقسيمة • "
            f"احتمال إن الميزة حقيقية بعد حساب {ov['dsr']['trials']} تجربة (Deflated Sharpe): {int(D * 1000) / 10:g}%")
    add("fdr", fdr_n > 0, "اختبار الصدفة الإحصائية",
        f"{fdr_n} نمط عدّى اختبار الاكتشافات الكاذبة (Benjamini-Hochberg) من الأنماط المختارة")
    add("capital", min_cap is not None and capital >= min_cap, "كفاية رأس المال للعمولات",
        f"أقل رأس مال يستاهل: {min_cap:,.0f} جنيه" if min_cap else "ولا رأس مال في الجدول عدّى البنك بفرق مريح")
    return out


LIMIT_PCT = 20.0        # EGX daily price limit for the active markets, from the last reference price
HALT_PCT = 10.0         # a 10% move halts the stock for ten minutes, then it trades again


def limit_days(dfs, stocks, trade_list):
    """How often the market's own circuit breakers could have stopped an exit from filling.

    EGX halts a stock for ten minutes at a 10% move and caps the day at 20% from the reference price. A halt
    does not stop a stop-loss from filling later in the day, so the only case that really blocks an exit is a
    day that ends pinned at the limit. This counts both, and how many of the system's own stop exits landed
    on such a day, so the stop stress rests on measurement instead of assumption."""
    big = pinned = total = 0
    for df in dfs.values():
        c = df["close"].to_numpy(float)
        if len(c) < 3:
            continue
        mv = np.abs(c[1:] / c[:-1] - 1) * 100
        total += len(mv)
        big += int((mv >= HALT_PCT - 0.5).sum())
        pinned += int((mv >= LIMIT_PCT - 1.0).sum())
    by = {st["sym"]: st for st in stocks}
    stop_on_limit = stop_total = 0
    for t in trade_list or []:
        if not (t.get("g", 0) < 0 and abs(t["g"]) >= 0.9 * t.get("k", 1e9)) or not t.get("x"):
            continue
        stop_total += 1
        st = by.get(t.get("s"))
        if st is None:
            continue
        try:
            j = int(st["dates"].get_loc(np.datetime64(t["x"])))
        except KeyError:
            continue
        if j > 0 and abs(st["close"][j] / st["close"][j - 1] - 1) * 100 >= LIMIT_PCT - 1.0:
            stop_on_limit += 1
    return {"limit_pct": LIMIT_PCT, "halt_pct": HALT_PCT, "stock_days": total,
            "halt_days_pct": round(100 * big / total, 3) if total else None,
            "pinned_days_pct": round(100 * pinned / total, 3) if total else None,
            "stop_exits": stop_total, "stop_exits_on_pinned_day": stop_on_limit}


def dividend_estimate(profiles, traded):
    """Roughly what buying and holding would have paid in dividends, which the price index leaves out.

    Two numbers: the market-cap-weighted yield of the 30 biggest companies (an EGX30 stand-in) and the median
    yield across the stocks actually traded (for the equal-weight benchmark). Today's yields stand in for the
    whole period, so this is an estimate, not a measurement - and it is before the tax on dividends."""
    rows = [((p_ or {}).get("market_cap_basic") or 0, (p_ or {}).get("dividends_yield"), s_)
            for s_, p_ in (profiles or {}).items() if s_ in traded]
    rows = [(c, y, s_) for c, y, s_ in rows if isinstance(y, (int, float)) and 0 < y < 40]
    if len(rows) < 8:
        return None
    top = sorted(rows, key=lambda r: -r[0])[:30]
    w = sum(c for c, _, _ in top)
    idx_y = sum(c * y for c, y, _ in top) / w if w else None
    ys = sorted(y for _, y, _ in rows)
    ew_y = ys[len(ys) // 2]
    return {"index_pct": round(float(idx_y), 2) if idx_y else None, "ew_pct": round(float(ew_y), 2),
            "stocks": len(rows)}


LEDGER = os.path.join(ROOT, "data", "research_ledger.jsonl")
HOLDOUT_START = "2026-12-09"   # = engine.livetest.START: from here on, nothing has been looked at by a change


def research_ledger(version, sysr, ov, out_dir, path=None):
    """One line per research run in data/research_ledger.jsonl (kept in git): which version, how many variants
    it judged, and what the unseen period showed. Every version is another look at the same history, so the
    count of versions is the honest answer to "how many things were tried before this one looked good?"."""
    if path is None:   # the real ledger only for the real run (tests write into their own folder)
        docs = os.path.abspath(os.path.join(ROOT, "docs"))
        path = LEDGER if os.path.abspath(out_dir) == docs else os.path.join(out_dir, "research_ledger.jsonl")
    row = {"date": _now()[:10], "version": version, "variants": (ov or {}).get("variants"),
           "trials": (ov or {}).get("trials_counted"),
           "pbo": ((ov or {}).get("pbo") or {}).get("pbo"), "dsr": ((ov or {}).get("dsr") or {}).get("dsr"),
           "oos_trades": sysr.get("trades"), "oos_avg_ret_pct": sysr.get("avg_ret_pct"),
           "cagr_pct": sysr.get("cagr_pct"), "mtm_dd_pct": sysr.get("mtm_max_drawdown_pct")}
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(x) for x in f if x.strip()]
    # 2.52.3: a second run of the same version on the same day whose numbers CHANGED (new data, another night) is
    # written too. Before, only the first run of a (day, version) was kept, so "last" kept showing that morning's
    # numbers (e.g. 359 trades / PBO 0.2) while backtest.json already said 327 trades / PBO 0.457.
    if not rows or rows[-1] != row:
        rows.append(row)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    versions = sorted({r["version"] for r in rows if r.get("version")})
    return {"runs": len(rows), "versions": len(versions), "first": rows[0]["date"] if rows else None,
            "holdout_start": HOLDOUT_START, "last": rows[-1] if rows else None}


def main(provider="yahoo", period="10y", out_dir=None, symbols=None):
    t0 = time.time()
    out_dir = out_dir or os.path.join(ROOT, "docs")
    version = open(os.path.join(ROOT, "VERSION")).read().strip()
    syms = symbols or (universe.ALL if provider == "yahoo" else [f"S{i}.CA" for i in range(30)])
    if provider == "yahoo" and not symbols:  # every listed EGX stock TradingView knows, not just our fixed list
        sym_cache = os.path.join(ROOT, ".cache", "prices", "_symbols.json")
        try:
            tv = data.tradingview_profiles()
            extra = [s for s, p in tv.items() if re.fullmatch(r"[A-Z]{2,6}\.CA", s) and p.get("market_cap_basic")]
            syms = list(dict.fromkeys(list(syms) + sorted(extra)))
            os.makedirs(os.path.dirname(sym_cache), exist_ok=True)
            json.dump(syms, open(sym_cache, "w"))
        except Exception:  # noqa: BLE001 - the list from the last good run, so the universe doesn't shrink
            try:
                syms = list(dict.fromkeys(list(syms) + json.load(open(sym_cache))))
            except Exception:  # noqa: BLE001
                pass
    dfs, _, _, errors = data.fetch_universe(provider, period, syms, with_index=False,
                                            cache_dir=os.path.join(ROOT, ".cache", "prices") if provider == "yahoo" else None,
                                            stable_source=True)
    stocks = []
    for s, df in dfs.items():
        try:
            stocks.append(knowledge.prepare(s, df))
        except Exception as e:
            errors.append(f"{s}: {e!r}"[:120])
    bad = {st["sym"]: int(knowledge.jump_mask(st["open"], st["close"]).sum()) for st in stocks}
    bad = {s_: n for s_, n in bad.items() if n >= knowledge.BAD_JUMPS}
    if bad:  # broken price history: out of every test and off the live list
        stocks = [st for st in stocks if st["sym"] not in bad]
        errors.append("dropped, broken price history (impossible jumps): "
                      + ", ".join(f"{s_}:{n}" for s_, n in sorted(bad.items(), key=lambda x: -x[1])))
    mkt = knowledge.market(stocks)
    kb = knowledge.build_kb(stocks, mkt)
    try:  # what archived cards (point-in-time) did afterwards, by what the system knew that day
        arc_eval = archive.evaluate(os.path.join(ROOT, "data", "archive"), dfs)
    except Exception as e:  # noqa: BLE001
        arc_eval = None
        errors.append(f"archive: {type(e).__name__}: {str(e)[:80]}")
    jumps = {st["sym"]: st.get("jumps") for st in stocks if st.get("jumps")}
    if jumps:  # these windows are left out of every test
        errors.append("price jumps beyond EGX limits (windows excluded): " + ", ".join(f"{s}:{len(v)}" for s, v in sorted(jumps.items())))
    capital = float(os.environ.get("CAPITAL") or 5000)
    brief = lambda r: {k: v for k, v in r.items() if k not in ("recent_trades", "trade_list")}
    C = knowledge._candidates(stocks, kb, gap_rule=True)
    ref = knowledge.system_backtest(stocks, mkt, kb, cands=C)               # old model: fixed 0.10%/side, 2 slots
    sys_any = knowledge.system_backtest(stocks, mkt, kb, gap_rule=False)    # reference: always fill at open
    grid, min_cap = capital_grid(stocks, mkt, kb, C)
    slots = best_slots(grid, capital)
    profiles = {}
    if provider == "yahoo":
        try:
            profiles = data.tradingview_profiles()
        except Exception as e:  # noqa: BLE001
            errors.append(f"profiles: {type(e).__name__}: {str(e)[:80]}")
        try:  # 2.97.0: keep the sector history (data/sectors.json), so a stock can be judged against its sector later
            from engine import sectors as _sectors
            _sectors.record(profiles, str(pd.Timestamp.now(tz="Africa/Cairo").date()))
        except Exception as e:  # noqa: BLE001
            errors.append(f"sectors: {type(e).__name__}: {str(e)[:80]}")
    if provider == "yahoo":
        try:  # ex-dividend dates (own request so a rejected column can't break the profiles)
            for s_, dv in data.tradingview_dividends().items():
                profiles.setdefault(s_, {}).update(dv)
        except Exception as e:  # noqa: BLE001
            errors.append(f"dividends: {type(e).__name__}: {str(e)[:80]}")
    if provider == "yahoo":
        for col, key in (("price_book_ratio", "pb"), ("price_book_fq", "pb"), ("earnings_per_share_basic_ttm", "eps"),
                         ("total_revenue_yoy_growth_ttm", "rev_growth"), ("net_income_yoy_growth_ttm", "ni_growth"),
                         ("free_cash_flow_ttm", "fcf"), ("return_on_invested_capital", "roic"), ("current_ratio", "current_ratio")):
            try:
                for s_, v_ in data.tradingview_column(col).items():
                    profiles.setdefault(s_, {}).setdefault(key, v_)
            except Exception:  # noqa: BLE001 - that column isn't offered for EGX
                pass
    industry_map = {s: p["industry"] for s, p in profiles.items() if p.get("industry")}
    ykbs = year_kbs(stocks, mkt, kb)
    cap_eval = max(capital, min_cap or capital)
    ab, adopted = ab_tests(stocks, mkt, kb, cap_eval, best_slots(grid, cap_eval), ykbs, industry_map)
    trend, imap = adopted["trend"], (industry_map if adopted["industry_guard"] else None)
    if trend or imap:
        C = knowledge._candidates(stocks, kb, gap_rule=True, trend=trend)
        # the capital table must show the system as it will actually trade (with the adopted filters)
        grid, min_cap = capital_grid(stocks, mkt, kb, C, imap)
        slots = best_slots(grid, capital)   # the headline must trade the slots this (final) table picks
    # confidence model: trained on the in-sample years, judged on the unseen years
    today = mkt["ew"].index[-1] + pd.Timedelta(days=1)
    live_tab = knowledge.pattern_table(stocks, kb["_base"], today)
    live_selection = {p["name"]: p["is"]["edge_pct"] for p in live_tab if p["direction"] > 0 and p["is_selected"]}
    live_veto = [p["name"] for p in live_tab if p["direction"] < 0 and p["is_selected"]]
    track, track_all, track_test = {}, {}, None
    try:  # each stock's own record with the system's patterns (all history), and whether such a record predicts
        track, track_all = knowledge.stock_track(stocks, live_selection)
        track_test = knowledge.stock_track_test(stocks, C["sel"], kb["_split"])
    except Exception as e:  # noqa: BLE001
        errors.append(f"stock_track: {type(e).__name__}: {str(e)[:80]}")
    conf_model, model_test = None, None
    mkt = confidence.add_sectors(stocks, mkt, industry_map)
    hmm_params = None
    try:  # hidden market regime, fitted on the in-sample years only
        ew_ = mkt["ew"]
        r_ = np.log(ew_ / ew_.shift(1))
        hmm_params = confidence.fit_hmm(r_[r_.index < kb["_split"]].to_numpy())
        mkt = confidence.add_hmm(mkt, hmm_params)
    except Exception as e:  # noqa: BLE001
        errors.append(f"hmm: {type(e).__name__}: {str(e)[:80]}")
    try:
        conf_model = confidence.train(stocks, mkt, {"sel": C["sel"], "bear": C["bear"]},
                                      {"sel": live_selection, "bear": live_veto}, kb["_split"])
    except Exception as e:  # noqa: BLE001 - the research must still publish everything else
        errors.append(f"confidence: {type(e).__name__}: {str(e)[:100]}")
    if conf_model:
        is_m = conf_model.pop("_is_model")
        conf_model["hmm"] = hmm_params
        scores = {st["sym"]: confidence.predict(is_m, confidence.matrix(st, mkt, C["sel"])[0]) for st in stocks}
        Cm = knowledge._candidates(stocks, kb, gap_rule=True, trend=trend, scores=scores)
        sl_e = best_slots(grid, cap_eval)
        rb = _real(stocks, mkt, kb, C, cap_eval, sl_e, n_random=50, industry=imap)
        rm = _real(stocks, mkt, kb, Cm, cap_eval, sl_e, n_random=50, industry=imap)
        pick = lambda r: {k: r.get(k) for k in ("trades", "avg_ret_pct", "win_rate_pct", "cagr_pct", "max_drawdown_pct")}
        better = bool((rm.get("cagr_pct") or -99) > (rb.get("cagr_pct") or -99)
                      and (rm.get("avg_ret_pct") or -99) > (rb.get("avg_ret_pct") or -99)
                      and (rm.get("max_drawdown_pct") or -99) >= (rb.get("max_drawdown_pct") or -99) - 2)
        model_test = {"capital": cap_eval, "slots": sl_e, "patterns_rank": pick(rb), "model_rank": pick(rm),
                      "adopted": better}
        conf_model["rank_by_model"] = better
        # blended ranking: pattern score + the model's percentile (scaled to the patterns' typical score)
        try:
            pat = {st["sym"]: (lambda X_: X_[1] + 0.1 * np.maximum(X_[2] - 1, 0))(confidence.matrix(st, mkt, C["sel"])) for st in stocks}
            allm = np.concatenate([v for v in scores.values()])
            qs = np.nanquantile(allm, np.linspace(0, 1, 101))
            allp = np.concatenate([v[v > 0] for v in pat.values()]) if pat else np.array([1.0])
            scale = float(np.nanmedian(allp)) if len(allp) else 1.0
            blend = {k_: pat[k_] + scale * np.interp(scores[k_], qs, np.linspace(0, 1, 101)) for k_ in scores}
            Cb = knowledge._candidates(stocks, kb, gap_rule=True, trend=trend, scores=blend)
            rbl = _real(stocks, mkt, kb, Cb, cap_eval, sl_e, n_random=30, industry=imap)
            bl_better = bool((rbl.get("cagr_pct") or -99) > (rb.get("cagr_pct") or -99)
                             and (rbl.get("max_drawdown_pct") or -99) >= (rb.get("max_drawdown_pct") or -99) - 2)
            model_test["blend_rank"] = dict(pick(rbl), better=bl_better)
            if bl_better and not better:
                C, conf_model["rank_by_blend"] = Cb, True
        except Exception as e:  # noqa: BLE001
            errors.append(f"blend: {type(e).__name__}: {str(e)[:80]}")
        # is the confidence model stable? retrain every year on the years before it only, score that year
        try:
            rows = confidence.candidate_rows(stocks, mkt, C["sel"], C["bear"])
            kind, _, kfs = (conf_model.get("target") or "return").partition(":")
            wf_c = []
            for yr in sorted({d.year for d in rows["date"] if d >= kb["_split"]}):
                tr, te = np.asarray(rows["date"].year < yr), np.asarray(rows["date"].year == yr)
                if tr.sum() < 500 or te.sum() < 50:
                    continue
                mdl = confidence._variant(kind, rows["X"], rows, tr, confidence.FEATURE_SETS.get(kfs or "all"))
                pp = confidence.predict(mdl, rows["X"][te])
                rr = rows["ret"][te]
                top = pp >= np.quantile(pp, 0.8)
                wf_c.append({"year": int(yr), "n": int(te.sum()), "top20_ret_pct": round(float(rr[top].mean()), 2),
                             "all_ret_pct": round(float(rr.mean()), 2), "lift_pct": round(float(rr[top].mean() - rr.mean()), 2)})
            conf_model["test"]["by_year"] = wf_c
            # the years add up to more than test_rows: they use the patterns picked on all years, the test only those picked before the split
            conf_model["test"]["by_year_basis"] = "all_years_patterns"
        except Exception as e:  # noqa: BLE001
            errors.append(f"conf_wf: {type(e).__name__}: {str(e)[:80]}")
        if better:
            C = Cm
        # bet sizing (meta-labeling, Lopez de Prado): same picks, the slice scaled by the IS model's score
        # percentile (bottom third 50%, middle 75%, top third 100% of a normal slot)
        try:
            allp = np.concatenate([v for v in scores.values()])
            q1, q2 = np.nanquantile(allp, [1 / 3, 2 / 3])
            sizes = {k_: np.where(v >= q2, 1.0, np.where(v >= q1, 0.75, 0.5)) for k_, v in scores.items()}
            Cs = dict(C, sizes=sizes)
            rsz = _real(stocks, mkt, kb, Cs, cap_eval, sl_e, n_random=20, industry=imap)
            rb2 = _real(stocks, mkt, kb, C, cap_eval, sl_e, n_random=20, industry=imap)
            model_test["sizing"] = {"flat": pick(rb2), "sized": pick(rsz),
                                    "better": bool((rsz.get("cagr_pct") or -99) / max(1, abs(rsz.get("max_drawdown_pct") or 99))
                                                   > (rb2.get("cagr_pct") or -99) / max(1, abs(rb2.get("max_drawdown_pct") or 99)))}
        except Exception as e:  # noqa: BLE001
            errors.append(f"sizing: {type(e).__name__}: {str(e)[:80]}")
        # meta-labeling as a take/skip filter (Lopez de Prado), at YOUR capital and slots: the same signals, but the
        # in-sample model decides which to skip or shrink; each version faces the 30-run luck test, not one run
        try:
            allp = np.concatenate([v for v in scores.values()])
            q1, q2, qh = np.nanquantile(allp, [1 / 3, 2 / 3, 0.5])
            variants = (("flat", "كل الإشارات بنفس الحجم (الحالي)", None),
                        ("sized", "الحجم حسب الثقة: نص / تلات تربع / كامل", lambda v: np.where(v >= q2, 1.0, np.where(v >= q1, 0.75, 0.5))),
                        ("skip33", "سيب أضعف تلت من الإشارات", lambda v: np.where(v >= q1, 1.0, 0.0)),
                        ("skip50", "سيب أضعف نص من الإشارات", lambda v: np.where(v >= qh, 1.0, 0.0)))
            meta = []
            for key, label, f in variants:
                Cv = C if f is None else dict(C, sizes={k_: f(v) for k_, v in scores.items()})
                r1 = _real(stocks, mkt, kb, Cv, capital, slots, n_random=5, industry=imap)
                meta.append(dict(key=key, label_ar=label, **pick(r1), luck=luck(stocks, mkt, kb, Cv, capital, slots, industry=imap)))
            model_test["meta"] = {"capital": capital, "slots": slots, "rows": meta}
        except Exception as e:  # noqa: BLE001
            errors.append(f"meta: {type(e).__name__}: {str(e)[:80]}")
    # second strategy: monthly momentum (weeks-to-months), fixed rules, judged on the full history and the
    # same unseen years as the pattern system, at several capitals, plus a robustness grid
    mom = None
    try:
        mm_rate = BANK_RATE_PCT * momentum.CASH_YIELD
        variants = [("base", "الكل السايل (نص السوق الأعلى تداولًا)", dict(liq_min=0.5, max_mom=None)),
                    ("large", "الأسهم الكبيرة بس (أعلى 15% تداولًا) ومن غير الطلعات الصاروخية (+100%)",
                     dict(liq_min=0.85, max_mom=1.0))]
        rows_v, chosen = [], None
        for key, ar, kw in variants:
            full = momentum.backtest(stocks, mkt, capital=25000, k=3, bank_rate=BANK_RATE_PCT, **kw)
            oos = momentum.backtest(stocks, mkt, capital=25000, k=3, bank_rate=BANK_RATE_PCT, start=kb["_split"], **kw)
            if not full:
                continue
            ok = bool(full["cagr_pct"] > mm_rate and oos and oos["cagr_pct"] > mm_rate and full["max_drawdown_pct"] > -35)
            rows_v.append({"key": key, "label_ar": ar, "cagr_pct": full["cagr_pct"], "max_drawdown_pct": full["max_drawdown_pct"],
                           "oos_cagr_pct": oos and oos["cagr_pct"], "per_year": full["per_year"], "passed": ok})
            if ok and chosen is None:
                chosen = (key, kw)
        mom = {"rules_ar": "مرة في الشهر: أقوى الأسهم صعودًا في آخر 6 شهور (من الأسهم السايلة اللي فوق متوسط 200 يوم)، "
                           "وكاش في صندوق نقدي لو السوق كله تحت متوسط 200 يوم",
               "variants": rows_v, "active": bool(chosen), "chosen": chosen and chosen[0], "by_capital": [], "grid": []}
        kw = chosen[1] if chosen else variants[0][2]
        for capm in (1000, 5000, 25000):
            for kk in ((1, 2, 3) if capm <= 5000 else (2, 3)):
                r = momentum.backtest(stocks, mkt, capital=capm, k=kk, bank_rate=BANK_RATE_PCT, **kw)
                ro = momentum.backtest(stocks, mkt, capital=capm, k=kk, bank_rate=BANK_RATE_PCT, start=kb["_split"], **kw)
                if r:
                    mom["by_capital"].append(dict({x: r[x] for x in r if x not in ("recent_trades", "curve")},
                                                  oos_cagr_pct=ro and ro["cagr_pct"], oos_dd_pct=ro and ro["max_drawdown_pct"],
                                                  curve=r["curve"], recent_trades=r["recent_trades"]))
        for lk in (63, 126, 252):
            for kk in (1, 2, 3):
                r = momentum.backtest(stocks, mkt, capital=25000, k=kk, look=lk, bank_rate=BANK_RATE_PCT, **kw)
                if r:
                    mom["grid"].append({"look": lk, "k": kk, "cagr_pct": r["cagr_pct"], "max_drawdown_pct": r["max_drawdown_pct"]})
        mom["now"] = momentum.current_picks(stocks, mkt, k=3, **kw)
        mom["params"] = kw
    except Exception as e:  # noqa: BLE001
        errors.append(f"momentum: {type(e).__name__}: {str(e)[:120]}")
    # exit management: move the stop to break-even / trail it, judged at the evaluation capital
    exit_tests = []
    sl_x = best_slots(grid, cap_eval)
    for mode, ar in (("fixed", "وقف ثابت (الحالي)"), ("be", "نقل الوقف لسعر الدخول بعد ربح 1R"),
                     ("trail", "وقف متحرك ورا أعلى إقفال")):
        Cx = C if mode == "fixed" else knowledge.exit_managed(stocks, C, mode)
        r = _real(stocks, mkt, kb, Cx, cap_eval, sl_x, n_random=10, industry=imap)
        _keep(f"exit_{mode}", r)
        exit_tests.append({"mode": mode, "label_ar": ar, "trades": r.get("trades", 0), "avg_ret_pct": r.get("avg_ret_pct"),
                           "win_rate_pct": r.get("win_rate_pct"), "cagr_pct": r.get("cagr_pct"),
                           "max_drawdown_pct": r.get("max_drawdown_pct")})
    # time limit: the user caps a trade at 15 days; which limit up to 15 works best?
    hold_tests = []
    for mh in (5, 7, 10, 12, 15):
        Cx = C if mh == knowledge.MAX_HOLD else knowledge.hold_variant(stocks, C, mh)
        r = _real(stocks, mkt, kb, Cx, cap_eval, sl_x, n_random=10, industry=imap)
        _keep(f"hold_{mh}", r)
        hold_tests.append({"max_hold": mh, "trades": r.get("trades", 0), "avg_ret_pct": r.get("avg_ret_pct"),
                           "win_rate_pct": r.get("win_rate_pct"), "cagr_pct": r.get("cagr_pct"),
                           "max_drawdown_pct": r.get("max_drawdown_pct")})
    # is 12 days really better than 10, or one lucky setting? same picks over the stop/target grid
    hold_grid = []
    for mh in (10, 12):
        for sm in (1.0, 1.5, 2.0):
            for tm in (2.0, 2.5, 3.0):
                r = _real(stocks, mkt, kb, knowledge.exit_variant(stocks, C, sm, tm, max_hold=mh), cap_eval, sl_x,
                          n_random=5, industry=imap)
                _keep(f"grid_{mh}_{sm}_{tm}", r)
                hold_grid.append({"max_hold": mh, "stop_atr": sm, "target_atr": tm, "cagr_pct": r.get("cagr_pct"),
                                  "max_drawdown_pct": r.get("max_drawdown_pct")})
    # volatility-scaled size (calmer stock -> fuller slot) and panic-rebound entries, each vs the current system
    extra_tests = []
    try:
        atrp = {st["sym"]: st["atr"] / st["close"] for st in stocks}
        allv = np.concatenate([v[np.isfinite(v)] for v in atrp.values()])
        medv = float(np.nanmedian(allv))
        vsz = {k_: np.clip(medv / np.where(v > 0, v, np.nan), 0.5, 1.0) for k_, v in atrp.items()}
        vsz = {k_: np.where(np.isfinite(v), v, 1.0) for k_, v in vsz.items()}
        base_r = _real(stocks, mkt, kb, C, cap_eval, sl_x, n_random=10, industry=imap)
        _keep("base", base_r)
        # more slots: the account sits half in cash, so holding more trades at once is the plain way to use it
        for k_ in (1, 2):
            r = _real(stocks, mkt, kb, C, cap_eval, sl_x + k_, n_random=10, industry=imap)
            _keep(f"slots_plus{k_}", r)
        for key, ar, Cx in (("vol_size", "حجم الصفقة حسب تذبذب السهم", dict(C, sizes=vsz)),
                            ("rebound", "الدخول في الارتداد بعد الذعر حتى لو السوق هابط", dict(C, rebound=True))):
            r = _real(stocks, mkt, kb, Cx, cap_eval, sl_x, n_random=10, industry=imap)
            _keep(key, r)
            extra_tests.append({"key": key, "label_ar": ar, "cagr_pct": r.get("cagr_pct"), "max_drawdown_pct": r.get("max_drawdown_pct"),
                                "trades": r.get("trades"), "base_cagr_pct": base_r.get("cagr_pct"),
                                "base_dd_pct": base_r.get("max_drawdown_pct"),
                                "better": bool((r.get("cagr_pct") or -99) > (base_r.get("cagr_pct") or -99)
                                               and (r.get("max_drawdown_pct") or -99) >= (base_r.get("max_drawdown_pct") or -99) - 1)})
        ewr = (mkt["ew"] / mkt["ew"].shift(1) - 1)
        def _filt(fn):
            return dict(C, cands={t: [c_ for c_ in lst if fn(t, c_)] for t, lst in C["cands"].items()})
        no_crash = _filt(lambda t, c_: not (ewr.get(t, 0) < -0.02))
        liq_top = _filt(lambda t, c_: float(mkt["liq"][stocks[c_[1]]["sym"]].get(t, 0) or 0) >= 0.5)
        liq_up = _filt(lambda t, c_: c_[2] >= 10 and stocks[c_[1]]["value"][c_[2]] > stocks[c_[1]]["value"][c_[2] - 10])
        for key, ar, Cx in (("no_crash_day", "متدخلش بعد يوم السوق كله نزل فيه أكتر من 2%", no_crash),
                            ("liq_rising", "بس الأسهم اللي سيولتها بتزيد (متوسط 20 يوم أعلى من 10 أيام فاتوا)", liq_up),
                            ("liq_top50", "بس أعلى 50% من الأسهم في التداول (بدل 70%)", liq_top)):
            r = _real(stocks, mkt, kb, Cx, cap_eval, sl_x, n_random=10, industry=imap)
            _keep(key, r)
            extra_tests.append({"key": key, "label_ar": ar, "cagr_pct": r.get("cagr_pct"), "max_drawdown_pct": r.get("max_drawdown_pct"),
                                "trades": r.get("trades"), "base_cagr_pct": base_r.get("cagr_pct"),
                                "base_dd_pct": base_r.get("max_drawdown_pct"),
                                "better": bool((r.get("cagr_pct") or -99) > (base_r.get("cagr_pct") or -99)
                                               and (r.get("max_drawdown_pct") or -99) >= (base_r.get("max_drawdown_pct") or -99) - 1)})
        # low volatility: an independent EGX study (egx-market-data, 2010-2026) found calm stocks did best;
        # threshold = median ATR% over the in-sample years only
        _ap = np.concatenate([st["atr"][np.asarray(st["dates"] < kb["_split"])] / st["close"][np.asarray(st["dates"] < kb["_split"])]
                              for st in stocks])
        thr_lv = float(np.nanmedian(_ap[np.isfinite(_ap)])) if len(_ap) else None
        if thr_lv:
            low_vol = _filt(lambda t, c_: stocks[c_[1]]["atr"][c_[2]] / stocks[c_[1]]["close"][c_[2]] <= thr_lv)
            r = _real(stocks, mkt, kb, low_vol, cap_eval, sl_x, n_random=10, industry=imap)
            _keep("low_vol", r)
            extra_tests.append({"key": "low_vol", "label_ar": f"بس الأسهم الهادية (تذبذب يومي أقل من {thr_lv * 100:.1f}%، نص السوق الأهدى)",
                                "cagr_pct": r.get("cagr_pct"), "max_drawdown_pct": r.get("max_drawdown_pct"),
                                "trades": r.get("trades"), "base_cagr_pct": base_r.get("cagr_pct"),
                                "base_dd_pct": base_r.get("max_drawdown_pct"),
                                "better": bool((r.get("cagr_pct") or -99) > (base_r.get("cagr_pct") or -99)
                                               and (r.get("max_drawdown_pct") or -99) >= (base_r.get("max_drawdown_pct") or -99) - 1)})
        Rm = pd.DataFrame({st["sym"]: pd.Series(st["close"], index=st["dates"]) for st in stocks}).sort_index().pct_change()
        for key, ar, Cx in (("corr_guard", "متدخلش في سهم بيتحرك مع سهم ماسكه (ارتباط فوق 0.7)", dict(C, corr=Rm, corr_max=0.7)),):
            r = _real(stocks, mkt, kb, Cx, cap_eval, sl_x, n_random=10, industry=imap)
            _keep(key, r)
            extra_tests.append({"key": key, "label_ar": ar, "cagr_pct": r.get("cagr_pct"), "max_drawdown_pct": r.get("max_drawdown_pct"),
                                "trades": r.get("trades"), "base_cagr_pct": base_r.get("cagr_pct"),
                                "base_dd_pct": base_r.get("max_drawdown_pct"),
                                "better": bool((r.get("cagr_pct") or -99) > (base_r.get("cagr_pct") or -99)
                                               and (r.get("max_drawdown_pct") or -99) >= (base_r.get("max_drawdown_pct") or -99) - 1)})
        Cp, pp_params = knowledge.per_pattern_exits(stocks, C, C["sel"], kb["_split"])
        for key, ar, Cx in (("veto_exit", "خروج بدري لو ظهر نمط هبوطي أثناء الصفقة", knowledge.exit_on_veto(stocks, C, C["bear"])),
                            ("per_pattern", "هدف ووقف خاص بكل نمط (متختار على السنين القديمة)", Cp)):
            r = _real(stocks, mkt, kb, Cx, cap_eval, sl_x, n_random=10, industry=imap)
            _keep(key, r)
            extra_tests.append({"key": key, "label_ar": ar, "cagr_pct": r.get("cagr_pct"), "max_drawdown_pct": r.get("max_drawdown_pct"),
                                "trades": r.get("trades"), "base_cagr_pct": base_r.get("cagr_pct"),
                                "base_dd_pct": base_r.get("max_drawdown_pct"),
                                "better": bool((r.get("cagr_pct") or -99) > (base_r.get("cagr_pct") or -99)
                                               and (r.get("max_drawdown_pct") or -99) >= (base_r.get("max_drawdown_pct") or -99) - 1),
                                **({"params": pp_params} if key == "per_pattern" else {})})
    except Exception as e:  # noqa: BLE001
        errors.append(f"extra_tests: {type(e).__name__}: {str(e)[:80]}")
    # overfitting: how likely the chosen setup is just the luckiest of everything tried on this history
    ov = None
    try:
        R = pd.DataFrame({k: overfit.monthly_returns(v) for k, v in VARIANT_EQ.items()})
        if R.shape[1] >= 4:
            srs = [overfit.sharpe(R[c]) for c in R]
            # every other variant the research tries on the same history counts too (trials ledger): the
            # momentum-burst grid (4 rules x 3 holds), the chase system with/without the gate, the gate off,
            # the meta-labeling filters (4) and the model ranking/blend/sizing tests (3)
            n_trials = len(kb["patterns"]) + R.shape[1] + len(VARIANTS) + EXTRA_TRIALS
            ov = {"pbo": overfit.pbo(R), "dsr": overfit.deflated_sharpe(R["base"] if "base" in R else R.iloc[:, 0],
                                                                         n_trials, float(np.var(srs, ddof=1))),
                  "variants": int(R.shape[1]), "trials_counted": int(n_trials)}
    except Exception as e:  # noqa: BLE001
        errors.append(f"overfit: {type(e).__name__}: {str(e)[:80]}")
    # official: the user's capital, real Thndr costs and the same money rules as the live executive
    sysr = _real(stocks, mkt, kb, C, capital, slots, n_random=300, industry=imap)
    stress = _real(stocks, mkt, kb, C, capital, slots, slippage=RULES["slippage"] * 2.5, industry=imap)
    no_breaker = _real(stocks, mkt, kb, C, capital, slots, kill_dd=None, industry=imap)
    # the market gate (no new trades in a falling, narrow market) keeps the system out of days like the ones
    # where Thndr shows big risers: does staying out earn more than it misses? Same system, gate off.
    no_gate = _real(stocks, mkt, kb, C, capital, slots, industry=imap, gate=False)
    sysr["per_year"] = knowledge.per_year(sysr.get("trade_list", []))
    fdr_names = {p["name"] for p in kb["patterns"] if p.get("fdr_ok") and p["direction"] > 0 and p["is_selected"]}

    def suite(cap, sl, sysr_c, stress_c):
        wf_c = walk_forward(stocks, mkt, kb, cap, sl, ykbs=ykbs, trend=trend, industry=imap)
        mc_c = monte_carlo(sysr_c)
        rob_c = robustness(stocks, mkt, kb, C, cap, sl, industry=imap)
        lk_c = luck(stocks, mkt, kb, C, cap, sl, industry=imap)
        return {"capital": cap, "slots": sl, "walk_forward": wf_c, "monte_carlo": mc_c, "robustness": rob_c, "luck": lk_c,
                "trust": trust_checks(sysr_c, wf_c, mc_c, rob_c, stress_c, len(fdr_names), cap, min_cap, lk_c, ov)}

    fair_t = None
    try:   # 2.62.0: the same system, chosen the same way, bought and sold at a price a person can really get
        from engine import fair
        fair_t = fair.pattern_test(stocks, mkt, kb, ykbs, _real, wf_summary, capital, slots, strategy.FEE_PCT_PER_SIDE, mkt["ew"].index[-1])
        fair_t["stale_open_pct"] = fair.stale_open_pct({s_["sym"]: pd.DataFrame({k: s_[k] for k in ("open", "close", "volume")}) for s_ in stocks})
    except Exception as e:  # noqa: BLE001
        errors.append(f"fair: {type(e).__name__}: {str(e)[:80]}")
    mine = suite(capital, slots, sysr, stress)
    wf, mc, rob, trust, lk = mine["walk_forward"], mine["monte_carlo"], mine["robustness"], mine["trust"], mine["luck"]
    at_min = None
    # a second full check at a bigger account: at 1,000 EGP the fixed fees alone eat a big part of every trade
    alt = min_cap if (min_cap and min_cap != capital) else (10000 if capital < 10000 else None)
    if alt:
        s2 = best_slots(grid, alt)
        r2 = _real(stocks, mkt, kb, C, alt, s2, n_random=100, industry=imap)
        st2 = _real(stocks, mkt, kb, C, alt, s2, slippage=RULES["slippage"] * 2.5, industry=imap)
        at_min = suite(alt, s2, r2, st2)
        at_min["system"] = brief(r2)
        at_min["system"]["per_year"] = knowledge.per_year(r2.get("trade_list", []))
        at_min["trust_score"] = f"{sum(t['ok'] for t in at_min['trust'])}/{len(at_min['trust'])}"
    # the account the extra checks describe: the configured capital when it is big enough, else the minimum one
    use_main = bool(not min_cap or capital >= min_cap or not alt)
    ref_sys = sysr if use_main else r2
    # trading vs simply holding: the official EGX30, every liquid stock equally, and a 50/50 mix (monthly rebalance)
    passive = None
    try:
        ref = ref_sys
        div = dividend_estimate(profiles, set(dfs))
        sm = overfit.monthly_returns(ref.get("monthly_eq"))
        rows = []
        if len(sm) >= 12:
            months = sm.index
            ew_m = mkt["ew"].groupby(mkt["ew"].index.to_period("M")).last().pct_change()
            ew_m.index = ew_m.index.astype(str)
            rows.append({"key": "system", "ar": f"صفقات النظام (على {ref.get('money', {}).get('capital') or capital:,.0f} ج، بالعمولات)",
                         **(overfit.curve_stats(sm) or {})})
            if provider == "yahoo":
                from engine import tvhist
                h = tvhist.history("EGX30.CA", 2000)
                if h is not None and len(h) > 100:
                    ix = data._clean(h)["close"]
                    ix_m = ix.groupby(ix.index.to_period("M")).last().pct_change()
                    ix_m.index = ix_m.index.astype(str)
                    ix_m = ix_m.reindex(months)
                    rows.append({"key": "egx30", "ar": "مؤشر EGX30 (السعر بس، من غير توزيعات)", **(overfit.curve_stats(ix_m) or {})})
                    if div and div.get("index_pct"):
                        tr = ix_m + (1 + div["index_pct"] / 100) ** (1 / 12) - 1
                        rows.append({"key": "egx30_tr", "ar": f"EGX30 + التوزيعات (تقدير {div['index_pct']:g}% في السنة، قبل الضريبة)",
                                     **(overfit.curve_stats(tr) or {})})
                        ix_m = tr    # the fair half of the mix is the one that collects dividends
                    mix = 0.5 * sm + 0.5 * ix_m.fillna(0)
                    rows.append({"key": "mix", "ar": "نص في صفقات النظام ونص في EGX30 بتوزيعاته", **(overfit.curve_stats(mix) or {})})
            ew_r = ew_m.reindex(months)
            rows.append({"key": "ew", "ar": "كل الأسهم السايلة بالتساوي (السعر بس)", **(overfit.curve_stats(ew_r) or {})})
            if div and div.get("ew_pct"):
                rows.append({"key": "ew_tr", "ar": f"كل الأسهم بالتساوي + التوزيعات (تقدير {div['ew_pct']:g}% في السنة، قبل الضريبة)",
                             **(overfit.curve_stats(ew_r + (1 + div["ew_pct"] / 100) ** (1 / 12) - 1) or {})})
            cash_m = overfit.cash_monthly(months)
            rows.append({"key": "cash", "ar": "صندوق نقدي (فايدة البنك المركزي ناقص 2% مصاريف، شهر بشهر)",
                         **(overfit.curve_stats(cash_m) or {})})
            # the same trades, with the idle half of the account parked in a money-market fund instead of 0%
            me_x = ref.get("monthly_exp")
            if me_x:
                ex_m = pd.Series({k: v for k, v in me_x}, dtype=float).reindex(months).fillna(0)
                sweep = sm + (1 - ex_m) * cash_m
                rows.insert(1, {"key": "system_sweep", "ar": "نفس الصفقات + الكاش الفاضي في صندوق نقدي",
                                **(overfit.curve_stats(sweep) or {}), "idle_pct": round(float((1 - ex_m).mean() * 100), 1)})
            # how much of the result is the market itself: monthly regression on all liquid stocks (with dividends)
            mk_tr = ew_r + ((1 + div["ew_pct"] / 100) ** (1 / 12) - 1 if div and div.get("ew_pct") else 0)
            alpha_x = {"ew": overfit.alpha_beta(sm, mk_tr, cash_m)}
            if me_x:
                alpha_x["ew_sweep"] = overfit.alpha_beta(sweep, mk_tr, cash_m)
            # the same idle cash in the market itself (all liquid stocks) instead of a money fund
            if me_x:
                sweep_mk = sm + (1 - ex_m) * mk_tr.reindex(months).fillna(0)
                rows.insert(2, {"key": "system_sweep_mkt", "ar": "نفس الصفقات + الكاش الفاضي في كل السوق", **(overfit.curve_stats(sweep_mk) or {})})
                alpha_x["ew_sweep_mkt"] = overfit.alpha_beta(sweep_mk, mk_tr, cash_m)
            # every variant tried on this history, judged the same way. With many tries one will look good by
            # luck, so an alpha only counts when its t clears the bar for the number of trials (Bonferroni)
            try:   # a failure here must not lose the comparison table above
                scan = []
                for k_, v_ in VARIANT_EQ.items():
                    a_ = overfit.alpha_beta(overfit.monthly_returns(v_).reindex(months), mk_tr, cash_m)
                    if a_:
                        scan.append({"key": k_, **a_})
                n_tr = max(len(scan), 1) + EXTRA_TRIALS + len(VARIANTS)
                from statistics import NormalDist
                bar = round(NormalDist().inv_cdf(1 - 0.05 / (2 * n_tr)), 2)
                scan.sort(key=lambda x: -(x["t"] or -99))
                alpha_x["scan"] = {"variants": len(scan), "trials": n_tr, "t_bar": bar, "over_2": sum(1 for x in scan if (x["t"] or 0) >= 2),
                                   "passed": [x for x in scan if (x["t"] or 0) >= bar], "top": scan[:5]}
            except Exception as e:  # noqa: BLE001
                errors.append(f"alpha_scan: {type(e).__name__}: {str(e)[:80]}")
            try:   # new-information signals, one pre-registered batch (engine/newsig.py), counted as trials
                from engine import newsig
                from statistics import NormalDist
                n_all = (alpha_x.get("scan") or {}).get("trials", 68)   # already counts these 2 (EXTRA_TRIALS)
                ns_bar = round(NormalDist().inv_cdf(1 - 0.05 / (2 * n_all)), 2)
                new_signals = newsig.evaluate(stocks, mkt, {s_: p_.get("sector") for s_, p_ in profiles.items()},
                                              kb["_split"], ns_bar)
                alpha_x["new_signals"] = {"trials": n_all, "t_bar": ns_bar, "rows": new_signals}
            except Exception as e:  # noqa: BLE001
                errors.append(f"new_signals: {type(e).__name__}: {str(e)[:80]}")
            passive = {"from": str(months[0]), "to": str(months[-1]), "dividends": div,
                       "rows": [r_ for r_ in rows if r_.get("cagr_pct") is not None], "alpha": alpha_x}
    except Exception as e:  # noqa: BLE001
        errors.append(f"passive: {type(e).__name__}: {str(e)[:80]}")
    # stop-fill stress: EGX limit-down days can keep a stop from filling, so every stop exit costs 2% more
    stop_stress = None
    try:
        ref = ref_sys
        tl = ref.get("trade_list") or []
        if tl and ref.get("years"):
            stop = [abs(t["g"]) >= 0.9 * t["k"] and t["g"] < 0 for t in tl]
            def _cagr(rs):
                eq = float(np.prod([1 + r_ / 100 * t["w"] for r_, t in zip(rs, tl)]))
                return round((eq ** (1 / ref["years"]) - 1) * 100, 1) if eq > 0 else -100.0
            base_rs = [t["r"] for t in tl]
            stop_stress = {"capital": ref.get("money", {}).get("capital"), "stop_exits": int(sum(stop)),
                           "share_pct": round(100 * sum(stop) / len(tl), 1), "cagr_approx": _cagr(base_rs)}
            for extra, key in ((0.5, "cagr_stop_half_pct"), (1.0, "cagr_stop_1pct"), (2.0, "cagr_stressed_approx")):
                stop_stress[key] = _cagr([t["r"] - extra if is_stop else t["r"] for t, is_stop in zip(tl, stop)])
            try:
                stop_stress["limits"] = limit_days(dfs, stocks, tl)
            except Exception as e:  # noqa: BLE001
                errors.append(f"limit_days: {type(e).__name__}: {str(e)[:60]}")
    except Exception as e:  # noqa: BLE001
        errors.append(f"stop_stress: {type(e).__name__}: {str(e)[:80]}")
    # trade guardian: how trades that were in a given state (session, open profit/loss) finally ended
    guard = None
    try:
        from engine import guardian
        ref_g = ref_sys
        guard = guardian.path_table(stocks, ref_g.get("trade_list") or [])
        guard["capital"] = ref_g.get("money", {}).get("capital")
    except Exception as e:  # noqa: BLE001
        errors.append(f"guardian: {type(e).__name__}: {str(e)[:80]}")
    # does the TradingView-style technical rating shown on every stock predict the next 10 sessions on EGX?
    rating_test = None
    try:
        from engine import stock_view
        rating_test = stock_view.rating_backtest(dfs, skip=set(bad))
        if rating_test:
            rating_test["oos"] = stock_view.rating_backtest(dfs, skip=set(bad), since=kb["_split"])
    except Exception as e:  # noqa: BLE001
        errors.append(f"rating_test: {type(e).__name__}: {str(e)[:80]}")
    sys_fdr = _real(stocks, mkt, kb, knowledge._candidates(stocks, kb, True, only=fdr_names), capital, slots,
                    n_random=50) if fdr_names else {"trades": 0}
    if stop_stress and stop_stress.get("cagr_stop_1pct") is not None:   # the biggest execution weakness, as a check
        chk = {"key": "stop_fill", "ok": bool(stop_stress["cagr_stop_1pct"] > BANK_RATE_PCT),
               "label_ar": "لسه أحسن من البنك لو الوقف اتنفذ أوحش",
               "detail_ar": f"{stop_stress['share_pct']:g}% من الصفقات بتخرج على الوقف. لو كل وقف كلّف 1% زيادة: "
                            f"العائد حوالي {stop_stress['cagr_stop_1pct']:g}% في السنة (2% زيادة: {stop_stress['cagr_stressed_approx']:g}%)"}
        target = at_min if (not use_main and at_min) else None
        (target["trust"] if target else trust).append(chk)
        if target:
            target["trust_score"] = f"{sum(t['ok'] for t in target['trust'])}/{len(target['trust'])}"
    sysr["usd"] = usd_view(sysr, kb, provider)
    sysr["beats_bank"] = bool((sysr.get("cagr_pct") or -99) > BANK_RATE_PCT)
    money_cfg = {"capital": capital, "slots": slots, "trend": trend, "industry_guard": bool(imap),
                 "risk_cap": RULES["risk_cap"], "min_gain_cost": RULES["min_ratio"],
                 "slippage_pct": RULES["slippage"], "kill_dd": RULES["kill_dd"], "pause_days": money.PAUSE_DAYS,
                 "bank_rate_pct": BANK_RATE_PCT, "bank_rate_note": BANK_RATE_NOTE, "recommended_min_capital": min_cap,
                 "fees": {"fixed_egp": costs.FIXED_EGP, "var_pct": costs.VAR_PCT, "fra_min_egp": costs.FRA_MIN_EGP}}
    # the last date most stocks have (a few sources may carry a newer partial day)
    cnt = mkt["liq"].notna().sum(axis=1)
    last = cnt[cnt >= 0.5 * cnt.max()].index[-1]
    recent = {st["sym"] for st in stocks if (last - st["dates"][-1]).days <= 10}
    liq_last = mkt["liq"].loc[last]
    liquid = sorted(s for s, v in liq_last.items() if v >= knowledge.LIQ_PCT and s in recent)
    pats = kb["patterns"]
    common = {"version": version, "generated_at": _now(), "provider": provider, "period_requested": period,
              "universe_size": len(stocks), "period": kb["period"], "split_date": kb["split_date"]}
    os.makedirs(out_dir, exist_ok=True)
    # run fingerprint: what this result was computed on, and how far it moved from the previous run
    import hashlib
    fp = {"universe": len(stocks), "symbols": hashlib.md5(",".join(sorted(st["sym"] for st in stocks)).encode()).hexdigest()[:10],
          "selected": sorted(C["sel"]), "trend": trend, "industry_guard": bool(imap), "split": kb["split_date"]}
    run_check = {"fingerprint": fp, "changed": [], "max_cagr_move": 0.0, "alarm": False}
    try:
        prev = json.load(open(os.path.join(out_dir, "backtest.json"), encoding="utf-8"))
        pf = (prev.get("run_check") or {}).get("fingerprint") or {}
        if pf:
            names = {"universe": "عدد الأسهم", "symbols": "الأسهم نفسها", "selected": "الأنماط المختارة",
                     "trend": "فلتر الاتجاه", "industry_guard": "حد القطاع", "split": "تاريخ التقسيم"}
            run_check["changed"] = [names[k] for k in names if pf.get(k) != fp.get(k)]
        prv = {r_["capital"]: r_["cagr_pct"] for r_ in prev.get("capital_analysis", []) if r_.get("best")}
        now_ = {r_["capital"]: r_["cagr_pct"] for r_ in grid if r_.get("best")}
        moves = [abs((now_[c_] or 0) - (prv[c_] or 0)) for c_ in now_ if c_ in prv]
        run_check["max_cagr_move"] = round(max(moves), 1) if moves else 0.0
        # a big move is only an alarm when nothing in the fingerprint changed: a new stock set, other selected
        # patterns or a new split date explain it, and that is shown as "changed", not as a mystery
        run_check["alarm"] = unexplained_move(run_check["max_cagr_move"], run_check["changed"])
    except Exception:  # noqa: BLE001 - first run or unreadable file: nothing to compare
        pass
    with open(os.path.join(out_dir, "patterns.json"), "w", encoding="utf-8") as f:
        safejson.dump(dict(common, baseline=kb["baseline"], tested=len(pats), live_selection=live_selection,
                       live_veto=live_veto, confidence=conf_model, stock_track=track, stock_track_all=track_all,
                       stock_track_test=track_test,
                       validated_bullish=[p["name"] for p in pats if p["validated"] and p["direction"] > 0],
                       validated_bearish=[p["name"] for p in pats if p["validated"] and p["direction"] < 0],
                       patterns=pats), f, ensure_ascii=False, indent=1, default=_jsonable)
    sig_bench = None
    try:   # what one signal of the system's own list returns on average (unseen years, before costs): the yardstick
        # for the all-signals paper book, split by days the market gate was closed or open
        from engine import fair as fair_
        S_f = fair_.stocks_at_fair(stocks, mkt, strategy.FEE_PCT_PER_SIDE)      # 2.69.0: bought like the paper book buys, at the session's average
        g_all, g_closed, g_open = [], [], []
        for t, lst in C["cands"].items():
            reg, br = mkt["regime"].get(t, "unknown"), mkt["breadth"].get(t, np.nan)
            shut = bool(reg == "bear" and br < knowledge.GATE_BREADTH)
            for cand in lst:
                g = float(S_f[cand[1]]["ret"][cand[2]]) + 2 * strategy.FEE_PCT_PER_SIDE
                if g != g:
                    continue
                g_all.append(g)
                (g_closed if shut else g_open).append(g)
        avg = lambda v: round(float(np.mean(v)), 3) if v else None
        # a win = positive after Thndr's real round trip on 5,000 EGP (0.47%), the cost the user pays
        win = lambda v: round(float(np.mean(np.asarray(v) > 2 * costs.real_side_pct())) * 100, 1) if v else None
        sig_bench = {"n": len(g_all), "fair": 1, "avg_gross_pct": avg(g_all), "win_pct": win(g_all),
                     "gate_closed": {"n": len(g_closed), "avg_gross_pct": avg(g_closed)},
                     "gate_open": {"n": len(g_open), "avg_gross_pct": avg(g_open)}}
    except Exception as e:  # noqa: BLE001
        errors.append(f"signals_bench: {type(e).__name__}: {str(e)[:80]}")
    try:   # تنبؤ: P(5%+ jump next session), trained in-sample, judged out-of-sample (engine/jumpcast.py)
        from engine import jumpcast
        fr_ = {s_["sym"]: pd.DataFrame({k: s_[k] for k in ("open", "high", "low", "close", "volume")}, index=s_["dates"])
               for s_ in stocks}
        jm, jrep = jumpcast.study(fr_, pd.Timestamp(kb["split_date"]))
        # the real model lives in data/; a run into another folder (the tests) keeps its model there, so a test
        # never overwrites the model the live page uses
        jumpcast.save(jm, os.path.join(ROOT, "data", "jumpcast_model.pkl") if os.path.abspath(out_dir) == os.path.join(ROOT, "docs")
                      else os.path.join(out_dir, "jumpcast_model.pkl"))
        jrep["generated"] = pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%MZ")
        with open(os.path.join(out_dir, "jumpcast_study.json"), "w", encoding="utf-8") as f:
            safejson.dump(jrep, f, ensure_ascii=False, indent=1)
    except Exception as e:  # noqa: BLE001
        errors.append(f"jumpcast: {type(e).__name__}: {str(e)[:80]}")
    try:   # توقع بكرة: P(beat the market tomorrow) for every liquid stock, judged year by year out of sample
        from engine import nextday
        frn = {s_["sym"]: pd.DataFrame({k: s_[k] for k in ("open", "high", "low", "close", "volume")}, index=s_["dates"])
               for s_ in stocks}
        Xn = nextday.features(frn)
        nm, nrep = nextday.study(frn, fee_rt_pct=round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3), X=Xn)
        nrep["generated"] = pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%MZ")
        mpath = (os.path.join(ROOT, "data", "nextday_model.json") if os.path.abspath(out_dir) == os.path.join(ROOT, "docs")
                 else os.path.join(out_dir, "nextday_model.json"))
        with open(mpath, "w", encoding="utf-8") as f:
            json.dump(nm, f)
        with open(os.path.join(out_dir, "nextday_study.json"), "w", encoding="utf-8") as f:
            safejson.dump(nrep, f, ensure_ascii=False, indent=1)
    except Exception as e:  # noqa: BLE001
        errors.append(f"nextday: {type(e).__name__}: {str(e)[:80]}")
    try:   # 2.0 التوقع بالأرقام: expected move, ranges and chances (1 and 5 sessions), judged year by year out of sample
        from engine import forecast
        fkeep = {}
        fm, frep = forecast.study(frn, fee_rt_pct=round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3),
                                  X=Xn if "Xn" in locals() else None, keep=fkeep)
        try:   # 2.38.0: توقع بكرة ranks "beat the market" by the next-day trees (engine/nextday.add_tree)
            from engine import nextday as _nd
            k1 = ((fm.get("horizons") or {}).get("1") or {}).get("kind") or "gbm"
            if "nm" in locals() and (1, k1) in fkeep and "Xn" in locals():
                nm, nrep = _nd.add_tree(nm, nrep, Xn, fkeep[(1, k1)]["score"], round(2 * costs.real_side_pct() + 2 * costs.SLIPPAGE_PCT, 3))
                with open(mpath, "w", encoding="utf-8") as f:
                    json.dump(nm, f)
                with open(os.path.join(out_dir, "nextday_study.json"), "w", encoding="utf-8") as f:
                    safejson.dump(nrep, f, ensure_ascii=False, indent=1)
        except Exception as e:  # noqa: BLE001
            errors.append(f"nextday trees: {type(e).__name__}: {str(e)[:80]}")
        try:   # 2.65.0 الرئيسية: the ten, their confidence, and the 5-session range learned from how each stock moves (engine/top10.py)
            from engine import book as _bk, top10
            HZ = fm.get("horizons") or {}
            t10, t10s = top10.train(frn, forecast.add_targets(Xn if "Xn" in locals() else nextday.features(frn), frn), fkeep,
                                    ((HZ.get("1") or {}).get("kind"), (HZ.get("5") or {}).get("kind")))
            if t10:
                _bk.save_model(os.path.join(ROOT, "data", "top10_model.json.gz") if os.path.abspath(out_dir) == os.path.join(ROOT, "docs")
                               else os.path.join(out_dir, "top10_model.json.gz"), t10)
                r5 = (frep.get("horizons") or {}).get("5") or {}   # the record beside the range speaks about the range now shown
                if r5.get("chosen") in r5:
                    ls = dict(t10s["list"])
                    cy = ls.pop("cover80_by_year")
                    r5[r5["chosen"]].update(ls, spread="learned", spread_years=t10s["years"])
                    for y_, c_ in cy.items():
                        if y_ in (r5[r5["chosen"]].get("years") or {}):
                            r5[r5["chosen"]]["years"][y_]["cover80_pct"] = c_
        except Exception as e:  # noqa: BLE001
            errors.append(f"top10: {type(e).__name__}: {str(e)[:80]}")
        try:   # 2.70.0 the team's two labs on the forecast's walk-forward scores: how to place an order (Nader), where the best ten fall (Rashid)
            from engine import execution, faults
            k5_ = ((fm.get("horizons") or {}).get("5") or {}).get("kind")
            sc5 = fkeep[(5, k5_)]["score"]
            with open(os.path.join(out_dir, "teamlab.json"), "w", encoding="utf-8") as f:
                safejson.dump({"generated": pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%MZ"), "execution": execution.study(frn, sc5), "faults": faults.study(frn, sc5)},
                              f, ensure_ascii=False, indent=1)
        except Exception as e:  # noqa: BLE001
            errors.append(f"teamlab: {type(e).__name__}: {str(e)[:80]}")
        try:   # 2.74.0 فيلدي بيفكر ألف مرة: the study of how long to keep a pick, and the past cases tonight's pick is compared with
            from engine import duo, think
            sc5 = fkeep[(5, ((fm.get("horizons") or {}).get("5") or {}).get("kind"))]["score"]
            try:
                stress_ = think.stress(frn, sc5)
            except Exception as e:  # noqa: BLE001
                stress_ = None
                errors.append(f"stress: {type(e).__name__}: {str(e)[:80]}")
            lab_ = dict(think.study(frn, sc5), stress=stress_, ask=think.study_ask(frn, sc5), duo=duo.study(frn, sc5))
            try:
                with open(os.path.join(out_dir, "myfield_lab.json"), encoding="utf-8") as f:
                    was_ = json.load(f).get("duo")
            except (OSError, ValueError, AttributeError):
                was_ = None
            lab_["duo"]["runs"] = duo.runs(was_, lab_["duo"], pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%MZ"))
            with open(os.path.join(out_dir, "myfield_lab.json"), "w", encoding="utf-8") as f:
                safejson.dump(dict(lab_, generated=pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%MZ")), f, ensure_ascii=False, indent=1)
            cp_ = os.path.join(ROOT, "data", "myfield_cases.json.gz") if os.path.abspath(out_dir) == os.path.join(ROOT, "docs") else os.path.join(out_dir, "myfield_cases.json.gz")
            if think.stale(cp_, lab_["to"], rule=True):   # 0.7 MB: written once a week, not every night
                lib_ = think.pack(frn, sc5, rule=True)
                if lib_:
                    think.save(lib_, cp_)
            cq_ = cp_.replace("myfield_cases", "myfield_ask_cases")
            if think.stale(cq_, lab_["to"], keep=28):   # 2.77.0: the same for every stock, once a month
                lib_ = think.pack(frn, sc5, floor=0)
                if lib_:
                    think.save(lib_, cq_)
        except Exception as e:  # noqa: BLE001
            errors.append(f"think: {type(e).__name__}: {str(e)[:80]}")
        try:   # 2.92.0: every past pick of فيلدي and مقارناتي with what was known on its night, for the team's second track. Once a week
            from engine import pickstudy
            ph_ = os.path.join(ROOT, "data", "pick_history.json.gz") if os.path.abspath(out_dir) == os.path.join(ROOT, "docs") else os.path.join(out_dir, "pick_history.json.gz")
            if pickstudy.stale(ph_, str(max(f_.index[-1] for f_ in frn.values()).date())):
                pickstudy.save(ph_, pickstudy.pack(frn, sc5, Xn if "Xn" in locals() else nextday.features(frn)))
        except Exception as e:  # noqa: BLE001
            errors.append(f"pick history: {type(e).__name__}: {str(e)[:80]}")
        try:   # 2.88.0 المستقبل: the three-month ranking, trained and judged once a week (about two minutes)
            from engine import longview
            lp_ = os.path.join(ROOT, "data", "longview.json.gz") if os.path.abspath(out_dir) == os.path.join(ROOT, "docs") else os.path.join(out_dir, "longview.json.gz")
            to_ = str(max(f_.index[-1] for f_ in frn.values()).date())
            if longview.stale(lp_, to_):
                lm_, lr_ = longview.study(frn, Xn if "Xn" in locals() else None)
                if lm_:
                    longview.save(lp_, lm_, lr_)
        except Exception as e:  # noqa: BLE001
            errors.append(f"longview: {type(e).__name__}: {str(e)[:80]}")
        try:   # 2.89.0 المنافس في الظل: the 5-session model taught by Saudi stocks too, once a week. No Saudi price is kept, only the trees
            from engine import world
            wp_ = os.path.join(ROOT, "data", "world_model.json.gz") if os.path.abspath(out_dir) == os.path.join(ROOT, "docs") else os.path.join(out_dir, "world_model.json.gz")
            if provider == "yahoo" and world.stale(wp_, str(max(f_.index[-1] for f_ in frn.values()).date())):
                wm_ = world.train(frn, Xn if "Xn" in locals() else None)
                if wm_:
                    world.save(wp_, wm_)
        except Exception as e:  # noqa: BLE001
            errors.append(f"world: {type(e).__name__}: {str(e)[:80]}")
        fkeep = None
        try:   # 2.62.0 دفتر التوقع: tonight's model for the paper account (engine/book.py), aimed at a price a person can get
            from engine import book
            book.save_model(os.path.join(ROOT, "data", "book_model.json.gz") if os.path.abspath(out_dir) == os.path.join(ROOT, "docs")
                            else os.path.join(out_dir, "book_model.json.gz"), book.train(frn, Xn if "Xn" in locals() else None))
        except Exception as e:  # noqa: BLE001
            errors.append(f"book: {type(e).__name__}: {str(e)[:80]}")
        frep["generated"] = pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%MZ")
        fpath = (os.path.join(ROOT, "data", "forecast_model.json") if os.path.abspath(out_dir) == os.path.join(ROOT, "docs")
                 else os.path.join(out_dir, "forecast_model.json"))
        if fm.get("horizons"):
            with open(fpath, "w", encoding="utf-8") as f:
                json.dump(fm, f)
        with open(os.path.join(out_dir, "forecast_study.json"), "w", encoding="utf-8") as f:
            safejson.dump(frep, f, ensure_ascii=False, indent=1)
        # 2.3.0: the page reads its study numbers from forecast.json, which run.py only rewrites after the close,
        # so a retrain in the morning left the forecasts tab showing the old model's record all day. Refresh just
        # the study there now; the booked days and tonight's list stay as they are until the next close.
        fjp = os.path.join(out_dir, "forecast.json")
        if os.path.exists(fjp):
            with open(fjp, encoding="utf-8") as f:
                fst = json.load(f)
            fst["study"] = forecast.summary(frep)
            fst["study_meta"] = {k: frep.get(k) for k in ("trained_until", "n_feats", "embargo", "fee_rt_pct", "generated")}
            with open(fjp, "w", encoding="utf-8") as f:
                safejson.dump(fst, f, ensure_ascii=False, separators=(",", ":"))
    except Exception as e:  # noqa: BLE001
        errors.append(f"forecast: {type(e).__name__}: {str(e)[:80]}")
    try:   # the big risers Thndr shows: could they be seen coming, does chasing them pay, does the gate cost us?
        mv = movers.study(stocks, mkt, kb)
        keep = ("trades", "win_rate_pct", "cagr_pct", "total_return_pct", "max_drawdown_pct")
        # the other kind of trade: buy the day after a 5%+ jump on 1.5x volume (what Thndr's list shows), same
        # money, costs, slots, exits and entry rule as the system, so the two compare like for like
        Cch = chase_cands(stocks, kb, C)
        keep2 = ("trades", "win_rate_pct", "cagr_pct", "total_return_pct", "max_drawdown_pct", "edge_pct", "t", "beats_random_pct")
        mv["chase_system"] = {g: {k: r.get(k) for k in keep2} for g, r in
                              (("with_gate", _real(stocks, mkt, kb, Cch, capital, slots, industry=imap)),
                               ("without_gate", _real(stocks, mkt, kb, Cch, capital, slots, industry=imap, gate=False)))}
        mv["chase_system"]["system"] = {k: sysr.get(k) for k in keep2}
        # Stockbee's momentum burst rules (a 4%+ day closing near its high on rising volume; the move usually
        # ends within 3-5 days) against our own exits, each with the gate on: which version, if any, holds up?
        burst = []
        for name, kw in (("مطاردة 5% + حجم 1.5×", dict()),
                         ("Momentum Burst: 4% + إقفال قرب القمة + حجم أعلى من امبارح", dict(jump=0.04, vol=0, near_high=0.3, vol_up=True)),
                         ("Momentum Burst + حجم 1.5×", dict(jump=0.04, vol=1.5, near_high=0.3, vol_up=True)),
                         ("5% + حجم 1.5× + إقفال قرب القمة", dict(near_high=0.3))):
            Cb = chase_cands(stocks, kb, C, **kw)
            for mh in (3, 5, knowledge.MAX_HOLD):
                Cx = Cb if mh == knowledge.MAX_HOLD else knowledge.hold_variant(stocks, Cb, mh)
                r = _real(stocks, mkt, kb, Cx, capital, slots, industry=imap)
                burst.append(dict(name=name, hold=mh, _kw=kw, **{k: r.get(k) for k in keep2}))
        ok = [b for b in burst if (b.get("trades") or 0) >= 60 and b.get("cagr_pct") is not None]
        best = max(ok, key=lambda b: b["cagr_pct"]) if ok else None
        if best:   # the best one faces the same luck test as the system (30 runs, 10% of signals missed)
            Cb = chase_cands(stocks, kb, C, **best["_kw"])
            Cx = Cb if best["hold"] == knowledge.MAX_HOLD else knowledge.hold_variant(stocks, Cb, best["hold"])
            best["luck"] = luck(stocks, mkt, kb, Cx, capital, slots, industry=imap)
            rb = _real(stocks, mkt, kb, Cx, capital, slots, industry=imap)
            best["per_year"] = knowledge.per_year(rb.get("trade_list", []))
        for b in burst:
            b.pop("_kw", None)
        mv["burst"] = {"rows": burst, "best": best, "system_luck": lk,
                       "system_per_year": sysr.get("per_year")}
        mv["market_gate"] = {"with": {k: sysr.get(k) for k in keep}, "without": {k: no_gate.get(k) for k in keep},
                             "gate_breadth_pct": round(knowledge.GATE_BREADTH * 100)}
        with open(os.path.join(out_dir, "movers.json"), "w", encoding="utf-8") as f:
            safejson.dump(mv, f, ensure_ascii=False, indent=1, default=_jsonable)
    except Exception as e:  # noqa: BLE001
        errors.append(f"movers: {type(e).__name__}: {str(e)[:80]}")
    try:
        ledger = research_ledger(version, sysr, ov, out_dir)
    except Exception as e:  # noqa: BLE001 - the ledger is a record, never a reason to lose the run
        ledger = None
        errors.append(f"ledger: {type(e).__name__}: {str(e)[:60]}")
    with open(os.path.join(out_dir, "backtest.json"), "w", encoding="utf-8") as f:
        safejson.dump(dict(common, fee_pct_per_side=strategy.FEE_PCT_PER_SIDE, real_side_pct=costs.real_side_pct(),
                               real_ref_position_egp=costs.REF_POSITION_EGP, baseline=kb["baseline"], system=sysr,
                       research_ledger=ledger,
                       money=money_cfg, capital_analysis=grid, stress_slippage=brief(stress),
                       trust=trust, trust_score=f"{sum(t['ok'] for t in trust)}/{len(trust)}",
                       walk_forward=wf, monte_carlo=mc, robustness=rob, luck=lk, at_recommended_capital=at_min,
                       exit_tests={"capital": cap_eval, "rows": exit_tests}, extra_tests=extra_tests, archive_eval=arc_eval, overfit=ov, passive=passive,
                       stop_stress=stop_stress, run_check=run_check, guardian=guard, rating_test=rating_test,
                       hold_tests={"capital": cap_eval, "current": knowledge.MAX_HOLD, "rows": hold_tests, "grid": hold_grid}, momentum=mom, confidence_test=(conf_model or {}).get("test"), model_rank_test=model_test,
                       filter_tests={"capital": cap_eval, "rows": ab, "adopted": adopted["name"]},
                       system_fdr_only=brief(sys_fdr), fdr_patterns=sorted(fdr_names),
                       without_breaker=brief(no_breaker), without_market_gate=brief(no_gate), system_reference=brief(ref),
                       signals_bench=sig_bench,
                       system_without_gap_rule=brief(sys_any),
                       fair=fair_t, validated=bool(sysr["validated"] and (fair_t is None or fair_t["ok"] is not False)),
                       verdict_ar=verdict_ar(sysr, capital, wf, fair_t), wf_summary=wf_summary(wf), errors=errors[:80],
                       runtime_s=round(time.time() - t0)), f, ensure_ascii=False, indent=1, default=_jsonable)
    try:   # 2.3.0: the Arabic and short names the page's stock search knows
        from engine import names_page
        names_page.write(out_dir)
    except Exception as e:  # noqa: BLE001
        errors.append(f"names: {type(e).__name__}: {str(e)[:80]}")
    with open(os.path.join(out_dir, "universe.json"), "w", encoding="utf-8") as f:
        safejson.dump({"generated_at": _now(), "fetched": len(stocks), "requested": len(syms), "liquid": liquid,
                   "bad_data": sorted(bad),
                   "profiles": profiles, "errors": errors}, f, ensure_ascii=False, indent=1, default=_jsonable)
    vb = [p for p in pats if p["validated"] and p["direction"] > 0]
    print(f"v{version}: {len(stocks)}/{len(syms)} stocks, {kb['period']}, split {kb['split_date']}, "
          f"{len(liquid)} liquid, {len(vb)} validated bullish patterns, runtime {time.time() - t0:.0f}s")
    for p in pats[:12]:
        print(f"  {p['name']:24s} IS {p['is']} | OOS {p['oos']} | {'VALID' if p['validated'] else ''}")
    print("SYSTEM:", {k: v for k, v in sysr.items() if k not in ("recent_trades", "trade_list")})
    print("REFERENCE (old cost model):", brief(ref))
    print("CAPITAL GRID:", [(r["capital"], r["slots"], r["cagr_pct"], r["avg_ret_pct"], r["trades"]) for r in grid])
    print("money:", money_cfg)
    print("WALK-FORWARD:", wf)
    print("MONTE CARLO:", mc)
    print("ROBUSTNESS:", [(r["stop_atr"], r["target_atr"], r["cagr_pct"]) for r in rob])
    print("TRUST:", [(t["key"], t["ok"]) for t in trust])
    print("FILTER TESTS:", [(r["name"], r["cagr_pct"], r["max_drawdown_pct"], r["wf_positive"], r["wf_total_pct"], r["robust"]) for r in ab], "->", adopted["name"])
    print("EXIT TESTS:", exit_tests)
    print("EXTRA TESTS:", [(x["key"], x["cagr_pct"], x["max_drawdown_pct"], x["base_cagr_pct"], x["better"]) for x in extra_tests])
    print("HOLD TESTS:", [(h["max_hold"], h["cagr_pct"], h["max_drawdown_pct"], h["avg_ret_pct"]) for h in hold_tests])
    print("MOMENTUM variants:", mom and [(v["key"], v["cagr_pct"], v["max_drawdown_pct"], v["oos_cagr_pct"], v["passed"]) for v in mom["variants"]])
    print("MOMENTUM:", mom and [(r["capital"], r["k"], r["cagr_pct"], r["max_drawdown_pct"], r["oos_cagr_pct"], r["trades_per_year"]) for r in mom["by_capital"]],
          mom and [(g["look"], g["k"], g["cagr_pct"]) for g in mom["grid"]])
    print("CONFIDENCE:", (conf_model or {}).get("test"), "| rank test:", model_test)
    print("FAIR:", fair_t)
    print("verdict:", verdict_ar(sysr, capital, wf, fair_t))
    return {"kb": kb, "system": sysr, "liquid": liquid}


if __name__ == "__main__":
    main(*sys.argv[1:3])

"""Daily research (GitHub Actions): every EGX stock, 10 years of history ->
docs/patterns.json (what works on EGX), docs/backtest.json (3-agent system on unseen data), docs/universe.json."""
import json, os, sys, time, datetime as dt
import numpy as np
import pandas as pd
from engine import costs, data, knowledge, money, strategy, universe

ROOT = os.path.dirname(os.path.abspath(__file__))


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


def verdict_ar(sysr, capital=None):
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
    return v


def capital_grid(stocks, mkt, kb, C):
    """Real-cost results for several account sizes and 1 or 2 positions: how much money the system needs."""
    rows = []
    for cap in CAPITALS:
        best = None
        for slots in (1, 2):
            r = knowledge.system_backtest(stocks, mkt, kb, max_pos=slots, capital=cap, cands=C, n_random=20,
                                          slippage=RULES["slippage"], risk_cap=RULES["risk_cap"],
                                          min_ratio=RULES["min_ratio"], kill_dd=RULES["kill_dd"])
            row = {"capital": cap, "slots": slots, "trades": r.get("trades", 0), "avg_ret_pct": r.get("avg_ret_pct"),
                   "avg_cost_pct": r.get("avg_cost_pct"), "win_rate_pct": r.get("win_rate_pct"),
                   "cagr_pct": r.get("cagr_pct"), "max_drawdown_pct": r.get("max_drawdown_pct"),
                   "avg_value_egp": r.get("avg_value_egp")}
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


def _real(stocks, mkt, kb, C, capital, slots, n_random=20, **kw):
    args = dict(slippage=RULES["slippage"], risk_cap=RULES["risk_cap"], min_ratio=RULES["min_ratio"],
                kill_dd=RULES["kill_dd"])
    args.update(kw)
    return knowledge.system_backtest(stocks, mkt, kb, max_pos=slots, capital=capital, cands=C, n_random=n_random, **args)


def walk_forward(stocks, mkt, kb, capital, slots, min_years=3):
    """Each calendar year traded with patterns re-selected on ALL earlier years only (never on that year)."""
    base = kb["_base"]
    first, last = base.index[0], mkt["ew"].index[-1]
    rows = []
    for y in range(first.year + min_years, last.year + 1):
        split, end = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y + 1}-01-01")
        if (split - first).days < min_years * 365:
            continue
        kby = {"patterns": knowledge.pattern_table(stocks, base, split), "_base": base, "_split": split}
        C = knowledge._candidates(stocks, kby, True, end=end)
        r = _real(stocks, mkt, kby, C, capital, slots, n_random=100)
        rows.append({"year": y, "patterns": len(C["sel"]), "trades": r.get("trades", 0),
                     "avg_ret_pct": r.get("avg_ret_pct"), "win_rate_pct": r.get("win_rate_pct"),
                     "account_pct": r.get("total_return_pct"), "index_pct": r.get("index_buy_hold_pct"),
                     "max_drawdown_pct": r.get("max_drawdown_pct"), "beats_random_pct": r.get("beats_random_pct"),
                     "partial": bool(end > last)})
    return rows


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


def robustness(stocks, mkt, kb, C, capital, slots):
    """Same picks with 9 different stop/target settings: a real edge shouldn't hinge on one setting."""
    rows = []
    for sm in (1.0, 1.5, 2.0):
        for tm in (2.0, 2.5, 3.0):
            r = _real(stocks, mkt, kb, knowledge.exit_variant(stocks, C, sm, tm), capital, slots, n_random=10)
            rows.append({"stop_atr": sm, "target_atr": tm, "trades": r.get("trades", 0), "avg_ret_pct": r.get("avg_ret_pct"),
                         "cagr_pct": r.get("cagr_pct"), "max_drawdown_pct": r.get("max_drawdown_pct")})
    return rows


def trust_checks(sysr, wf, mc, rob, stress, fdr_n, capital, min_cap):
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
    add("fdr", fdr_n > 0, "اختبار الصدفة الإحصائية",
        f"{fdr_n} نمط عدّى اختبار الاكتشافات الكاذبة (Benjamini-Hochberg) من الأنماط المختارة")
    add("capital", min_cap is not None and capital >= min_cap, "كفاية رأس المال للعمولات",
        f"أقل رأس مال يستاهل: {min_cap:,.0f} جنيه" if min_cap else "ولا رأس مال في الجدول عدّى البنك بفرق مريح")
    return out


def main(provider="yahoo", period="10y", out_dir=None, symbols=None):
    t0 = time.time()
    out_dir = out_dir or os.path.join(ROOT, "docs")
    version = open(os.path.join(ROOT, "VERSION")).read().strip()
    syms = symbols or (universe.ALL if provider == "yahoo" else [f"S{i}.CA" for i in range(30)])
    dfs, _, _, errors = data.fetch_universe(provider, period, syms, with_index=False)
    stocks = []
    for s, df in dfs.items():
        try:
            stocks.append(knowledge.prepare(s, df))
        except Exception as e:
            errors.append(f"{s}: {e!r}"[:120])
    mkt = knowledge.market(stocks)
    kb = knowledge.build_kb(stocks, mkt)
    capital = float(os.environ.get("CAPITAL", 1000))
    brief = lambda r: {k: v for k, v in r.items() if k not in ("recent_trades", "trade_list")}
    C = knowledge._candidates(stocks, kb, gap_rule=True)
    ref = knowledge.system_backtest(stocks, mkt, kb, cands=C)               # old model: fixed 0.10%/side, 2 slots
    sys_any = knowledge.system_backtest(stocks, mkt, kb, gap_rule=False)    # reference: always fill at open
    grid, min_cap = capital_grid(stocks, mkt, kb, C)
    slots = best_slots(grid, capital)
    # official: the user's capital, real Thndr costs and the same money rules as the live executive
    sysr = knowledge.system_backtest(stocks, mkt, kb, max_pos=slots, capital=capital, cands=C,
                                     slippage=RULES["slippage"], risk_cap=RULES["risk_cap"],
                                     min_ratio=RULES["min_ratio"], kill_dd=RULES["kill_dd"])
    stress = knowledge.system_backtest(stocks, mkt, kb, max_pos=slots, capital=capital, cands=C, n_random=20,
                                       slippage=RULES["slippage"] * 2.5, risk_cap=RULES["risk_cap"],
                                       min_ratio=RULES["min_ratio"], kill_dd=RULES["kill_dd"])
    no_breaker = knowledge.system_backtest(stocks, mkt, kb, max_pos=slots, capital=capital, cands=C, n_random=20,
                                           slippage=RULES["slippage"], risk_cap=RULES["risk_cap"],
                                           min_ratio=RULES["min_ratio"], kill_dd=None)
    sysr["per_year"] = knowledge.per_year(sysr.get("trade_list", []))
    fdr_names = {p["name"] for p in kb["patterns"] if p.get("fdr_ok") and p["direction"] > 0 and p["is_selected"]}

    def suite(cap, sl, sysr_c, stress_c):
        wf_c = walk_forward(stocks, mkt, kb, cap, sl)
        mc_c = monte_carlo(sysr_c)
        rob_c = robustness(stocks, mkt, kb, C, cap, sl)
        return {"capital": cap, "slots": sl, "walk_forward": wf_c, "monte_carlo": mc_c, "robustness": rob_c,
                "trust": trust_checks(sysr_c, wf_c, mc_c, rob_c, stress_c, len(fdr_names), cap, min_cap)}

    mine = suite(capital, slots, sysr, stress)
    wf, mc, rob, trust = mine["walk_forward"], mine["monte_carlo"], mine["robustness"], mine["trust"]
    at_min = None
    if min_cap and min_cap != capital:
        s2 = best_slots(grid, min_cap)
        r2 = _real(stocks, mkt, kb, C, min_cap, s2, n_random=100)
        st2 = _real(stocks, mkt, kb, C, min_cap, s2, slippage=RULES["slippage"] * 2.5)
        at_min = suite(min_cap, s2, r2, st2)
        at_min["system"] = brief(r2)
        at_min["system"]["per_year"] = knowledge.per_year(r2.get("trade_list", []))
        at_min["trust_score"] = f"{sum(t['ok'] for t in at_min['trust'])}/{len(at_min['trust'])}"
    sys_fdr = _real(stocks, mkt, kb, knowledge._candidates(stocks, kb, True, only=fdr_names), capital, slots,
                    n_random=50) if fdr_names else {"trades": 0}
    sysr["usd"] = usd_view(sysr, kb, provider)
    sysr["beats_bank"] = bool((sysr.get("cagr_pct") or -99) > BANK_RATE_PCT)
    money_cfg = {"capital": capital, "slots": slots, "risk_cap": RULES["risk_cap"], "min_gain_cost": RULES["min_ratio"],
                 "slippage_pct": RULES["slippage"], "kill_dd": RULES["kill_dd"], "pause_days": money.PAUSE_DAYS,
                 "bank_rate_pct": BANK_RATE_PCT, "bank_rate_note": BANK_RATE_NOTE, "recommended_min_capital": min_cap,
                 "fees": {"fixed_egp": costs.FIXED_EGP, "var_pct": costs.VAR_PCT, "fra_min_egp": costs.FRA_MIN_EGP}}
    last = mkt["liq"].index[-1]
    recent = {st["sym"] for st in stocks if (last - st["dates"][-1]).days <= 10}
    liq_last = mkt["liq"].iloc[-1]
    liquid = sorted(s for s, v in liq_last.items() if v >= knowledge.LIQ_PCT and s in recent)
    pats = kb["patterns"]
    common = {"version": version, "generated_at": _now(), "provider": provider, "period_requested": period,
              "universe_size": len(stocks), "period": kb["period"], "split_date": kb["split_date"]}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "patterns.json"), "w", encoding="utf-8") as f:
        json.dump(dict(common, baseline=kb["baseline"], tested=len(pats),
                       validated_bullish=[p["name"] for p in pats if p["validated"] and p["direction"] > 0],
                       validated_bearish=[p["name"] for p in pats if p["validated"] and p["direction"] < 0],
                       patterns=pats), f, ensure_ascii=False, indent=1, default=_jsonable)
    with open(os.path.join(out_dir, "backtest.json"), "w", encoding="utf-8") as f:
        json.dump(dict(common, fee_pct_per_side=strategy.FEE_PCT_PER_SIDE, baseline=kb["baseline"], system=sysr,
                       money=money_cfg, capital_analysis=grid, stress_slippage=brief(stress),
                       trust=trust, trust_score=f"{sum(t['ok'] for t in trust)}/{len(trust)}",
                       walk_forward=wf, monte_carlo=mc, robustness=rob, at_recommended_capital=at_min,
                       system_fdr_only=brief(sys_fdr), fdr_patterns=sorted(fdr_names),
                       without_breaker=brief(no_breaker), system_reference=brief(ref),
                       system_without_gap_rule=brief(sys_any),
                       validated=sysr["validated"], verdict_ar=verdict_ar(sysr, capital), errors=errors[:80],
                       runtime_s=round(time.time() - t0)), f, ensure_ascii=False, indent=1, default=_jsonable)
    with open(os.path.join(out_dir, "universe.json"), "w", encoding="utf-8") as f:
        json.dump({"generated_at": _now(), "fetched": len(stocks), "requested": len(syms), "liquid": liquid,
                   "errors": errors}, f, ensure_ascii=False, indent=1, default=_jsonable)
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
    print("verdict:", verdict_ar(sysr, capital))
    return {"kb": kb, "system": sysr, "liquid": liquid}


if __name__ == "__main__":
    main(*sys.argv[1:3])

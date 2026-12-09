"""Daily research (GitHub Actions): every EGX stock, 10 years of history ->
docs/patterns.json (what works on EGX), docs/backtest.json (3-agent system on unseen data), docs/universe.json."""
import json, os, sys, time, datetime as dt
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
            rows.append(row)
            if row["trades"] and (best is None or (row["cagr_pct"] or -99) > (best["cagr_pct"] or -99)):
                best = row
        if best:
            best["best"] = True
    good = [r for r in rows if r.get("best") and r["trades"] >= 30 and (r["cagr_pct"] or -99) >= BANK_RATE_PCT + 10]
    return rows, (min(r["capital"] for r in good) if good else None)


def best_slots(rows, capital):
    """Slots for the user's capital: the better of 1/2 at the nearest tested capital not above it."""
    caps = sorted({r["capital"] for r in rows})
    near = max([c for c in caps if c <= capital] or caps[:1])
    cand = [r for r in rows if r["capital"] == near and r["trades"]]
    return max(cand, key=lambda r: r["cagr_pct"] or -99)["slots"] if cand else 2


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
    sysr["usd"] = usd_view(sysr, kb, provider)
    sysr["beats_bank"] = bool((sysr.get("cagr_pct") or -99) > BANK_RATE_PCT)
    money_cfg = {"capital": capital, "slots": slots, "risk_cap": RULES["risk_cap"], "min_gain_cost": RULES["min_ratio"],
                 "slippage_pct": RULES["slippage"], "kill_dd": RULES["kill_dd"], "pause_days": money.PAUSE_DAYS,
                 "bank_rate_pct": BANK_RATE_PCT, "bank_rate_note": BANK_RATE_NOTE, "recommended_min_capital": min_cap,
                 "fees": {"fixed_egp": costs.FIXED_EGP, "var_pct": costs.VAR_PCT, "fra_min_egp": costs.FRA_MIN_EGP}}
    brief = lambda r: {k: v for k, v in r.items() if k not in ("recent_trades", "trade_list")}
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
    print("verdict:", verdict_ar(sysr, capital))
    return {"kb": kb, "system": sysr, "liquid": liquid}


if __name__ == "__main__":
    main(*sys.argv[1:3])

"""Daily research (GitHub Actions): every EGX stock, 10 years of history ->
docs/patterns.json (what works on EGX), docs/backtest.json (3-agent system on unseen data), docs/universe.json."""
import json, os, sys, time, datetime as dt
from engine import data, knowledge, strategy, universe

ROOT = os.path.dirname(os.path.abspath(__file__))


def _jsonable(o):
    """numpy scalars -> plain Python (json can't write numpy bool/int)."""
    import numpy as np
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def verdict_ar(sysr):
    if not sysr.get("trades"):
        return "مفيش نمط نجح بشكل مؤكد في الجزء الأول من التاريخ، فالنظام ما دخلش صفقات في فترة الاختبار."
    if sysr["validated"]:
        return "النظام تفوّق على اختيار أسهم عشوائية في نفس الأيام، على فترة ما شافهاش قبل كده، والفرق مؤكد إحصائيًا."
    if (sysr.get("edge_pct") or 0) > 0:
        return "النظام كسب أكتر من متوسط السوق في نفس الأيام، لكن الفرق لسه مش مؤكد إحصائيًا."
    return "النظام ما تفوّقش على اختيار أسهم عشوائية في نفس الأيام، ومحتاج تعديل قبل الاعتماد عليه."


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
    sysr = knowledge.system_backtest(stocks, mkt, kb)                       # official: live entry rule
    sys_any = knowledge.system_backtest(stocks, mkt, kb, gap_rule=False)    # reference: always fill at open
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
                       system_without_gap_rule={k: v for k, v in sys_any.items() if k not in ("recent_trades", "trade_list")},
                       validated=sysr["validated"], verdict_ar=verdict_ar(sysr), errors=errors[:80],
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
    print("verdict:", verdict_ar(sysr))
    return {"kb": kb, "system": sysr, "liquid": liquid}


if __name__ == "__main__":
    main(*sys.argv[1:3])

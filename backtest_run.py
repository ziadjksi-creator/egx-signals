"""Backtest the live rules on real history and write docs/backtest.json. Runs on GitHub Actions."""
import json, os, sys, datetime as dt
from engine import data, backtest, strategy

ROOT = os.path.dirname(os.path.abspath(__file__))
PARAMS = {"min_score": 60, "min_rr": 1.5, "min_net": 0.5, "max_hold": 10}


def verdict_ar(res):
    S, edge, t = res["strategy"], res["edge_pct_per_trade"], res["edge_t"]
    if not S.get("n"):
        return "لا توجد صفقات كافية للحكم."
    if S["n"] < 30:
        return f"عدد الصفقات ({S['n']}) قليل جدًا للحكم بثقة."
    if edge is not None and edge > 0 and t is not None and t >= 2:
        return "الاستراتيجية أفضل من الدخول العشوائي بفرق له دلالة إحصائية."
    if edge is not None and edge > 0:
        return "الاستراتيجية أفضل من الدخول العشوائي، لكن الفرق غير مؤكد إحصائيًا بعد."
    return "الاستراتيجية الحالية لا تتفوق على الدخول العشوائي، وتحتاج تعديل قبل الاعتماد عليها."


def main(provider="yahoo", period="3y", out_dir=None):
    out_dir = out_dir or os.path.join(ROOT, "docs")
    version = open(os.path.join(ROOT, "VERSION")).read().strip()
    dfs, index_df, src, errors = data.fetch_universe(provider, period)
    res = backtest.run_universe(dfs, index_df, **PARAMS)
    res.update({"version": version,
                "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
                "provider": provider, "period_requested": period, "index_source": src,
                "universe_size": len(dfs), "fee_pct_per_side": strategy.FEE_PCT_PER_SIDE,
                "params": PARAMS, "errors": errors})
    res["verdict_ar"] = verdict_ar(res)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "backtest.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    keys = ("period", "universe_size", "index_source", "strategy", "baseline_every_day", "edge_pct_per_trade",
            "edge_t", "by_regime", "verdict_ar")
    print(json.dumps({k: res[k] for k in keys}, ensure_ascii=False, indent=1))
    return res


if __name__ == "__main__":
    main(*sys.argv[1:3])

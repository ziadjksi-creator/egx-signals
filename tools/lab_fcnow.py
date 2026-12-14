"""Tonight's forecast list from the committed model, for a night when the evening run has already passed
(the first night of 2.0). Same steps as run.py: newest session with enough stocks, today(), log, judge."""
import json
import os
import sys

from lab_common import ROOT, frames, save

sys.path.insert(0, ROOT)
from engine import forecast, jumpcast  # noqa: E402


def main():
    fr, notes = frames(fresh=False)
    model = json.load(open(os.path.join(ROOT, "data", "forecast_model.json"), encoding="utf-8"))
    rep = json.load(open(os.path.join(ROOT, "docs", "forecast_study.json"), encoding="utf-8"))
    last = {s: str(f.index[-1].date()) for s, f in fr.items()}
    days = sorted(set(last.values()), reverse=True)
    day, fresh = None, {}
    for d in days[:5]:
        fresh = {s: f for s, f in fr.items() if d in {str(t.date()) for t in f.index[-8:]}}
        if jumpcast.pool_ok(sum(1 for s in fresh if last[s] >= d), len(fr)):
            day = d
            break
    if not day:
        save("forecast.json", {"error": "no day with enough stocks", "notes": notes})
        return
    cut = {s: f[f.index <= day] for s, f in fr.items()}
    fresh = {s: f for s, f in cut.items() if str(f.index[-1].date()) == day}
    preds = forecast.today(model, fresh, rep, day)
    fst = {"tonight": {"date": day, "preds": preds, "pool": {"n": len(fresh), "of": len(fr)}}}
    fst = forecast.judge(forecast.log(fst, day, preds), cut)
    fst["pool_check"] = {"date": day, "n": len(fresh), "of": len(fr), "ok": True}
    fst["study"] = forecast.summary(rep)
    fst["study_meta"] = {k: rep.get(k) for k in ("trained_until", "n_feats", "embargo", "fee_rt_pct", "generated")}
    fst["made_by"] = "lab (first night of 2.0)"
    save("forecast.json", fst)
    print(day, len(preds), notes, json.dumps(preds[:3], ensure_ascii=False)[:600])


if __name__ == "__main__":
    main()

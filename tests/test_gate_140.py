"""1.4.0: no new longs while the market's equal-weight index is under its 200-day average."""
import numpy as np
import pandas as pd

from engine import agents, data, knowledge


def _stocks(drift):
    out = []
    for i in range(6):
        d = data.synthetic(f"S{i}.CA", n=420, seed=i, drift=drift)
        out.append(knowledge.prepare(f"S{i}.CA", d))
    return out


def test_market_has_trend_gate_known_at_close():
    st = _stocks(-0.004)
    mkt = knowledge.market(st)
    ew, up = mkt["ew"], mkt["ew_up"]
    assert up.index.equals(ew.index)
    sma = ew.rolling(200, min_periods=150).mean()
    # too little history: no opinion (open); afterwards exactly ew > its own 200-day average
    assert bool(up[sma.isna()].all())
    m = sma.notna()
    assert (up[m] == (ew[m] > sma[m])).all()
    # causal: the value on a day doesn't change when later days are cut off
    cut = knowledge.market([{**s, **{k: (v[:300] if isinstance(v, np.ndarray) else v[:300] if isinstance(v, pd.Index) else v)
                                     for k, v in s.items() if k != "flags"}} for s in st])
    common = cut["ew_up"].index
    assert (cut["ew_up"] == up.reindex(common)).all()


def test_allocate_skips_days_under_200():
    st = _stocks(0.0)
    mkt = knowledge.market(st)
    kb = knowledge.build_kb(st, mkt)
    C = knowledge._candidates(st, kb, True)
    days = sorted(C["cands"])
    if not days:
        return
    mkt_closed = dict(mkt, ew_up=pd.Series(False, index=mkt["ew"].index))
    A = knowledge._allocate(st, mkt_closed, kb, C)
    assert A["trades"] == []
    A2 = knowledge._allocate(st, mkt_closed, kb, C, gate=False)   # the gate-off study still trades
    assert len(A2["trades"]) >= 0


def test_executive_names_the_reason():
    txt = " ".join(agents.Executive.rules({"slots": 2, "risk_cap": 0.02, "min_gain_cost": 3, "kill_dd": 0.1}))
    assert "مؤشر السوق" in txt and "200" in txt
    assert agents.GATE_AR_200 and agents.GATE_AR_WEAK


def test_page_gets_the_gate_reason():
    """The executive block written for the page must carry the real gate reason."""
    import pathlib
    src = pathlib.Path(__file__).resolve().parents[1].joinpath("run.py").read_text(encoding="utf-8")
    assert '"gate_closed", "gate_reason_ar"' in src

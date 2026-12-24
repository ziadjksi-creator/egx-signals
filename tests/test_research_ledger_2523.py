"""2.52.3: the research ledger records every run whose numbers changed, so its "last" row matches backtest.json."""
import os

import research_run as rr


def _sys(trades, cagr):
    return {"trades": trades, "avg_ret_pct": 1.0, "cagr_pct": cagr, "mtm_max_drawdown_pct": -20.0}


def _ov(pbo):
    return {"variants": 38, "trials_counted": 167, "pbo": {"pbo": pbo}, "dsr": {"dsr": 0.9}}


def test_same_day_same_version_rerun_with_new_numbers_is_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(rr, "_now", lambda: "2026-12-23T19:00:00Z")
    path = os.path.join(tmp_path, "ledger.jsonl")
    a = rr.research_ledger("9.9.9", _sys(359, 47.3), _ov(0.2), str(tmp_path), path=path)
    b = rr.research_ledger("9.9.9", _sys(327, 67.7), _ov(0.457), str(tmp_path), path=path)
    assert a["runs"] == 1 and b["runs"] == 2 and b["versions"] == 1
    assert b["last"]["oos_trades"] == 327 and b["last"]["pbo"] == 0.457      # "last" is the newest run, not the morning's
    c = rr.research_ledger("9.9.9", _sys(327, 67.7), _ov(0.457), str(tmp_path), path=path)
    assert c["runs"] == 2                                                     # an identical rerun adds nothing
    with open(path, encoding="utf-8") as f:
        assert len([x for x in f if x.strip()]) == 2                          # rows are only ever appended

import json

import numpy as np
import pandas as pd

from engine import costs, forecast as fc
from tests.test_nextday import _frames


def test_study_ranges_are_honest_and_model_is_plain_json():
    fr, _ = _frames(n_st=40, n=1300)
    m, rep = fc.study(fr, first_year=2019, kinds=("lin",))
    json.dumps(m)   # numbers only, never a pickle
    for h in ("1", "5"):
        r = rep["horizons"][int(h)] if int(h) in rep["horizons"] else rep["horizons"][h]
        c = r[r["chosen"]]
        assert 72 <= c["cover80_pct"] <= 88, c["cover80_pct"]
        assert 42 <= c["cover50_pct"] <= 58, c["cover50_pct"]
        # 2.10: the chance to rise is checked in fifths, and each fifth is roughly what it said
        ur = c["up_rel"]
        assert len(ur) == 5 and sum(b["n"] for b in ur) == c["rows"]
        assert all(abs(b["said_pct"] - b["real_pct"]) < 15 for b in ur), ur
    # the planted next-day pull-back is found out of sample
    r1 = rep["horizons"].get(1) or rep["horizons"]["1"]
    assert r1[r1["chosen"]]["ic_mean"] > 0.03


def test_noise_finds_no_edge():
    fr, _ = _frames(n_st=40, n=1300, plant=False, seed=11)
    _, rep = fc.study(fr, first_year=2019, kinds=("lin",))
    r1 = rep["horizons"].get(1) or rep["horizons"]["1"]
    assert abs(r1[r1["chosen"]]["ic_mean"]) < 0.03


def test_today_numbers_are_ordered_and_priced():
    fr, idx = _frames(n_st=30, n=1100)
    m, rep = fc.study(fr, first_year=2019, kinds=("lin",))
    assert all(m["horizons"][h].get("res") for h in ("1", "5"))   # ranges centred on the expected move
    p = fc.today(m, fr, rep)
    assert 15 <= len(p) <= 30   # penny or thin stocks are left out, as in the next-day model
    for x in p:
        for h in ("h1", "h5"):
            v = x[h]
            assert v["lo"] <= v["lo50"] <= v["mid"] <= v["hi50"] <= v["hi"]
            assert 0 <= v["up"] <= 100 and 0 <= v["big"] <= 100
            assert v["px_lo"] <= v["px_mid"] <= v["px_hi"]
            assert v["lo"] <= v["avg"] <= v["hi"]   # the number sits inside its own range: one story
    assert [x["rank"] for x in p] == list(range(1, len(p) + 1))
    a5 = [x["h5"]["avg"] for x in p]
    assert all(b <= a + 1e-9 for a, b in zip(a5, a5[1:]))   # a higher place never shows a lower expected move
    assert fc.today(m, fr, rep, day="1999-01-01") == []   # stale bars never produce numbers


def test_today_never_uses_tomorrow():
    fr, idx = _frames(n_st=20, n=900)
    m, rep = fc.study(fr, first_year=2019, kinds=("lin",))
    cut = idx[700]
    a = fc.today(m, {s: f.loc[:cut] for s, f in fr.items()}, rep)
    fr2 = {s: f.copy() for s, f in fr.items()}
    for f in fr2.values():
        f.iloc[701:, :4] *= 2.0
    b = fc.today(m, {s: f.loc[:cut] for s, f in fr2.items()}, rep)
    assert json.dumps(a) == json.dumps(b)


def test_log_and_judge_score_the_ranges_after_the_sessions_close():
    fr, idx = _frames(n_st=20, n=900)
    m, rep = fc.study(fr, first_year=2019, kinds=("lin",))
    st = {}
    for t in (idx[880], idx[881]):
        day = str(t.date())
        part = {s: f.loc[:t] for s, f in fr.items()}
        st = fc.log(st, day, fc.today(m, part, rep, day))
    st = fc.log(st, str(idx[881].date()), fc.today(m, {s: f.loc[:idx[881]] for s, f in fr.items()}, rep))
    assert len(st["days"]) == 2   # the same evening is never booked twice
    st = fc.judge(st, fr)
    lv = st["live"]
    n = len(st["days"][0].get("p", {})) or lv["h1_n"] // 2
    assert lv["h1_n"] >= 20 and lv["h5_n"] == lv["h1_n"], (lv, n)
    assert 40 <= lv["h1_cover80_pct"] <= 100
    assert lv["top5_days"] == 2
    assert lv["h1_miss_n"] == lv["h1_n"] - round(lv["h1_n"] * lv["h1_cover80_pct"] / 100)
    assert 0 <= lv["h1_miss_above"] <= lv["h1_miss_n"]
    json.dumps(st)
    assert isinstance(fc.summary(rep), dict)


def test_flow_features_see_only_the_past():
    fr, idx = _frames(n_st=6, n=300, plant=False)
    X = pd.DataFrame(index=pd.MultiIndex.from_product([idx, list(fr)], names=["date", "sym"]))
    a = fc.flow_features(fr, X.index)
    fr2 = {s: f.copy() for s, f in fr.items()}
    for f in fr2.values():
        f.iloc[250:] *= 1.7
    b = fc.flow_features(fr2, X.index)
    for k in fc.FLOW:
        np.testing.assert_allclose(a[k].loc[:idx[249]].to_numpy(), b[k].loc[:idx[249]].to_numpy(), equal_nan=True)


def test_a_night_is_rebooked_only_after_a_retrain_and_before_judging():
    p1 = [{"s": "A.CA", "px": 10.0, "rank": 1, "h1": {"lo": -1, "hi": 1}, "h5": {"lo": -3, "hi": 3}}]
    p2 = [{"s": "A.CA", "px": 10.0, "rank": 1, "h1": {"lo": -2, "hi": 2}, "h5": {"lo": -4, "hi": 4}}]
    st = fc.log({}, "2026-12-14", p1, "t1")
    st = fc.log(st, "2026-12-14", p2, "t1")          # same model: the first booking stands
    assert st["days"][0]["p"]["A.CA"][1] == -1 and "re" not in st["days"][0]
    st = fc.log(st, "2026-12-14", p2, "t2")          # retrained on the same closes: re-booked, marked
    assert st["days"][0]["p"]["A.CA"][1] == -2 and st["days"][0]["re"] == 1
    st["days"][0]["h1_done"] = True
    st = fc.log(st, "2026-12-14", p1, "t3")          # once judged, never changed
    assert st["days"][0]["p"]["A.CA"][1] == -2
    st = fc.log(st, "2026-12-15", p1, "t3")
    st = fc.log(st, "2026-12-14", p1, "t4")          # an older night (a newer bar exists) is never re-booked
    assert st["days"][0]["p"]["A.CA"][1] == -2 and len(st["days"]) == 2


def test_edge_map_has_no_flat_steps():
    """2.5.0: bands pooled by the non-decreasing fit become one point, so two stocks at different places in the
    ranking never get the same expected move from a flat step (the chance to rise keeps its own band centres)."""
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2023-01-02", periods=300)
    idx = pd.MultiIndex.from_product([days, [f"S{i}" for i in range(60)]], names=["date", "symbol"])
    pct = pd.Series(rng.random(len(idx)), index=idx).groupby(level="date").rank(pct=True)
    # a true edge with a dip in the middle that the fit has to pool
    r = 0.002 * pct.to_numpy() - 0.004 * ((pct.to_numpy() > 0.5) & (pct.to_numpy() < 0.7)) + rng.normal(0, 0.001, len(idx))
    ed = fc.fit_edge(pd.DataFrame({"pct": pct.to_numpy(), "n5": r}, index=idx), "n5")
    assert ed and len(ed["p"]) < len(ed["pu"]) == len(ed["u"])
    assert all(b > a for a, b in zip(ed["e"], ed["e"][1:]))
    v = fc.apply_edge(ed, np.array([0.52, 0.58, 0.64]), 0.0)
    assert v[0] < v[1] < v[2]
    assert 0 <= fc.edge_up(ed, np.array([0.5]))[0] <= 1


def test_a_horizon_can_keep_its_own_training_setup():
    """2.6.1: the next-day forecast uses the leaf-wise trees, the 5-day one keeps the 2.5 setup (by_h).
    2.11.0: the next-day trees have room for 63 leaves of at least 400 rows; the 5-day setup is untouched."""
    c = fc.CFG
    assert c["gbm"].get("max_leaf_nodes") == 63 and c["gbm"]["min_samples_leaf"] == 400 and c["bag"] == 3
    h5 = {**c, **c["by_h"][5]}
    # 2.53.0: the 5-session trees are LightGBM (extra_trees) at the next-day size; the month keeps the 2.5 setup
    assert h5["gbm"] == fc.CFG_DAY_GBM and h5["bag"] == 3 and h5["target"] == c["target"]
    assert tuple(h5["kinds"]) == ("lin", "lgbm") and h5["lgbm"] == {"extra_trees": True}
    h20 = {**c, **c["by_h"][20]}
    assert h20["gbm"] == fc.CFG_250_GBM and "kinds" not in c["by_h"][20]


def test_daily_list_record_is_judged_after_fees_and_follows_the_market_rule():
    """2.7.0: the daily rotation's record comes with the study, years unseen, fees only on the names that change."""
    fr, _ = _frames(n_st=40, n=1300)
    _, rep = fc.study(fr, first_year=2019, kinds=("lin",))
    D = rep.get("day")
    assert D and D["k"] == fc.DAY["k"] and set(D["caps"]) == {str(c) for c in fc.DAY_CAPS}
    d = D["caps"]["5000"]
    assert d["years"] and d["fee_rt_pct"] == fc.day_fee_pct(5000)
    a = d["all"]
    assert a["worst_pct"] <= 0 and 0 <= a["in_pct"] <= 100 and a["days"] > 200
    assert set(d["years"]) <= {str(y) for y in range(2019, 2031)}
    m = fc.market_now(fr)
    assert m and isinstance(m["on"], bool) and m["ma"] == fc.DAY["ma"]
    # with the market rule off on every session, the account never trades and never moves
    on, _ = fc.market_on(fr)
    score = pd.Series(np.random.default_rng(0).normal(size=200),
                      index=pd.MultiIndex.from_product([on.index[-50:], list(fr)[:4]], names=["date", "sym"]))
    old = fc.DAY["ma"]
    try:
        fc.DAY["ma"] = 10 ** 6       # the average never exists, so the rule is never "on"
        r = fc.day_record(score, fr)
    finally:
        fc.DAY["ma"] = old
    assert r["all"]["in_pct"] == 0 and r["all"]["acct_pct"] == 0


def test_daily_list_pays_thndr_real_fees_on_each_stocks_share():
    """2.7.2: the cost is Thndr's real round trip on account / k plus the fill, so a small account pays more,
    and the same picks lose more on it."""
    k = fc.DAY["k"]
    assert fc.day_fee_pct(5000) == round(costs.round_trip_pct(5000 / k) + 2 * costs.SLIPPAGE_PCT, 3)
    assert fc.day_fee_pct(2000) > fc.day_fee_pct(5000) > fc.day_fee_pct(50000) > 0.5
    fr, _ = _frames(n_st=30, n=900)
    on, _ = fc.market_on(fr)
    idx = pd.MultiIndex.from_product([on.index[-300:], list(fr)], names=["date", "sym"])
    score = pd.Series(np.random.default_rng(1).normal(size=len(idx)), index=idx)
    by = fc.day_by_capital(score, fr, caps=(2000, 50000))["caps"]
    small, big = by["2000"], by["50000"]
    assert small["fee_rt_pct"] > big["fee_rt_pct"] and small["pos_egp"] == round(2000 / k)
    assert small["all"]["acct_pct"] <= big["all"]["acct_pct"]


def test_daily_list_keeps_a_held_name_while_it_stays_in_the_top_hold():
    """2.9.0: a name already held stays while it is still in the top DAY["hold"] (3), so the list swaps less often
    than buying the top k (2) afresh every night, and each kept name pays no new round trip."""
    assert fc.DAY["hold"] >= fc.DAY["k"]
    fr, _ = _frames(n_st=30, n=900)
    on, _ = fc.market_on(fr)
    idx = pd.MultiIndex.from_product([on.index[-300:], list(fr)], names=["date", "sym"])
    score = pd.Series(np.random.default_rng(2).normal(size=len(idx)), index=idx)
    a = fc._day_rows(score, fr, 2, hold=2)
    b = fc._day_rows(score, fr, 2, hold=3)
    assert b["turn"].sum() < a["turn"].sum()
    assert fc.day_by_capital(score, fr, caps=(5000,))["caps"]["5000"]["hold"] == fc.DAY["hold"]


def test_real_record_follows_tomorrows_list_the_chances_and_the_daily_list():
    fr, idx = _frames(n_st=20, n=900)
    m, rep = fc.study(fr, first_year=2019, kinds=("lin",))
    st = {}
    for j, t in enumerate(idx[880:885]):
        day = str(t.date())
        part = {s: f.loc[:t] for s, f in fr.items()}
        st = fc.log(st, day, fc.today(m, part, rep, day), on=(j != 3), on_b=(j not in (1, 2)))
    # a night booked before 2.10 (no score, no chances) gets the new fields from the same numbers, once
    old = {"days": [{"date": st["days"][0]["date"], "m": "x", "p": {s: v[:6] for s, v in st["days"][0]["p"].items()}}]}
    part = {s: f.loc[:idx[880]] for s, f in fr.items()}
    old = fc.log(old, st["days"][0]["date"], fc.today(m, part, rep, st["days"][0]["date"]), "x")
    assert all(len(v) == 14 for v in old["days"][0]["p"].values())   # 2.49: + the month forecast
    # judged only once the sessions it needs have closed: the last night waits for the open after next
    cut = {s: f.loc[:idx[885]] for s, f in fr.items()}
    st = fc.judge(st, cut)
    lv = st["live"]
    assert lv["top1_days"] == 4 and lv["top1_excess_pct"] is not None
    assert lv["up1_n"] >= 50 and 0 <= lv["up1_said"] <= 100 and 0 <= lv["up1_real"] <= 100
    rows = lv["day_rows"]
    assert len(rows) == 4, rows
    assert all(len(r[5]) == 2 for r, j in zip(rows, range(4)) if j != 3)
    assert rows[3][3] == 0 and rows[3][4] == 1 and rows[3][5] == []   # market rule off: cash, the held names sold
    # a held name still in the top 3 is kept, so only a changed name pays a new round trip
    for a, b in zip(rows, rows[1:3]):
        assert b[2] == round(len(set(b[5]) - set(a[5])) / 2, 2)
    # 2.14: the breadth rule on trial runs its own list beside it, night by night on the same numbers
    rb = lv["day_rows_b"]
    assert [r[0] for r in rb] == [r[0] for r in rows]
    assert rb[0][5] == rows[0][5] and rb[0][1] == rows[0][1]
    assert rb[1][5] == [] and rb[1][4] == 1 and rb[2][5] == [] and rb[2][4] == 0
    assert len(rb[3][5]) == 2 and rb[3][2] == 1.0 and rb[3][3] == 1   # in the market while the rule in use is in cash
    st = fc.judge(st, fr)
    assert len(st["live"]["day_rows"]) == 5 and len(st["live"]["day_rows_b"]) == 5
    json.dumps(st)


def test_breadth_rule_reads_the_share_of_stocks_above_their_own_average():
    fr, idx = _frames(n_st=20, n=300)
    on, b = fc.breadth_on(fr)
    assert b.iloc[:49].eq(0).all() and 0 <= b.iloc[-1] <= 1
    assert bool(on.iloc[-1]) == (b.iloc[-1] > 0.5)
    mk = fc.market_now(fr)
    assert mk["b_th"] == 50 and mk["b_on"] == bool(on.iloc[-1]) and mk["b_pct"] == round(float(b.iloc[-1] * 100), 1)


def test_daily_list_skips_an_open_near_the_stocks_own_limit():
    # 2.15: 90% of the stock's own band, at most 9%: 4.5% for a 5% stock, 9% for 10% and 20%, 9% when the band is unknown
    assert [round(float(x), 4) for x in fc.gap_line([0.05, 0.10, 0.20, float("nan")])] == [0.045, 0.09, 0.09, 0.09]

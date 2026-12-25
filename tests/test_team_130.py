"""1.3.0: the factor lab (Shady), the formula miner (Yusuf), the placebo (Nader), Deflated Sharpe (Shadia),
today's stocks (Rashid) and ideas from similar GitHub projects (Salim)."""
import numpy as np
import pandas as pd

from engine import alpha_lab as al
from engine import salim_ideas as si


def _market(n=50, t=1400, rev=0.2, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2019-01-01", periods=t)
    R = rng.normal(0, 0.02, (t, n))
    for i in range(10, t):
        R[i] += -rev * R[i - 5:i].sum(0) / 5      # a planted short-term reversal
    dfs = {}
    for j in range(n):
        c = 100 * np.exp(np.cumsum(R[:, j]))
        o = c * np.exp(rng.normal(0, 0.005, t))
        dfs[f"S{j}.CA"] = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.01, "low": np.minimum(o, c) * 0.99,
                                        "close": c, "volume": rng.integers(10_000, 1_000_000, t).astype(float)}, index=idx)
    return dfs


def _act(log):
    return lambda kind, text, xp=0, place="": log.append((kind, text))


def test_a_planted_reversal_is_found_and_holds_on_the_unseen_part():
    st, log = {}, []
    done = al.factor_round(st, _market(), _act(log), "2026-12-12", k=len(al.CATALOG))
    assert len(done) == len(al.CATALOG) and st["counts"]["experiment"] == len(al.CATALOG)
    r = st["factors"]["rev5"]
    assert r["sign"] == 1 and r["train"]["t"] > al.TRAIN_T and r["hold"]["t"] > al.HOLD_T
    assert al.confirmed(r) and r["train"]["spread_pct"] > 0


def test_no_effect_on_pure_noise_is_not_confirmed():
    st = {}
    al.factor_round(st, _market(rev=0.0, seed=3), _act([]), "2026-12-12", k=len(al.CATALOG))
    assert not al.confirmed(st["factors"]["rev5"])


def test_factors_are_not_judged_again_before_a_month():
    st, dfs = {}, _market()
    al.factor_round(st, dfs, _act([]), "2026-12-12", k=len(al.CATALOG))
    assert al.factor_round(st, dfs, _act([]), "2026-12-20") == []
    assert len(al.factor_round(st, dfs, _act([]), "2027-01-20", k=2)) == 2


def test_ic_days_do_not_overlap():
    dfs = _market(t=600)
    P = al.panel(dfs)
    ic, _ = al.ic_series(al.factor(P, "rev5"), al.fwd(P))
    gaps = np.diff(P["close"].index.get_indexer(ic.index))
    assert (gaps >= al.H).all()


def test_yusuf_mines_counts_every_formula_and_judges_the_best_once_on_unseen_dates():
    st, log = {}, []
    rec = al.miner_night(st, _market(rev=0.35), _act(log), "2026-12-12")      # strong enough to be there a session later
    assert rec and st["gp"]["tried"] == rec["tried"] > 10 and st["gp"]["nights"] == 1
    assert rec["hold"] is not None and st["gp"]["held_tests"] == 1 and rec["need"] >= al.HOLD_T
    assert al.confirmed(rec) and any(k.startswith("gp:") for k in st["factors"])
    assert al.miner_night(st, _market(), _act(log), "2026-12-12") is None      # once a night


def test_formulas_round_trip():
    import random
    rng = random.Random(5)
    for _ in range(50):
        t = al.rand_tree(rng, 3)
        assert al._parse(al.show(t)) == t


def test_hold_bar_rises_with_the_number_judged():
    assert al.hold_bar(1) <= al.hold_bar(50) <= al.hold_bar(5000)


def test_placebo_tells_a_real_edge_from_luck():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.02, 6000)
    mon = np.repeat(np.arange(60), 100)
    hit = rng.random(6000) < 0.05
    luck = al.placebo(r, hit, mon)
    r2 = r.copy()
    r2[hit] += 0.01
    real = al.placebo(r2, hit, mon)
    assert real["p"] < 0.05 and luck["p"] > real["p"]
    c = al.placebo_check(r2, hit, mon)
    assert c["ok"] is None and c["info"]


def test_nader_reports_the_placebo_without_blocking():
    from engine import council
    from tests.test_council import _two_month_market
    dfs = _two_month_market()
    idea = {"title": "x", "when": [{"f": "ret1", "op": ">", "v": 0}], "horizon": 5}
    dv = council.devil(idea, dfs)
    pl = [c for c in dv["checks"] if c["key"] == "placebo"]
    if pl:
        assert pl[0]["ok"] is None
        assert not council.blocks_proposal({"devil": {"ok": True, "checks": pl}})


def test_deflated_sharpe_of_an_idea():
    dfs = _market()
    d = al.dsr_of({"title": "rev", "when": [{"f": "ret5", "op": "<", "v": -3}], "horizon": 5}, dfs, 40)
    assert d and 0 <= d["dsr"] <= 1 and d["trials"] == 40 and d["months"] >= 12


def test_rashid_today_stocks_from_confirmed_factors_only():
    st, dfs = {}, _market()
    al.factor_round(st, dfs, _act([]), "2026-12-12", k=len(al.CATALOG))
    v = al.today_stocks(st, dfs, "2026-12-12")
    ids = [f["id"] for f in v["factors"]]
    assert "rev5" in ids and all(al.confirmed(st["factors"][i]) for i in ids)
    assert all(len(f["top"]) <= 5 for f in v["factors"]) and "مش ترشيح" in v["note"]


def test_salim_gets_ideas_from_similar_projects_only_when_the_page_lacks_them():
    ideas = si.github_ideas("<html></html>")
    assert len(ideas) == len(si.GITHUB) and all("GitHub" in i["src"] for i in ideas)
    assert not any(i["sig"] == "gh:heatmap" for i in si.github_ideas("<div>خريطة حرارية</div>"))


def test_the_lab_calls_no_model_and_touches_no_rules_or_money():
    import ast
    tree = ast.parse(open("engine/alpha_lab.py", encoding="utf-8").read())
    mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {f"{n.module or ''}:{a.name}" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert mods <= {"math", "json", "os", "random", "numpy", "pandas", ":shadia", ":council", ":overfit", ":referee"}, mods


def test_the_split_is_on_dates_with_enough_stocks():
    dfs = _market(n=30, t=1400)
    early = pd.bdate_range("2010-01-01", periods=2000)          # one stock with a long sparse past
    c = 50 * np.exp(np.cumsum(np.random.default_rng(9).normal(0, 0.02, 2000)))
    dfs["OLD.CA"] = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e5}, index=early)
    P = al.panel(dfs)
    u = al.usable(P)
    assert len(u) < len(P["close"].index) and al.split_at(u) > al.split_at(P["close"].index)
    st = {}
    al.factor_round(st, dfs, _act([]), "2026-12-12", k=len(al.CATALOG))
    r = st["factors"]["rev5"]
    assert r["v"] == al.LAB_V and r["hold"] and r["train"]["days"] > r["hold"]["days"]


def test_records_judged_before_the_split_fix_are_judged_again():
    st = {"factors": {f["id"]: {"date": "2026-12-12", "verdict": "x"} for f in al.CATALOG}}
    assert len(al.factor_round(st, _market(), _act([]), "2026-12-13", k=3)) == 3

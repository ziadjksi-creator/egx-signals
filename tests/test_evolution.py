"""The living search must find a real edge, find nothing in noise, and never be allowed to cheat."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from engine import evolution as ev  # noqa: E402
from engine import referee, shadia  # noqa: E402


def market(n_stocks=40, n=1300, edge=0.0, seed=0, edge_until=None):
    """Random walks. With `edge`, a 5-day drop of more than 5% is followed by `edge` extra return the next day
    (only before `edge_until` when given: an edge that faded)."""
    r = np.random.default_rng(seed)
    idx = pd.bdate_range(end="2026-12-08", periods=n)
    out = {}
    for k in range(n_stocks):
        ret = r.normal(0.0003, 0.015, n)
        c = np.empty(n)
        c[0] = 100
        for i in range(1, n):
            bonus = edge if (edge and i > 5 and c[i - 1] / c[i - 6] - 1 < -0.05 and (edge_until is None or idx[i] < edge_until)) else 0.0
            c[i] = c[i - 1] * (1 + ret[i] + bonus)
        o = np.r_[c[0], c[:-1]] * (1 + r.normal(0, 0.003, n))
        h = np.maximum(o, c) * (1 + abs(r.normal(0, 0.004, n)))
        lo = np.minimum(o, c) * (1 - abs(r.normal(0, 0.004, n)))
        out[f"S{k}.CA"] = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c,
                                       "volume": r.integers(500_000, 2_000_000, n).astype(float)}, index=idx)
    return out


def live(dfs, rounds=8, st=None, start=0):
    st = st if st is not None else {"curiosity": [], "library": [], "experiments": [], "xp": 600}
    log = []
    act = lambda kind, text, xp=0, place="desk": log.append((kind, text))   # noqa: E731
    for i in range(start, start + rounds):
        shadia.round_(st, dfs, act, f"2026-12-{10 + i % 15:02d}", level_n=3, now_iso=f"2026-12-10T0{i % 9}:00:00")
    return st, log


def evolved(st):
    return [p for p in st.get("pipeline", []) if p.get("origin") == "evolved"]


# ---------- it works ----------
def test_finds_a_planted_edge_and_shadia_confirms_it():
    st, _ = live(market(edge=0.012, seed=1, n=1900))
    stable = [p for p in evolved(st) if p["status"] in ("ثابتة", "متابعة")]
    assert stable, "a real edge must survive every check, holdout included"
    assert any(w["f"] == "ret5" and w["op"] == "<" for p in stable for w in p["when"])        # the rule that was planted
    p = stable[0]
    assert p["lineage"] and p["gen"] >= 1 and any(c["key"] == "sealed" and c["ok"] for c in p["check"]["checks"])
    assert len(st["seal_book"]) >= 1 and st["seal_book"][0]["ok"]      # the sealed history was opened for it once, and written down
    assert st["evo"]["stable"] >= 1 and st["evo"]["hall"]


def test_finds_nothing_in_pure_noise():
    st, _ = live(market(edge=0.0, seed=2))
    assert not [p for p in evolved(st) if p["status"] in ("ثابتة", "متابعة")]
    assert st["evo"]["tests"] > 300                                   # it searched hard and still found nothing real


def test_an_edge_that_only_existed_in_the_past_is_killed_by_the_holdout():
    st, _ = live(market(edge=0.012, seed=3, n=1900, edge_until=pd.Timestamp("2023-12-20")))
    judged = [p for p in evolved(st) if p["status"] not in ("جديدة",)]
    assert judged and not [p for p in judged if p["status"] in ("ثابتة", "متابعة")]
    assert any(c["key"] == "sealed" and not c["ok"] for p in judged for c in p["check"]["checks"])
    assert all(p["sig"] in st["evo"]["graveyard"] for p in judged)    # and she remembers it as a dead end


# ---------- rule 1: the search never sees the verdict data ----------
def test_train_and_test_rows_never_touch_and_an_embargo_separates_them():
    dfs = market(n_stocks=10)
    pool = ev.Pool(dfs)
    assert not (pool.train & pool.test).any()
    s = pool.sessions
    assert (s < pool.cutoff).sum() - (s <= pool.day[pool.train].max()).sum() == referee.EMBARGO
    assert pool.day[pool.test].min() >= pool.cutoff and pool.cutoff_iso == referee.SEAL


def test_thresholds_come_from_training_rows_only():
    dfs = market(n_stocks=10)
    pool = ev.Pool(dfs)
    pool2 = ev.Pool({s: d.copy() for s, d in dfs.items()}, cutoff_iso=pool.cutoff_iso)
    for s, d in dfs.items():                                          # wreck everything after the cutoff
        d2 = d.copy()
        d2.loc[d2.index >= pd.Timestamp(pool.cutoff_iso), ["open", "high", "low", "close"]] *= 3
        dfs[s] = d2
    pool3 = ev.Pool(dfs, cutoff_iso=pool.cutoff_iso)
    for f in pool.feats[:5]:
        assert abs(pool3.at(f, 0.2) - pool2.at(f, 0.2)) < 0.5         # the quantiles barely move: they never saw it


def test_cutoff_is_frozen_once_and_new_days_only_grow_the_holdout():
    dfs = market(n_stocks=25, n=1300)
    evo = ev.new_state()
    p1 = ev.pool_for(dfs, evo)
    cut = evo["cutoff"]
    assert cut and p1.cutoff_iso == cut
    longer = {s: pd.concat([d, d.iloc[-60:].set_axis(pd.bdate_range(d.index[-1] + pd.Timedelta(days=1), periods=60))]) for s, d in dfs.items()}
    p2 = ev.pool_for(longer, evo)
    assert evo["cutoff"] == cut and p2.cutoff_iso == cut and p2.n_test > p1.n_test


# ---------- rule 2: the judge only gets stricter ----------
def test_bar_rises_with_every_test_and_evolved_ideas_pay_for_all_of_them():
    bars = [shadia.t_required(n) for n in (10, 100, 1_000, 10_000, 100_000)]
    assert bars == sorted(bars) and bars[0] >= 3.0
    st, _ = live(market(edge=0.012, seed=1), rounds=3)
    t1 = st["evo"]["tests"]
    _, _ = live(market(edge=0.012, seed=1), rounds=3, st=st, start=3)
    assert st["evo"]["tests"] > t1 > 0
    # evolution has no way to lower the bar: nothing in its module sets or imports a threshold override
    src = open(os.path.join(ROOT, "engine", "evolution.py"), encoding="utf-8").read()
    assert "t_required =" not in src and "MIN_N =" not in src and "COST_PCT =" not in src


# ---------- it remembers, learns, forgets, stays curious ----------
def test_graveyard_is_never_revisited():
    st, _ = live(market(seed=5), rounds=3)
    grave = set(st["evo"]["graveyard"])
    assert grave
    gen_mark = st["evo"]["gen"]
    pool = ev.pool_for(market(seed=5), st["evo"])
    live(market(seed=5), rounds=3, st=st, start=3)
    born_later = [g for g in st["evo"]["pop"] if g["gen"] > gen_mark]
    assert born_later and not [g for g in born_later if ev.sig(g, pool) in grave]


def test_verdicts_move_the_probabilities_but_exploration_never_dies():
    evo = ev.new_state()
    before = ev.op_probs(evo)
    for _ in range(60):
        ev.learn({"evo": evo}, {"when": [{"f": "rsi", "op": "<", "v": 30}], "lineage": [{"op": "cross"}], "title": "t", "sig": "x"}, stable=False)
    after = ev.op_probs(evo)
    assert after["cross"] < before["cross"] and after["cross"] >= 0.25 / len(ev.OPS)
    assert abs(sum(after.values()) - 1) < 1e-9
    fp = ev.feat_probs(evo, ["rsi", "ret5", "gap_pct"])
    assert fp["rsi"] < fp["ret5"] and fp["rsi"] >= 0.3 / 3
    for _ in range(60):
        ev.learn({"evo": evo}, {"when": [{"f": "ret5", "op": "<", "v": -5}], "lineage": [{"op": "nudge"}], "title": "ok", "checked_at": "d"}, stable=True)
    assert ev.op_probs(evo)["nudge"] > before["nudge"]


def test_what_she_learned_fades_every_round():
    st, _ = live(market(seed=6), rounds=1)
    st["evo"]["ops"]["nudge"].update(made=100, better=50)
    live(market(seed=6), rounds=1, st=st, start=1)
    assert st["evo"]["ops"]["nudge"]["made"] < 100 + 30            # decayed by FORGET before this round's new children


def test_web_ideas_become_founders_and_seeds_are_consumed():
    st, _ = live(market(seed=7), rounds=1)
    assert ev.seed(st, {"title": "x", "when": [{"f": "ret5", "op": "<", "v": -5}], "horizon": 5})
    assert not ev.seed(st, {"title": "x", "when": [{"f": "nonsense", "op": "<", "v": 1}], "horizon": 5})
    assert len(st["evo"]["seeds"]) == 1
    live(market(seed=7), rounds=1, st=st, start=1)
    assert st["evo"]["seeds"] == []


# ---------- hygiene ----------
def test_state_is_plain_json_bounded_and_reproducible():
    st, _ = live(market(seed=8), rounds=6)
    blob = json.dumps(st["evo"])
    assert len(blob) < 150_000 and len(st["evo"]["pop"]) <= ev.POP and len(st["evo"]["graveyard"]) <= ev.GRAVE_MAX
    st2, _ = live(market(seed=8), rounds=6)
    assert [g["when"] for g in st["evo"]["pop"]] == [g["when"] for g in st2["evo"]["pop"]]      # same inputs, same life


def test_short_history_is_skipped_politely_and_checks_still_run():
    st = {"curiosity": [], "library": [], "experiments": []}
    log = []
    act = lambda kind, text, xp=0, place="desk": log.append((kind, text))   # noqa: E731
    h = shadia.round_(st, market(n_stocks=6, n=300), act, "2026-12-11", level_n=3, now_iso="2026-12-11T01:00:00")
    assert h and any("تاريخ كفاية" in t for k, t in log) and "evo_line" not in st


def test_only_shadia_and_shady_use_the_search_never_the_trading_code():
    for f in ("run.py", "research_run.py", os.path.join("engine", "agents.py"), os.path.join("engine", "money.py"),
              os.path.join("engine", "signals.py"), os.path.join("engine", "strategy.py")):
        assert "evolution" not in open(os.path.join(ROOT, f), encoding="utf-8").read(), f


def test_feature_cache_is_keyed_by_content_not_by_memory_address():
    a, b = market(n_stocks=1, n=300, seed=11)["S0.CA"], market(n_stocks=1, n=300, seed=12)["S0.CA"]
    assert shadia.content_key(a) != shadia.content_key(b) and shadia.content_key(a) == shadia.content_key(a.copy())
    fa = shadia._feat(a)["ret5"].copy()
    fb = shadia._feat(b)["ret5"]
    assert not np.allclose(fa[10:], fb[10:], equal_nan=True)              # two different markets never share features

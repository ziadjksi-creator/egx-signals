"""Youssef the inventor and the owner's projects (0.87.0): real work on the training history, counted tests,
nothing reaches the paper book without the unseen history and Shadia, and no model or trading rule is touched."""
import ast
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from engine import context, council, evolution, inventor, projects, shadia, team  # noqa: E402
from engine import shady_mind as sm  # noqa: E402
from test_evolution import live, market  # noqa: E402

LOG = []


def act(kind, text, xp=0, place="desk"):
    LOG.append((kind, text))


def setup_function(_):
    context.clear()
    shadia._CACHE.clear()
    evolution._POOLS.clear()
    LOG.clear()


def teardown_function(_):
    context.clear()
    evolution._POOLS.clear()


def _team_state(dfs, rounds=2):
    context.use(dfs)
    st, _ = live(dfs, rounds=rounds)
    return st


# ---------- Youssef ----------
def test_he_maps_what_was_tried_and_invents_in_the_empty_places():
    dfs = market(n_stocks=30, n=1100, seed=2)
    st = _team_state(dfs)
    tests0 = st["evo"]["tests"]
    pairs0, _ = inventor.explored(st)
    out = inventor.night(st, dfs, "2026-12-11", "2026-12-11T01:00:00", act)
    assert out and 0 < out["tried"] <= inventor.PER_NIGHT
    inv = st["inventor"]
    assert st["evo"]["tests"] == tests0 + out["tried"]           # every invention is a counted test
    assert len(inv["ledger"]) == out["tried"] and all(x["why"] and x["title"] and x["sig"] for x in inv["ledger"])
    new_pairs = [x for x in inv["ledger"] if x["kind"] == "زوج جديد"]
    assert new_pairs and all(frozenset(w["f"] for w in x["when"]) not in pairs0 for x in new_pairs)   # really untried
    assert any(set(w["f"] for w in x["when"]) & set(inventor.NEW_TOOLS) for x in new_pairs)          # the new tools first
    cov = inv["coverage"]
    assert 0 <= cov["pct"] <= 100 and cov["pairs"] == len(evolution.pool_for(dfs, st["evo"]).feats) * (cov["feats"] - 1) // 2
    assert all(s["origin"] == "invent" for s in st["evo"]["seeds"]) and len(st["evo"]["seeds"]) <= inventor.SEED_MAX
    assert any(m["from"] == "يوسف" and m["kind"] == "invent" for m in st["team"]["room"])
    for _ in range(inventor.SESSIONS_PER_NIGHT - 1):   # 1.1.0: up to 4 sessions a night, then he stops
        assert inventor.night(st, dfs, "2026-12-11", "2026-12-11T03:00:00", act)
    assert inventor.night(st, dfs, "2026-12-11", "2026-12-11T03:00:00", act) is None
    assert st["inventor"]["nights"] == 1 and st["inventor"]["tried"] > 12
    # her next round takes his seeds as founders, and the search remembers where they came from
    live(dfs, rounds=1, st=st, start=5)
    assert any("invent" in (g.get("anc") or []) for g in st["evo"]["pop"]) or any(x["fate"] == "اتدفنت في البحث" for x in inv["ledger"]) \
        or not st["evo"]["seeds"]
    out2 = inventor.night(st, dfs, "2026-12-12", "2026-12-12T01:00:00", act)
    sigs = [x["sig"] for x in inv["ledger"]]
    assert out2 and len(sigs) == len(set(sigs))                   # never the same invention twice
    assert "يوسف" in team.refresh(st)["people"]


def test_a_task_points_his_nights_at_what_the_owner_asked():
    dfs = market(n_stocks=30, n=1100, seed=4)
    st = _team_state(dfs, rounds=1)
    who, ref, text = council.parse_task("[يوسف] جرّب السيولة مع حالة السوق")
    assert who == "يوسف"
    council.add_task(st, who, ref, "[يوسف] جرّب السيولة مع حالة السوق", "2026-12-11", act)
    inventor.night(st, dfs, "2026-12-11", "2026-12-11T01:00:00", act)
    assert st["inventor"]["focus"][:2] == ["mkt_breadth", "mkt_ret5"] or "rank_vol" in st["inventor"]["focus"]
    assert st["tasks"][-1]["status"] == "done"
    first = [x for x in st["inventor"]["ledger"] if x["kind"] == "زوج جديد"][0]
    assert {w["f"] for w in first["when"]} & set(st["inventor"]["focus"])


# ---------- projects ----------
def _open(st, q, today="2026-12-11"):
    raw = f"[{projects.TAG}] {q}"
    who, ref, _ = council.parse_task(raw)
    assert who == projects.TAG
    council.add_task(st, who, ref, raw, today, act)
    projects.round_(st, None, today, today + "T10:00:00", act)
    return projects.P(st)["list"][-1]


def _studied(st, p, when, today):
    st.setdefault("library", []).append({"date": today, "topic": p["q"], "summary": "ملخص من مصادر", "points": [], "sources": [{"title": "x"}]})
    st.setdefault("experiments", []).append({"title": "فكرة شادي", "when": when, "horizon": 5, "source_topic": p["q"], "n": 100, "t": 2.5})


def test_a_project_runs_every_step_and_a_real_edge_reaches_shadia():
    dfs = market(n_stocks=40, n=1300, edge=0.012, seed=1)
    st = _team_state(dfs, rounds=1)
    p = _open(st, "الأسهم اللي نزلت جامد 5 أيام ورا بعض بترتد؟")
    assert p["stage"] == "بحث" and "ret5" in p["feats"] and st["tasks"][-1]["status"] == "done"
    assert st["curiosity"][0]["q"] == p["q"]                          # Shady studies it first
    _studied(st, p, [{"f": "ret5", "op": "<", "v": -5.0}], "2026-12-11")
    projects.round_(st, dfs, "2026-12-11", "2026-12-11T12:00:00", act)
    assert p["stage"] == "اختراع" and p["seed"]
    projects.round_(st, dfs, "2026-12-11", "2026-12-11T13:00:00", act)   # inventing waits for the night
    assert p["stage"] == "اختراع"
    tests0 = st["evo"]["tests"]
    projects.round_(st, dfs, "2026-12-12", "2026-12-12T01:00:00", act, night=True)
    assert 1 <= len(p["hyps"]) <= projects.MAX_HYP and st["evo"]["tests"] == tests0 + len(p["hyps"])
    assert p["sent"] and p["stage"] == "حكم"
    sent = [x for x in st["pipeline"] if x.get("project") == p["id"]]
    assert sent and all(x["status"] == "جديدة" and x["origin"] == "project" for x in sent)
    assert all(h["verdict"] for h in p["hyps"])
    for x in sent:                                                    # Shadia and Nader judge them
        x["status"], x["devil"] = "ثابتة", {"ok": True}
    projects.round_(st, dfs, "2026-12-12", "2026-12-12T02:00:00", act, night=True)
    projects.round_(st, dfs, "2026-12-12", "2026-12-12T03:00:00", act, night=True)
    assert p["stage"] == "اتقفل" and p["conclusion"].startswith("لقينا حاجة") and p["next_q"]
    assert any(x["q"] == p["next_q"] for x in st["curiosity"])
    assert any(ls["src"] == "project" for ls in st["team"]["lessons"])


def test_in_noise_a_project_says_no_and_sends_nothing():
    dfs = market(n_stocks=40, n=1300, seed=7)
    st = _team_state(dfs, rounds=1)
    p = _open(st, "السيولة العالية في سوق قوي بتكسب؟")
    projects.round_(st, dfs, "2026-12-14", "2026-12-14T12:00:00", act)       # two days and no study: it moves on
    assert p["stage"] == "اختراع"
    projects.round_(st, dfs, "2026-12-15", "2026-12-15T01:00:00", act, night=True)
    assert not p["sent"] and p["stage"] == "خلاصة"
    projects.round_(st, dfs, "2026-12-15", "2026-12-15T02:00:00", act, night=True)
    assert p["stage"] == "اتقفل" and "لأ" in p["conclusion"]
    assert not [x for x in st.get("pipeline", []) if x.get("project")]


def test_at_most_three_projects_at_once():
    st = {"curiosity": [], "tasks": []}
    for i in range(4):
        _open(st, f"سؤال رقم {i} عن السوق")
    assert len(projects.P(st)["list"]) == 3 and st["tasks"][-1]["status"] == "queued"


def test_no_model_no_journal_no_rules():
    for f, allowed in (("engine/inventor.py", {"itertools", "re", "zlib", "numpy", ":evolution", ":shady_mind", ":shadia", ":team", ":council", ":projects"}),
                       ("engine/projects.py", {"datetime", "itertools", "re", ":evolution", ":shady_mind", ":shadia", ":team", ":council", ":anomalies"}),
                       ("engine/context.py", {"numpy", "pandas", ".shadia:content_key"})):
        tree = ast.parse(open(os.path.join(ROOT, f), encoding="utf-8").read())
        mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        mods |= {f"{n.module or ''}:{a.name}" if n.level == 1 and not n.module else f".{n.module}:{a.name}" if n.level else f"{n.module}:{a.name}"
                 for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
        assert mods <= allowed, (f, mods - allowed)
    assert sm.FEATURES["rank_vol"]

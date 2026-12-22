"""2.39.0: each member makes a numeric guess, grades it later and corrects his next guess from his misses."""
from engine import minds


def _idea(i, ok, who="شادي"):
    chk = {"ok": ok, "checks": [{"key": "t", "ok": ok, "ar": ""}]}
    return {"key": f"ret1>{i}|5", "title": "x", "when": [{"f": "ret1", "op": ">", "v": i}], "horizon": 5,
            "found_by": who, "date": f"2026-12-{10 + i % 9:02d}", "checked_at": f"2026-12-{10 + i % 9:02d}T{i % 24:02d}",
            "status": "ثابتة" if ok else "مش ثابتة", "check": chk}


def test_guess_then_grade_then_learn():
    st = {"pipeline": [_idea(i, True) for i in range(10)]}
    minds.think(st, "2026-12-20", "t0")
    op = st["minds"]["شادي"]["open"]
    assert op["p"] > 0.8 and op["n0"] == 10
    st["pipeline"] += [_idea(20 + i, False) for i in range(5)]   # reality: all five failed
    minds.think(st, "2026-12-21", "t1")
    m = st["minds"]["شادي"]
    last = m["history"][-1]
    assert last["got"] == 0 and not last["right"] and m["bias"] < 0
    assert m["open"]["p"] < op["p"]   # he lowered his next guess after being too hopeful
    v = minds.view(st)["شادي"]
    assert v["record"]["n"] == 1 and v["thinking"]["p"] < 100 and "claim" in v["thinking"]


def test_shady_focus_adds_a_question():
    st = {"pipeline": [_idea(i, i % 2 == 0) for i in range(8)]}
    minds.think(st, "2026-12-21", "t")
    f = st["minds"]["شادي"]["focus"]
    assert f["f"] == "ret1" and any(x.get("from") == "عقل شادي" for x in st["curiosity"])


def test_shadia_raises_bar_when_book_loses():
    st = {"pipeline": []}
    pos = [{"status": "loss", "ret": -3.0 - (i % 3), "id": str(i), "exit_date": "2026-12-15"} for i in range(10)] + \
          [{"status": "win", "ret": 1.0, "id": f"w{i}", "exit_date": "2026-12-16"} for i in range(3)]
    minds.think(st, "2026-12-21", "2026-12-21T00:00:00+00:00", positions=pos)
    from engine import team
    assert team.cfg(st, "bar_bonus") > 0 and st["minds"]["شاديه"]["acted"]


def test_minds_use_no_model():
    import ast
    tree = ast.parse(open("engine/minds.py", encoding="utf-8").read())
    mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {f"{n.module or ''}:{a.name}" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert mods <= {"datetime", "math", "random", ":shadia", ":team"}, mods


def test_page_has_one_function_per_name():
    import re
    s = open("docs/index.html", encoding="utf-8").read()
    names = re.findall(r"\nfunction ([A-Za-z_$][\w$]*)\(", s)
    dup = {n for n in names if names.count(n) > 1}
    assert not dup, dup   # 2.40.2: a second mindBox() silently replaced the first one
    assert "${full?teamMind(n):''}" in s

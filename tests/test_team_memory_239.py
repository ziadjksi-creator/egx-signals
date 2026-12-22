"""2.39.0: followed ideas stay in the pipeline until their paper trades are judged, and a trade whose idea already
left is matched back to it (before, 0 of 12 closed idea trades reached the team's learning)."""
from engine import shadia, team


def _p(i, status):
    return {"key": f"ret1>{i}|5", "title": f"idea {i}", "when": [{"f": "ret1", "op": ">", "v": i}], "horizon": 5, "status": status}


def test_trim_keeps_followed():
    pipe = [_p(0, "متابعة"), _p(1, "ثابتة")] + [_p(i, "مش ثابتة") for i in range(2, 100)]
    out = shadia.trim(pipe, n=60)
    assert len(out) == 60 and out[0]["status"] == "متابعة" and out[1]["status"] == "ثابتة"
    assert out[-1]["key"] == "ret1>99|5"   # the newest of the rest kept, the oldest dropped


def test_from_key():
    w = shadia.from_key("close_pos>88.095|vol_ratio>1.247|5", "x")
    assert w["when"] == [{"f": "close_pos", "op": ">", "v": 88.095}, {"f": "vol_ratio", "op": ">", "v": 1.247}] and w["horizon"] == 5
    assert shadia.from_key("rsi<25.383|dist_ma200<-10|5")["when"][1] == {"f": "dist_ma200", "op": "<", "v": -10.0}
    assert shadia.from_key("bad") is None


def test_learn_live_restores_and_scores():
    st = {"pipeline": [_p(1, "مش ثابتة")]}
    pos = [{"idea_key": "body_pct>1.589|5", "idea": "شمعة قوية", "status": s, "ret": r}
           for s, r in [("loss", -6.46), ("loss", -3.4), ("win", 1.24), ("loss", -1.56)]]
    team.learn_live(st, pos, "2026-12-22", "2026-12-22T00:00:00+00:00")
    back = [p for p in st["pipeline"] if p["key"] == "body_pct>1.589|5"]
    assert back and back[0]["live"]["n"] == 4 and back[0]["live"]["avg"] < 0 and back[0].get("restored")

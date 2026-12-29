"""2.79.0: the tracker says how old a pick is and what past picks showed at that age, so a new one is not read as a failed one."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine import think

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "docs/index.html").read_text(encoding="utf-8")


def test_a_flat_market_is_red_by_the_cost_alone():
    idx = pd.bdate_range("2020-01-01", periods=400)
    c = pd.DataFrame({f"S{k}.CA": 10.0 for k in range(5)}, index=idx)
    P = {"high": c, "low": c, "close": c, "volume": c * 0 + 1e6}
    a = think.ages(P, (np.zeros(400, int),), np.arange(30, 380))
    cost = float(think.referee.cost_pct(10.0 * 1e6))
    assert a["n"] == 350 and len(a["net"]) == len(a["red"]) == think.HMAX + 1
    assert set(a["red"]) == {100} and all(abs(x + cost) < 0.06 for x in a["net"])
    assert think.ages(P, (np.full(400, -1),), np.arange(30, 380)) is None


def test_the_shipped_curve():
    a = json.loads((ROOT / "docs/myfield_lab.json").read_text(encoding="utf-8"))["age"]["sealed"]
    assert a["n"] >= 500 and a["net"][0] < 0 and a["red"][0] > 80 and a["red"][0] > a["red"][5] > 30


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_the_page_says_the_age():
    i = PAGE.index("const MFACT=")
    src = PAGE[i:PAGE.index("function mfSum(", i)]
    js = ("const L=x=>String(x),sgp=(v,d)=>(v>0?'+':'')+v.toFixed(d)+'%',symB=s=>s,mfStatus=()=>'',liveF=()=>null,liveDay=()=>'',liveAct=()=>'';let MF={lab:{age:{sealed:{net:[-1.4,-0.9,...Array(13).fill(0.5),3.2],red:[92,72,...Array(14).fill(50)]}}}};"
          + src + """;const T=f=>mfTrack({s:'A',f},1);const o=[T({act:'hold',held:1,net:-1.5,mk:.6}),T({act:'sell',held:19,net:5,mk:1}),T({act:'done',held:7,net:2.9,mk:1.9}),T({act:'wait'}),mfAgeNote()];
MF={lab:{}};o.push(T({act:'hold',held:0,net:-1,mk:0}),mfAgeNote());console.log(JSON.stringify(o))""")
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    assert "الجلسة 2" in o[0] and "العادي -0.9%" in o[0] and "الجلسة 20" in o[1] and "العادي" not in o[1]      # 2.83.0: kept up to 40 sessions, and the usual is only known to 15
    assert "mfge" not in o[2] and "mfge" not in o[3] and "72 من 100" in o[4] and "مش ضمان" in o[4]
    assert "الجلسة 1" in o[5] and "العادي" not in o[5] and o[6] == "" and not re.search(r"undefined|NaN", r.stdout)

"""2.32.0: taps don't force a full layout first; pinned forecasts are settled from the server's closing prices."""
import json
import pathlib
import re
import shutil
import subprocess

HTML = (pathlib.Path(__file__).resolve().parents[1] / "docs" / "index.html").read_text(encoding="utf-8")


def test_touchstart_reads_no_styles():
    ts = re.search(r"document\.addEventListener\('touchstart',e=>\{const t=e\.touches\[0\];tgt=e\.target;.*?\{passive:true\}\);", HTML, re.S)
    assert ts and "skip(" not in ts.group(0) and "getComputedStyle" not in ts.group(0)
    assert "animation-play-state:paused" in HTML and "content-visibility:auto" in HTML


def _fn(name):
    i = HTML.index("function " + name + "(")
    ends = [k for k in (HTML.find("\nfunction ", i + 10), HTML.find("\n/*", i + 10), HTML.find("\ndocument.add", i + 10)) if k > 0]
    return HTML[i:min(ends)]


def test_tracking_settles_after_five_sessions(tmp_path):
    if not shutil.which("node"):
        return
    js = "const isTD=ds=>{const w=new Date(ds+'T12:00:00Z').getUTCDay();return w!==5&&w!==6};const ST={};" \
         "const store={get:(k,d)=>k in ST?ST[k]:d,set:(k,v)=>{ST[k]=v}};let STK=null,TRKC=null;\n"
    js += "\n".join(_fn(n) for n in ("fcTrk", "fcTrkSave", "tdAdd", "tdSince", "fcTrkUpdate", "trkWhere"))
    js += """
fcTrkSave([{s:'A.CA',d:'2026-12-21',px:10,h5:{lo:-4,hi:7,avg:2},h1:{lo:-2,hi:2,avg:0.3},cl:{}}]);
const o={};o.d5=tdAdd('2026-12-21',5);o.k=tdSince('2026-12-21','2026-12-28');
STK={stocks:{'A.CA':{d:'2026-12-22',c:10.3,ch1:3,ch5:1}}};o.a=fcTrkUpdate()[0];
STK={stocks:{'A.CA':{d:'2026-12-28',c:10.5,ch1:1,ch5:2}}};o.b=fcTrkUpdate()[0];o.w=trkWhere(o.b.h5,o.b.r5.m);
console.log(JSON.stringify(o));"""
    f = tmp_path / "t.js"
    f.write_text(js, encoding="utf-8")
    o = json.loads(subprocess.run(["node", str(f)], capture_output=True, text=True, check=True).stdout)
    assert o["d5"] == "2026-12-28" and o["k"] == 5          # Friday and Saturday are not sessions
    assert o["a"]["r1"]["m"] == 3 and "r5" not in o["a"]
    assert o["b"]["r5"]["m"] == 5 and not o["b"]["r5"]["late"] and o["w"] == "in"


def test_queue_keeps_one_proposal_per_check():
    from engine import designer as d
    st = {"design": {"proposals": [{"id": f"d:{i}", "check": "small_text", "title": "x", "status": "في طابور الكود"} for i in range(5)],
                     "ideas": [], "v": 0, "changes": [], "held": [], "library": []}}
    D = d.D(st)
    a = {"checks": [{"key": "small_text", "ok": False, "ar": "x", "fix": None}]}
    d.propose(st, a, "2026-12-21", "2026-12-21T20:00:00+00:00")
    q = [p for p in D["proposals"] if p["status"] == "في طابور الكود"]
    assert len(q) == 1 and len(D["proposals"]) == 5


def test_blend_ranks_by_night():
    import numpy as np
    import pandas as pd
    from engine import forecast
    d = pd.Index(["a", "a", "a", "b", "b", "b"])
    b = forecast.blend_scores([3, 2, 1, 1, 2, 3], [1, 2, 3, np.nan, np.nan, 9], d, 0.5)
    # each night ranks on its own; a missing next-day score sits in the middle
    assert list(np.round(b, 3)) == [1.167, 1.0, 0.833, 0.583, 0.917, 1.5]
    assert forecast.CFG.get("blend1") == forecast.BLEND1 == 0.5


def test_type_scale_stays_within_salims_limit():
    """2.35.1: the page keeps one type scale (Salim's check, at most MAX_SIZES sizes, none under 11px)."""
    from engine import designer as d
    a = d.audit(HTML, None, [])
    c = {x["key"]: x for x in a["checks"]}
    assert c["type_scale"]["ok"], c["type_scale"]["ar"]
    assert c["small_text"]["ok"], c["small_text"]["ar"]

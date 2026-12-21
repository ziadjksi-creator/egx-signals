"""Where does opening a stock's sheet spend its time? Phone-sized Chromium, CPU slowed 6x: open 12 stocks' sheets and
time each building block of the sheet (each page function wrapped), plus the whole open-and-draw."""
import functools
import json
import os
import subprocess
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "lab_out")
os.makedirs(OUT, exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "playwright"], check=True)
subprocess.run([sys.executable, "-m", "playwright", "install", "--with-deps", "chromium"], check=True)
from playwright.sync_api import sync_playwright  # noqa: E402

h = functools.partial(SimpleHTTPRequestHandler, directory=os.path.join(ROOT, "docs"))
srv = ThreadingHTTPServer(("127.0.0.1", 8765), h)
threading.Thread(target=srv.serve_forever, daemon=True).start()
FN = ["stockSum", "fcStockBlock", "gaugeSvg", "ratingNote", "snowSvg", "ladder", "alertBox", "stockNews", "wbStock", "avgCalc",
      "sheetNav", "bindAlertBox", "allCards", "fcTruth", "fcBar", "arName", "egxDisc", "decorate", "dzDecorate"]
res = {}
with sync_playwright() as p:
    b = p.chromium.launch()
    ctx = b.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, locale="ar-EG", has_touch=True, is_mobile=True)
    pg = ctx.new_page()
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)[:200]))
    pg.add_init_script("try{localStorage.setItem('tour_done','1');localStorage.setItem('intro_done','1');localStorage.setItem('onb','1');localStorage.setItem('onb2','1')}catch(e){}")
    cdp = ctx.new_cdp_session(pg)
    cdp.send("Emulation.setCPUThrottlingRate", {"rate": 6})
    pg.goto("http://127.0.0.1:8765/index.html", wait_until="networkidle", timeout=120000)
    pg.wait_for_timeout(5000)
    pg.evaluate("""fns=>{window.__T={};fns.forEach(n=>{const f=window[n];if(typeof f!=='function')return;window[n]=function(){const t=performance.now();
      try{return f.apply(this,arguments)}finally{const d=performance.now()-t;(__T[n]=__T[n]||[0,0]);__T[n][0]+=d;__T[n][1]++}}})}""", FN)
    syms = pg.evaluate("Object.keys(STK.stocks).slice(0,12)")
    tot = []
    for s in syms:
        t = pg.evaluate("""s=>new Promise(r=>{const t=performance.now();openStock(s);requestAnimationFrame(()=>setTimeout(()=>r(performance.now()-t),0))})""", s)
        tot.append(round(t))
        pg.evaluate("closeSheet()")
        pg.wait_for_timeout(300)
    res["open_ms"] = tot
    res["parts_ms_total"] = pg.evaluate("Object.fromEntries(Object.entries(__T).map(([k,v])=>[k,[Math.round(v[0]),v[1]]]).sort((a,b)=>b[1][0]-a[1][0]))")
    res["errors"] = errs[:10]
    b.close()
srv.shutdown()
with open(os.path.join(OUT, "sheet_prof.json"), "w") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False))

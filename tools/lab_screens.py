"""Phone screenshots (390x844, 2x) of every view of docs/index.html as this branch has it, served locally with the
branch's own data files. Also records page errors and a few layout checks (horizontal overflow, tiny tap targets)."""
import json
import os
import subprocess
import sys
import threading
import functools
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
VIEWS = os.environ.get("VIEWS", "").split(",") if os.environ.get("VIEWS") else None
res = {}
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=2, locale="ar-EG")
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)[:300]))
    pg.on("console", lambda m: errs.append("console: " + m.text[:300]) if m.type == "error" else None)
    pg.add_init_script("try{localStorage.setItem('tour_done','1');localStorage.setItem('intro_done','1');localStorage.setItem('onb','1');localStorage.setItem('onb2','1')}catch(e){}")
    pg.goto("http://127.0.0.1:8765/index.html", wait_until="networkidle")
    pg.wait_for_timeout(2500)
    views = VIEWS or (pg.evaluate("typeof VORD!=='undefined'?VORD:['dash']") + ['sheet', 'recov', 'trk'])
    for v in views:
        try:
            if v == "recov":   # my trades with one open loser and one closed at a loss: the recovery card
                pg.evaluate("""()=>{try{closeSheet()}catch(e){}const L=fcList(),a=L[L.length-1],b=L[L.length-2],t=new Date().toISOString().slice(0,10);
                  store.set('fills',JSON.stringify([{id:'t1',sym:a.s.replace('.CA',''),buy:+(a.px*1.12).toFixed(2),q:100,date:t},
                    {id:'t2',sym:b.s.replace('.CA',''),buy:+(b.px*1.08).toFixed(2),q:100,date:t,sell:b.px,sold:t}]));go('mine')}""")
            elif v == "trk":   # 2.31.0: three pinned forecasts, one of them already 5 sessions old
                pg.evaluate("""()=>{try{closeSheet()}catch(e){}const L=fcList(),k=v=>({lo:v.lo,hi:v.hi,avg:v.avg,up:v.up});
                  const a=L.slice(0,3).map((x,i)=>({s:x.s,d:i?FC.tonight.date:'2026-12-10',px:i?x.px:+(x.px*0.97).toFixed(3),rank:x.rank,n:L.length,h1:k(x.h1),h5:k(x.h5),cl:{}}));
                  store.set('fc_track',JSON.stringify(a));go('dash',{vt:1});go('mine',{vt:1});const e=document.getElementById('fctrk');if(e)e.scrollIntoView()}""")
            elif v == "sheet":   # a stock's sheet, opened on the first forecast stock (or any stock)
                pg.evaluate("()=>{const x=(typeof fcList==='function'&&fcList()[0])||null;openStock(x?x.s:Object.keys(STK.stocks)[0])}")
            else:
                pg.evaluate("()=>{try{closeSheet()}catch(e){}}")
                pg.evaluate("v=>go(v)", v)
        except Exception as e:  # noqa: BLE001
            errs.append(f"go({v}): {e}"[:200])
        pg.wait_for_timeout(1500)
        pg.screenshot(path=os.path.join(OUT, f"{v}.png"))
        pg.screenshot(path=os.path.join(OUT, f"{v}_full.png"), full_page=True)
        res[v] = pg.evaluate("""()=>{const W=document.documentElement.clientWidth;const over=[...document.querySelectorAll('.view.on *')]
          .filter(e=>{const r=e.getBoundingClientRect();return r.width>0&&r.right>W+2}).slice(0,5).map(e=>e.tagName+'.'+e.className);
          const small=[...document.querySelectorAll('.view.on button, .view.on a')].filter(e=>{const r=e.getBoundingClientRect();return r.width>0&&(r.height<32||r.width<32)}).length;
          return {overflow:over,small_taps:small,h:document.documentElement.scrollHeight}}""")
    res["_errors"] = errs[:30]
    b.close()
srv.shutdown()
with open(os.path.join(OUT, "screens.json"), "w") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False)[:3000])

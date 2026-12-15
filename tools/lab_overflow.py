"""Find what sticks out sideways on narrow phones. Opens docs/index.html at 320 and 390 wide in headless Chromium,
visits each view, waits for animations to end, and lists every element whose box goes past the screen edge, with the
chain of parents and their widths, so a real overflow can be told apart from a scroller that is meant to slide."""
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


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


srv = ThreadingHTTPServer(("127.0.0.1", 8767), functools.partial(Quiet, directory=os.path.join(ROOT, "docs")))
threading.Thread(target=srv.serve_forever, daemon=True).start()
URL = "http://127.0.0.1:8767/index.html"
SEEN = "try{['tour_done','intro_done','onb','onb2'].forEach(k=>localStorage.setItem(k,'1'))}catch(e){}"
PROBE = """()=>{const W=document.documentElement.clientWidth,sv=document.scrollingElement.scrollWidth;
 const d=e=>e.tagName+(e.id?'#'+e.id:'')+'.'+(e.className||'').toString().trim().split(/\\s+/).slice(0,2).join('.');
 const scroller=e=>{for(let p=e.parentElement;p;p=p.parentElement){const o=getComputedStyle(p).overflowX;if(o==='auto'||o==='scroll')return d(p);if(o==='hidden'||o==='clip'){const r=p.getBoundingClientRect();if(r.right<=W+2&&r.left>=-2)return 'clip:'+d(p)}}return ''};
 const out=[];for(const e of document.querySelectorAll('.view.on *')){const r=e.getBoundingClientRect();if(!(r.width>0&&r.height>0))continue;
  if(r.right>W+2||r.left<-2){const sc=scroller(e);const ch=[];let p=e;for(let i=0;i<6&&p;i++,p=p.parentElement){const q=p.getBoundingClientRect();ch.push(d(p)+' '+Math.round(q.left)+'..'+Math.round(q.right)+' tf='+getComputedStyle(p).transform.slice(0,24))}
   out.push({el:d(e),l:Math.round(r.left),r:Math.round(r.right),inside:sc,chain:ch})}}
 return {W,scrollW:sv,n:out.length,real:out.filter(o=>!o.inside).slice(0,12),scrolled:out.filter(o=>o.inside).length}}"""
res = {}
with sync_playwright() as pw:
    b = pw.chromium.launch()
    for w in (320, 390):
        ctx = b.new_context(viewport={"width": w, "height": 844}, reduced_motion="reduce")
        ctx.add_init_script(SEEN)
        pg = ctx.new_page()
        pg.goto(URL, wait_until="domcontentloaded")
        pg.wait_for_function("()=>{const d=document.getElementById('dash');return d&&d.innerText.length>300}", timeout=60000)
        pg.wait_for_timeout(1500)
        for v in ("today", "fc", "mine", "ops", "home", "mkt", "trust", "next", "cast", "more"):
            pg.evaluate(f"()=>{{location.hash='#{v}'}}")
            pg.wait_for_timeout(2500)
            res[f"{w}:{v}"] = pg.evaluate(PROBE)
            print(w, v, res[f"{w}:{v}"]["n"], len(res[f"{w}:{v}"]["real"]), flush=True)
        ctx.close()
    b.close()
json.dump(res, open(os.path.join(OUT, "overflow.json"), "w"), ensure_ascii=False, indent=1)

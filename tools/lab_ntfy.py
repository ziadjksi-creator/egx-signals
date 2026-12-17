"""Probe why the app's 'send to Salim' button fails: read the team inbox topic (read only) and
try a browser-like POST to a throwaway test topic, printing status and CORS headers."""
import json, os, time, urllib.request, urllib.error
T = "egx-shady-teach-7f3a91c2"
def req(url, data=None, headers=None, method=None):
    r = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(r, timeout=30) as f:
            return f.status, dict(f.headers), f.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read().decode("utf-8", "replace")
out = []
s, h, b = req(f"https://ntfy.sh/{T}/json?poll=1&since=72h")
out.append(f"GET poll status {s}")
for line in b.splitlines()[-40:]:
    try:
        m = json.loads(line); out.append(f"  {time.strftime('%Y-%m-%d %H:%M', time.gmtime(m.get('time',0)))} {m.get('event')} {m.get('message','')[:120]}")
    except Exception:
        out.append("  raw " + line[:200])
test = "egx-probe-" + str(int(time.time()))
hdr = {"Origin": "https://ziadjksi-creator.github.io", "Content-Type": "text/plain;charset=UTF-8"}
s, h, b = req(f"https://ntfy.sh/{test}", data="[سليم @x] موافق".encode(), headers=hdr, method="POST")
out.append(f"POST test status {s} acao={h.get('Access-Control-Allow-Origin')} body={b[:300]}")
s, h, b = req(f"https://ntfy.sh/{test}", headers={**hdr, "Access-Control-Request-Method": "POST"}, method="OPTIONS")
out.append(f"OPTIONS status {s} {({k:v for k,v in h.items() if k.lower().startswith('access-control')})}")
os.makedirs("lab_out", exist_ok=True)
open("lab_out/ntfy.txt", "w").write("\n".join(out)); print("\n".join(out))

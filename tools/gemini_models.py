"""Which Google models does our key really reach? Lists the models (names only) and sends each Gemma candidate a
one-line test, so Shady's second brain is wired to a model that answers, not to a name from a web page.

Writes docs/gemini_models.json. The key is read from GEMINI_API_KEY, sent only in the request header to Google,
and never printed or written anywhere.
"""
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "gemini_models.json")
BASE = "https://generativelanguage.googleapis.com/v1beta/"


def _req(url, key, body=None, timeout=60):
    hdr = {"x-goog-api-key": key, "Content-Type": "application/json"}
    data = json.dumps(body).encode() if body is not None else None
    return json.load(urllib.request.urlopen(urllib.request.Request(url, data=data, headers=hdr), timeout=timeout))


def _err(e):
    if isinstance(e, urllib.error.HTTPError):
        txt = e.read().decode("utf-8", "replace")
        m = re.search(r'"message":\s*"([^"]{0,160})', txt)
        return f"{e.code} {m.group(1) if m else ''}".strip()
    return f"{type(e).__name__}: {str(e)[:120]}"


def main():
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    out = {"generated": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), "key_present": bool(key), "models": [], "tests": {}}
    if not key:
        json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1)
        print("no key")
        return
    names, token = [], None
    try:
        for _ in range(10):
            r = _req(BASE + "models?pageSize=1000" + (f"&pageToken={token}" if token else ""), key)
            for m in r.get("models", []):
                if "generateContent" in m.get("supportedGenerationMethods", []):
                    names.append(m["name"].split("/", 1)[-1])
            token = r.get("nextPageToken")
            if not token:
                break
    except Exception as e:  # noqa: BLE001
        out["list_error"] = _err(e)
    out["models"] = sorted(n for n in names if n.startswith(("gemma", "gemini")))
    gemma = [n for n in out["models"] if n.startswith("gemma") and n.endswith("-it")]
    # newest family first, then bigger
    gemma.sort(key=lambda n: (-int((re.search(r"gemma-(\d+)", n) or [0, 0])[1]), n))
    want = list(dict.fromkeys(["gemma-4-31b-it", "gemma-4-26b-a4b-it"] + gemma))[:6]
    q = 'رد بـ JSON بس: {"ok": true, "word": "كلمة عربي واحدة معناها نجاح"}'
    for m in want:
        t0 = time.time()
        try:
            r = _req(BASE + f"models/{m}:generateContent", key,
                     {"contents": [{"parts": [{"text": q}]}], "generationConfig": {"temperature": 0.1}}, timeout=90)
            parts = r["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            out["tests"][m] = {"ok": True, "seconds": round(time.time() - t0, 1), "reply": text.strip()[:80],
                               "thought_parts": sum(1 for p in parts if p.get("thought"))}
        except Exception as e:  # noqa: BLE001
            out["tests"][m] = {"ok": False, "error": _err(e)}
    json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1)[:3000])


if __name__ == "__main__":
    sys.exit(main())

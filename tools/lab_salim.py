"""Can the runner open سليم's official design pages (engine/designer.py OFFICIAL)? Status and text length of each."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import designer, shady_mind  # noqa: E402

out = {}
for k, urls in designer.OFFICIAL.items():
    for u in urls:
        try:
            t = designer._page_text(shady_mind._get(u, timeout=25).decode("utf-8", "ignore"))
            out[u] = {"key": k, "chars": len(t), "head": t[:160]}
        except Exception as e:  # noqa: BLE001
            out[u] = {"key": k, "error": str(e)[:120]}
        print(k, u, out[u].get("chars"), out[u].get("error"), flush=True)
os.makedirs("lab_out", exist_ok=True)
json.dump(out, open("lab_out/salim_pages.json", "w"), ensure_ascii=False, indent=1)

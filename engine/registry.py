"""The system's own record of what it is and what changed: docs/registry.json.

Built from the code itself on every signals run, so it can never say something the repo does not contain:
the version, the change log (from the page), every engine module with its one-line purpose, every workflow,
and the abilities that unlock with the employee's levels. The page shows it (what is new, what is healthy);
Shady and Shadia read `brief()` so they know the newest abilities and changes without anyone telling them.
"""
import ast
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CH = re.compile(r'\[\s*"(\d+\.\d+\.\d+)"\s*,\s*"((?:[^"\\]|\\.)*)"\s*\]')


def _read(rel):
    try:
        with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
            return f.read()
    except OSError:
        return ""


def changelog(limit=40):
    """[(version, text)] newest first, as written in the page's CHANGES list."""
    src = _read("docs/index.html")
    i = src.find("const CHANGES=")
    if i < 0:
        return []
    j = src.find("];\n", i)
    block = src[i:j if j > 0 else i + 60000]
    out = []
    for v, t in _CH.findall(block):
        try:
            t = json.loads('"' + t + '"')
        except ValueError:
            pass
        out.append({"v": v, "text": t})
    return out[:limit]


def modules():
    out = []
    for p in sorted(glob.glob(os.path.join(ROOT, "engine", "*.py"))):
        name = os.path.basename(p)[:-3]
        if name.startswith("_"):
            continue
        try:
            doc = ast.get_docstring(ast.parse(open(p, encoding="utf-8").read())) or ""
        except (SyntaxError, OSError):
            doc = ""
        out.append({"name": name, "about": doc.strip().split("\n")[0][:140]})
    return out


def workflows():
    out = []
    for p in sorted(glob.glob(os.path.join(ROOT, ".github", "workflows", "*.yml"))):
        m = re.search(r"^name:\s*(.+)$", open(p, encoding="utf-8").read(), re.M)
        out.append({"file": os.path.basename(p), "name": (m.group(1).strip() if m else "")})
    return out


def build(now_iso, version):
    ch = changelog()
    return {"version": version, "built_at": now_iso, "changelog": ch, "modules": modules(), "workflows": workflows(),
            "counts": {"modules": len(modules()), "workflows": len(workflows()), "releases": len(ch)}}


def brief(n=3):
    """Two lines for the employees' prompts: the version and the newest changes, straight from the repo."""
    try:
        ch = changelog(n)
        if not ch:
            return ""
        return "آخر تحديثات النظام اللي شغال بيك (من الكود نفسه): " + " | ".join(f"{c['v']}: {c['text'][:110]}" for c in ch)
    except Exception:  # noqa: BLE001
        return ""

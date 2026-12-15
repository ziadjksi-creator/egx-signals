"""The names the page's stock search knows: the checked Arabic list (ar_names.json, also used for news) plus
page-only search names (ar_search_extra.json). Written to docs/names.json so typing a company's Arabic name,
part of it, or its Thndr name finds the ticker."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def build():
    with open(os.path.join(HERE, "ar_names.json"), encoding="utf-8") as f:
        ar = json.load(f)
    with open(os.path.join(HERE, "ar_search_extra.json"), encoding="utf-8") as f:
        ex = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    out = {}
    for d in (ar, ex):
        for s, names in d.items():
            cur = out.setdefault(s, [])
            for n in names:
                if n and n not in cur:
                    cur.append(n)
    return dict(sorted(out.items()))


def write(out_dir):
    with open(os.path.join(out_dir, "names.json"), "w", encoding="utf-8") as f:
        json.dump(build(), f, ensure_ascii=False, separators=(",", ":"))


if __name__ == "__main__":
    write(os.path.join(os.path.dirname(HERE), "docs"))

import json
import os

from engine import names_page

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_page_names_match_the_lists():
    with open(os.path.join(ROOT, "docs", "names.json"), encoding="utf-8") as f:
        assert json.load(f) == names_page.build()


def test_every_checked_arabic_name_is_searchable():
    b = names_page.build()
    with open(os.path.join(ROOT, "engine", "ar_names.json"), encoding="utf-8") as f:
        for s, names in json.load(f).items():
            assert set(names) <= set(b[s])

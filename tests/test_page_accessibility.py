import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HTML = open(os.path.join(ROOT, "docs", "index.html"), encoding="utf-8").read()


def _controls():
    for m in re.finditer(r"<(input|select|textarea)\b([^>]*)>", HTML):
        attrs = m.group(2)
        if re.search(r'type="(hidden|checkbox|radio|button|submit)"', attrs):
            continue
        yield m.group(1), attrs


def test_every_form_control_has_an_accessible_name():
    labelled_ids = set(re.findall(r'<label[^>]*\bfor="([^"]+)"', HTML))
    bad = []
    for tag, attrs in _controls():
        ident = re.search(r'\bid="([^"]+)"', attrs)
        if "aria-label" in attrs or "placeholder=" in attrs or (ident and ident.group(1) in labelled_ids):
            continue
        bad.append(f"<{tag} {attrs.strip()[:70]}>")
    assert not bad, bad


def test_page_declares_language_direction_and_viewport():
    assert re.search(r'<html lang="ar" dir="rtl"[ >]', HTML) and 'name="viewport"' in HTML and "<h1" in HTML


def test_vibrate_waits_for_a_user_gesture():
    assert "userActivation" in HTML.split("function buzz()")[1][:200]

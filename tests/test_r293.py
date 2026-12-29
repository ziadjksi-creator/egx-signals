"""2.93.0: the new look is one layer that can be switched off, and every part of it respects reduced motion."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")


def test_new_look_is_a_switchable_layer():
    assert '<html lang="ar" dir="rtl" class="ds3">' in S
    assert "localStorage.getItem('ds_old')==='1')document.documentElement.classList.remove('ds3')" in S
    assert "data-ds=\"new\"" in S and "store.set('ds_old'" in S


def test_tokens_have_hex_fallbacks_and_oklch():
    css = S[S.index("2.93.0 الشكل الجديد"):]
    assert "@supports (color:oklch(0 0 0))" in css and ".ds3{--bg:#001213" in css


def test_motion_stops_for_reduced_motion_and_weak_phones():
    css = S[S.index("2.93.0 الشكل الجديد"):]
    assert "@media(prefers-reduced-motion:reduce){.ds3::before{animation:none}}" in css
    assert ".ds3.lowfx::before{animation:none}" in css
    assert "backdrop-filter" not in css[:css.index("</style>")]      # no blur on anything that scrolls


def test_components_exist():
    for k in ("function dsSplit(", "function dsSlide(", "className='fabm'", "#rf.spin::after", ".ds3 .sheet.on{transform:translateY(var(--sy,0px))}",
              "[role=tablist]:not(nav)", "data:image/svg+xml"):
        assert k in S, k
    # the old look keeps the old swipe to close
    assert re.search(r"if\(!dsOn\(\)\)\{if\(dy>80\)\{closeSheet\(\)", S)


def test_closed_fab_menu_takes_no_taps_and_old_look_hides_new_parts():
    """2.93.2: the closed menu was invisible but still sat over the list; with the old look the new parts stay hidden."""
    assert ".ds3 .fabm{visibility:hidden;" in S and ".ds3 .fabm.on{visibility:visible;" in S
    assert "html:not(.ds3) .fabm,html:not(.ds3) .fabbg" in S
    assert "html:not(.ds3) .bgrp{" in S

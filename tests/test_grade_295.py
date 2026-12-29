"""2.95.0: the film grade moves hue only. Text stays readable on every surface and profit and loss keep their colours."""
import re
from pathlib import Path

S = (Path(__file__).resolve().parents[1] / "docs/index.html").read_text(encoding="utf-8")


def _lum(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    c = [x / 12.92 if x <= .03928 else ((x + .055) / 1.055) ** 2.4 for x in c]
    return .2126 * c[0] + .7152 * c[1] + .0722 * c[2]


def _cr(a, b):
    a, b = sorted((_lum(a), _lum(b)), reverse=True)
    return (a + .05) / (b + .05)


def test_every_grade_is_readable_and_leaves_profit_and_loss_alone():
    base = dict(re.findall(r"--(\w+):(#[0-9a-f]{6})", S[S.index(".ds3{--bg:#001213"):][:420]))
    for g in ("film", "gold", "night"):
        rule = re.search(r"\.ds3\[data-grade=%s\]\{([^}]*)\}" % g, S).group(1)
        assert "--g:" not in rule and "--r:" not in rule and "--y:" not in rule
        t = {**base, **dict(re.findall(r"--(\w+):(#[0-9a-f]{6})", rule))}
        for s in ("bg", "s1", "s2", "s3"):
            assert _cr(t["tx"], t[s]) >= 10 and _cr(t["m"], t[s]) >= 6, (g, s)
            assert _cr(t["g"], t[s]) >= 4.5 and _cr(t["r"], t[s]) >= 4.5, (g, s)


def test_it_is_one_still_layer_and_a_choice():
    i = S.index("2.95.0 تلوين سينمائي")
    css = S[i:S.index("</style>", i)]
    assert not re.search(r"(?<!no )filter:|mix-blend-mode:|animation:", css) and "pointer-events:none" in css
    assert all(f"['{k}'," in S for k in ("film", "gold", "night", "none")) and "store.set('grade',k)" in S

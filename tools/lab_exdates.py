"""2.68.0: are Yahoo's EGX ex-dividend dates right? On a true ex-date the price falls by about the dividend against the market."""
import json

import lab_dividends as L
import lab_newdata as ld
from lab_common import frames, save
from engine import corp, nextday

if __name__ == "__main__":
    fr, _ = frames(fresh=False)
    fr = {s: corp.adjust(f[~f.index.duplicated()])[0] for s, f in fr.items()}
    ld.WORLD, ld.GDR = {}, ()
    _, _, div = ld.fetch(sorted(fr))
    C = nextday._panel(fr, "close")
    out = {"all": L.exdays(C, div)}
    for y in (2017, 2020, 2023, 2025):
        out[f"from {y}"] = L.exdays(C, {s: v[(v.index.year >= y) & (v.index.year < y + 3)] for s, v in div.items()})
    out["paid"], out["stocks"] = L.factors(C, div)[1], len(div)
    print("EXDATES", json.dumps(out))
    save("exdates.json", out)

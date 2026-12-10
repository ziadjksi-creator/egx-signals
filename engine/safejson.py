"""JSON that a browser can always read.

Python's json writes NaN and Infinity as bare tokens, which are not JSON: one of them anywhere in signals.json
makes JSON.parse fail on the phone and the whole app shows no data. Every file the app reads is written
through dump() here, which turns any non-finite number into null and refuses to write anything else invalid.
"""
import json
import math

import numpy as np


def finite(o):
    """The same structure with every NaN / Infinity replaced by None and numpy scalars made plain."""
    if isinstance(o, bool) or o is None or isinstance(o, (str, int)):
        return o
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, dict):
        return {k: finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [finite(v) for v in o]
    return o


def dump(obj, f, **kw):
    kw.setdefault("ensure_ascii", False)
    json.dump(finite(obj), f, allow_nan=False, **kw)

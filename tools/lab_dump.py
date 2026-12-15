"""Copies the research price history (research cache + newest live bars + last month from Yahoo, and the EGX30
index) into one file in lab_out/, uploaded as a workflow artifact for offline studies. Public market data only."""
import pickle

from lab_common import OUT, frames
from engine import data
import os

fr, notes = frames(fresh=True)
try:
    idx = data.yahoo(data.INDEX_SYMBOL, period="max")
except Exception:  # noqa: BLE001
    idx = None
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "prices.pkl"), "wb") as f:
    pickle.dump({"frames": fr, "index": idx, "notes": notes}, f)
print(notes, len(fr), None if idx is None else len(idx))

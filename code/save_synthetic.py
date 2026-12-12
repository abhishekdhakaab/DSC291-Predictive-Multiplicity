"""Writes the synthetic dataset to data/synthetic.csv (fixed seed, so it is always identical).

The experiments build this data in memory with data.load_synthetic(); this script only
saves a copy so the data can be inspected without running anything else.
Columns: x0..x4 (features), y (label), group (A or B)."""
import os
from data import load_synthetic

ds = load_synthetic()
out = ds.X.copy()
out["y"] = ds.y
out["group"] = ds.groups["group"]
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "synthetic.csv")
out.to_csv(path, index=False, float_format="%.6f")
print("wrote", os.path.normpath(path), out.shape)

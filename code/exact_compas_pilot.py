"""COMPAS side check for the exact solver (cited in Appendix C of the paper).

Same FlipMIP as exact.py / exp_A.german_exact_check, on COMPAS split 0 (4,320 training rows),
for the first few test people. Writes results/tables/A_compas_exact.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

from data import load, make_split
from exact import flip_mip
from exp_A import fit_lr, predict

N_PEOPLE, TIME_LIMIT = 4, 60

if __name__ == "__main__":
    ds = load("compas"); split = make_split(ds, 0)
    X, y, Xt = split.Xtr, ds.y[split.tr], split.Xte
    w0 = fit_lr(X, y); p0 = predict(w0[None], Xt)[0]
    R0n = int((predict(w0[None], X)[0] != y).sum())
    rows = []
    for j in range(N_PEOPLE):
        best, lb, status = flip_mip(X, y, Xt[j], int(p0[j]), time_limit=TIME_LIMIT)
        rows.append(dict(person=j, best_errors=-1 if best is None else best, lower_bound=lb,
                         status=status, baseline_errors=R0n, n_train=len(y), time_limit=TIME_LIMIT))
        print(rows[-1], flush=True)
    out = os.path.join(os.path.dirname(__file__), "..", "results", "tables", "A_compas_exact.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)

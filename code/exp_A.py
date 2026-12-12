"""Experiment A: how much of the linear level set do cheap samplers find?

Level set as in Marx et al. (2020): training 0-1 error within eps of the baseline
h0 = L2 logistic regression (C=1) fit on the full training split, clean labels.
Ambiguity is counted on held-out test people.

Samplers (Sec. 8 of the plan):
  S2  hyperparameters : 40 logistic fits, C in logspace(-3,2,20) x {L2, L1}
  S3  bootstrap       : 60 bootstrap refits
  S4  weight walk     : random walk in weight space, accept iff train error <= R0+eps
  S5  targeted flip   : for each test person, add them with the opposite label at
                        weight w and refit; keep the model if it flips them and
                        stays within eps (a per-person search, closest to the definition)
  (A seeds sampler is omitted: logistic regression is convex, all seeds give one model.)
  NOTE: the paper numbers these four samplers S1-S4. The names S2-S5 above, and the
  S2..S5 keys in the saved files and CSV columns, are the paper's S1..S4.
Plus a small exact-solver side check on German Credit (exact.py).
"""
import os
import sys
import time
import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from data import load, make_split
from experiments import ROOT, N_SPLITS, save

EPS = (0.005, 0.01, 0.02)
FLIP_W = (2, 5, 10, 20, 50, 100, 200, 500, 1000)


def lr(C=1.0, pen="l2"):
    if pen == "l1":
        return LogisticRegression(C=C, penalty="l1", solver="liblinear", max_iter=3000)
    return LogisticRegression(C=C, max_iter=3000)


def fit_lr(X, y, C=1.0, pen="l2", w=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = lr(C, pen).fit(X, y, sample_weight=w)
    return np.append(m.coef_.ravel(), m.intercept_)


def predict(W, X):
    """W: k x (d+1) weight rows; returns k x n 0/1 predictions."""
    return ((X @ W[:, :-1].T + W[:, -1]).T > 0).astype(np.int8)


def s5_person(X, y, xj, s0, R0n, max_err):
    """Smallest flip-retraining training error found for person j (inf if no flip)."""
    Xa = np.vstack([X, xj]); ya = np.append(y, 1 - s0)
    best = np.inf
    for C in (1.0, 10.0):
        for w in FLIP_W:
            sw = np.ones(len(ya)); sw[-1] = w
            W = fit_lr(Xa, ya, C=C, w=sw)[None]
            if predict(W, xj[None])[0, 0] != s0:
                best = min(best, int((predict(W, X)[0] != y).sum()))
                break  # larger weights only cost more training error
    return best


def weight_walk(X, y, w0, max_err, rng, chains=8, steps=1500):
    """Random walk restricted to {w : errors(w) <= max_err}; returns accepted weights."""
    acc = []
    w0 = w0 / np.linalg.norm(w0)
    for c in range(chains):
        sigma = (0.02, 0.05, 0.1, 0.2)[c % 4]
        w = w0.copy()
        for _ in range(steps):
            prop = w + sigma * rng.normal(size=w.shape) / np.sqrt(len(w))
            prop /= np.linalg.norm(prop)
            if (predict(prop[None], X)[0] != y).sum() <= max_err:
                w = prop
                acc.append(w.copy())
    return np.array(acc) if acc else w0[None]


def run(nm, s, n_people=None):
    ds = load(nm); split = make_split(ds, s)
    X, y, Xt = split.Xtr, ds.y[split.tr], split.Xte
    w0 = fit_lr(X, y)
    p0_tr = predict(w0[None], X)[0]; p0_te = predict(w0[None], Xt)[0]
    R0n = int((p0_tr != y).sum()); n = len(y)
    rng = np.random.default_rng(s)
    out = dict(R0=R0n / n, n=n, p0_te=p0_te, te=split.te)
    t0 = time.time(); log = lambda msg: print(f"  [{nm} s{s}] {msg} {time.time()-t0:.0f}s", flush=True)
    # S2 hyperparameters
    W2 = np.array(Parallel(n_jobs=10)(delayed(fit_lr)(X, y, C, pen)
                  for pen in ("l2", "l1") for C in np.logspace(-3, 2, 20)))
    log("S2 done")
    # S3 bootstrap
    boots = [rng.integers(0, n, n) for _ in range(60)]
    W3 = np.array(Parallel(n_jobs=10)(delayed(fit_lr)(X[b], y[b]) for b in boots))
    for nm_, W in (("S2", W2), ("S3", W3)):
        out[f"{nm_}_errtr"] = (predict(W, X) != y).sum(1)
        out[f"{nm_}_predte"] = predict(W, Xt)
    log("S3 done")
    # S4 weight walk, one walk per eps (the constraint changes)
    for e in EPS:
        W4 = weight_walk(X, y, w0, R0n + int(np.floor(e * n)), rng)
        out[f"S4_{e}_flip"] = (predict(W4, Xt) != p0_te).any(0)
        out[f"S4_{e}_naccept"] = len(W4)
    log("S4 done")
    # S5 targeted flip retraining, every test person (or a random sample for Adult)
    people = np.arange(len(Xt)) if n_people is None else np.sort(rng.choice(len(Xt), n_people, replace=False))
    best = Parallel(n_jobs=10, batch_size=8)(
        delayed(s5_person)(X, y, Xt[j], p0_te[j], R0n, None) for j in people)
    log("S5 done")
    out["S5_people"] = people
    out["S5_besterr"] = np.array(best, dtype=float)
    return out


def german_exact_check(n_people=30, time_limit=30):
    """Side check: does the exact solver find flipping linear models below the LR baseline?"""
    from exact import flip_mip
    ds = load("german"); split = make_split(ds, 0)
    X, y, Xt = split.Xtr, ds.y[split.tr], split.Xte
    w0 = fit_lr(X, y); p0 = predict(w0[None], Xt)[0]
    R0n = int((predict(w0[None], X)[0] != y).sum())
    rows = []
    for j in range(n_people):
        b, lb, st = flip_mip(X, y, Xt[j], int(p0[j]), time_limit=time_limit)
        rows.append((j, b if b is not None else -1, lb, st))
        print(f"  exact german person {j}: best {b} (baseline {R0n}) lb {lb:.0f}", flush=True)
    save(os.path.join(ROOT, "A", "german_exact.npz"), rows=np.array(rows, float), R0n=R0n, n=len(y))


if __name__ == "__main__":
    which = sys.argv[1:] or ["compas", "german", "adult", "exact"]
    for nm in which:
        if nm == "exact":
            german_exact_check(); continue
        for s in range(N_SPLITS):
            path = os.path.join(ROOT, "A", f"{nm}_s{s}.npz")
            if os.path.exists(path):
                continue
            t = time.time()
            res = run(nm, s, n_people=500 if nm == "adult" else None)
            save(path, **res)
            print(f"A {nm} s{s} {time.time()-t:.0f}s", flush=True)

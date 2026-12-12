"""Experiment G: do practical fixes reduce multiplicity, and who still bears it?

Fixes: M1 class balancing, M2 group-by-class balancing (both by sample weights),
M3 confident-learning label cleaning, M4 selective ensembles with abstention,
M5 random oversampling of the minority (noisy) class, M6 random undersampling of the
majority class, M7 no feature scaling (linear models only, since trees and boosting are
invariant to scaling), M8 ordinal category codes instead of one-hot (Adult only; COMPAS
has no categorical inputs).
Control = the Experiment B pool for the same (dataset, split, noise, class).
"""
import dataclasses
import os
import sys
import time

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import binomtest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict

from data import alt_features, load, make_split
from experiments import ROOT, N_SPLITS, noisy_labels, pool_record, save
from models import GRIDS, feats, fit_one, fit_pool

DATASETS = ("compas", "adult")
CLASSES = ("linear", "tree8", "gb")
ETAS = (0.0, 0.2)
N_ENS, ENS_SIZE = 10, 21
FIXES = ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8")


def class_weights(y):
    w = np.ones(len(y))
    for c in (0, 1):
        w[y == c] = len(y) / (2 * (y == c).sum())
    return w


def group_class_weights(y, g):
    cells = {(a, b) for a, b in zip(g, y)}
    w = np.ones(len(y))
    for a, b in cells:
        m = (g == a) & (y == b)
        w[m] = len(y) / (len(cells) * m.sum())
    return w


def resample_index(y, kind, seed):
    """Row indices for random over- or undersampling to equal class counts (by noisy label)."""
    rng = np.random.default_rng(777 + seed)
    n1 = int((y == 1).sum()); n0 = len(y) - n1
    mi, ma = (1, 0) if n1 < n0 else (0, 1)
    imin, imaj = np.where(y == mi)[0], np.where(y == ma)[0]
    if kind == "over":
        return np.concatenate([np.arange(len(y)), rng.choice(imin, len(imaj) - len(imin), replace=True)])
    return np.concatenate([imin, rng.choice(imaj, len(imin), replace=False)])


def confident_learning_mask(X, y, seed):
    """Confident-learning style flags (Northcutt et al. 2021), binary case.
    Out-of-fold probabilities; per-class threshold t_c = mean self-confidence of
    examples labelled c; an example labelled c is flagged if the other class k
    clears its threshold t_k and is more probable than c. Returns keep-mask."""
    clf = HistGradientBoostingClassifier(max_depth=3, random_state=seed)
    p1 = cross_val_predict(clf, X, y, cv=5, method="predict_proba")[:, 1]
    P = np.column_stack([1 - p1, p1])
    t = np.array([P[y == c, c].mean() for c in (0, 1)])
    other = 1 - y
    flag = (P[np.arange(len(y)), other] >= t[other]) & (P[np.arange(len(y)), other] > P[np.arange(len(y)), y])
    return ~flag


def selective_ensembles(c, split, ytr, seed):
    """N_ENS independent selective ensembles of ENS_SIZE bootstrap models each.
    Returns E x m array with 1/0 predictions and -1 for abstain (binomial test, 5%)."""
    Xtr, Xva, Xte = feats(split, c)
    jobs = [(e, k) for e in range(N_ENS) for k in range(ENS_SIZE)]
    res = Parallel(n_jobs=10)(
        delayed(fit_one)(c, GRIDS[c][0], 5000 + 100 * seed + 31 * e + k, True, Xtr, ytr, (Xva, Xte))
        for e, k in jobs)
    votes_va = np.zeros((N_ENS, Xva.shape[0])); votes_te = np.zeros((N_ENS, Xte.shape[0]))
    for (e, k), r in zip(jobs, res):
        votes_va[e] += r[0][0]; votes_te[e] += r[1][0]
    # threshold: smallest vote count v such that binomtest(v, n, .5) p < .05 (two-sided)
    v = next(v for v in range(ENS_SIZE // 2 + 1, ENS_SIZE + 1)
             if binomtest(v, ENS_SIZE, 0.5).pvalue < 0.05)
    dec = lambda V: np.where(V >= v, 1, np.where(ENS_SIZE - V >= v, 0, -1)).astype(np.int8)
    return dec(votes_va), dec(votes_te), v


def run():
    out = os.path.join(ROOT, "G")
    for nm in DATASETS:
        ds = load(nm)
        g_all = ds.groups[ds.main_group]
        for s in range(N_SPLITS):
            split = make_split(ds, s)
            for eta in ETAS:
                ytr, yva, rate = noisy_labels(ds, split, "sym", eta, s)
                gtr = g_all[split.tr]
                keep = None
                for c in CLASSES:
                    tag = f"{nm}_s{s}_sym{int(eta*100):02d}_{c}"
                    for fix in FIXES:
                        path = os.path.join(out, f"{tag}_{fix}.npz")
                        if os.path.exists(path):
                            continue
                        if (fix == "M7" and c != "linear") or (fix == "M8" and nm != "adult"):
                            continue
                        t = time.time()
                        if fix == "M4":
                            dva, dte, v = selective_ensembles(c, split, ytr, s)
                            save(path, eta=rate, dec_va=dva, dec_te=dte, vote_threshold=v)
                        elif fix in ("M5", "M6", "M7", "M8"):
                            if fix in ("M5", "M6"):
                                idx = resample_index(ytr, "over" if fix == "M5" else "under", s)
                                alt = dataclasses.replace(split, tr=split.tr[idx], Xtr=split.Xtr[idx], Itr=split.Itr[idx])
                                ytr_f = ytr[idx]
                            else:
                                Xa, Xv, Xe = alt_features(ds, split, "noscale" if fix == "M7" else "ordinal")
                                alt = dataclasses.replace(split, Xtr=Xa, Xva=Xv, Xte=Xe)
                                ytr_f = ytr
                            P = fit_pool(c, alt, ytr_f, seed=s)
                            save(path, eta=rate, **pool_record(P, ytr_f, yva, ds, alt))
                        else:
                            if fix == "M1":
                                w = class_weights(ytr)
                            elif fix == "M2":
                                w = group_class_weights(ytr, gtr)
                            else:
                                if keep is None:
                                    keep = confident_learning_mask(split.Xtr, ytr, s)
                                w = keep.astype(float)
                            P = fit_pool(c, split, ytr, seed=s, sample_weight=w)
                            extra = {"n_removed": int((~keep).sum())} if fix == "M3" else {}
                            save(path, eta=rate, **extra, **pool_record(P, ytr, yva, ds, split))
                        print(f"G {tag} {fix} {time.time()-t:.1f}s", flush=True)


if __name__ == "__main__":
    run()

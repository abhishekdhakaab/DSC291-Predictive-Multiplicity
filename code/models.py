"""Model classes, hyperparameter grids and pool construction (samplers S1-S3)."""
from __future__ import annotations

import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

N_JOBS = 10

# Each class: list of hyperparameter dicts (index 0 = default) and a factory.
GRIDS = {
    "linear":     [{"C": c} for c in (1.0, 0.01, 0.1, 10.0)],
    "linear_int": [{"C": c} for c in (1.0, 0.01, 0.1, 10.0)],
    "tree3":      [{"min_samples_leaf": m} for m in (5, 1, 20, 50)],
    "tree8":      [{"min_samples_leaf": m} for m in (5, 1, 20, 50)],
    "rf":         [{"max_features": f, "min_samples_leaf": m}
                   for f, m in (("sqrt", 1), ("sqrt", 5), (0.5, 1), (0.5, 5))],
    "gb":         [{"learning_rate": lr, "max_iter": it}
                   for lr, it in ((0.1, 100), (0.05, 200), (0.2, 50), (0.1, 200))],
}
CLASSES = list(GRIDS)
POOL_SIZE = {"linear": 60, "linear_int": 60, "tree3": 60, "tree8": 60, "rf": 25, "gb": 25}
USES_INTERACTIONS = {"linear_int"}


def make_model(cls: str, hp: dict, seed: int, depth=None):
    if cls in ("linear", "linear_int"):
        return LogisticRegression(max_iter=3000, random_state=seed, **hp)
    if cls.startswith("tree"):
        d = depth if depth is not None else int(cls[4:])
        return DecisionTreeClassifier(max_depth=d, random_state=seed, **hp)
    if cls == "rf":
        return RandomForestClassifier(n_estimators=100, max_depth=10, random_state=seed, n_jobs=1, **hp)
    if cls == "gb":
        return HistGradientBoostingClassifier(max_depth=3, max_features=0.8, early_stopping=False,
                                              random_state=seed, **hp)
    raise ValueError(cls)


def feats(split, cls):
    if cls in USES_INTERACTIONS:
        return split.Itr, split.Iva, split.Ite
    return split.Xtr, split.Xva, split.Xte


def fit_one(cls, hp, seed, boot, Xtr, ytr, eval_sets, sample_weight=None, depth=None):
    """Fit one model; return predictions/probabilities on each eval set."""
    rng = np.random.default_rng(10_000 + seed)
    idx = rng.integers(0, Xtr.shape[0], Xtr.shape[0]) if boot else np.arange(Xtr.shape[0])
    m = make_model(cls, hp, seed, depth)
    sw = None if sample_weight is None else sample_weight[idx]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        if len(np.unique(ytr[idx])) < 2:  # degenerate bootstrap
            idx = np.arange(Xtr.shape[0]); sw = sample_weight
        m.fit(Xtr[idx], ytr[idx], sample_weight=sw)
    out = []
    for Z in eval_sets:
        p = m.predict_proba(Z)[:, 1]
        out.append(((p >= 0.5).astype(np.int8), p.astype(np.float32)))
    return out


def pool_specs(cls, K, rng):
    """Mixed sampler: model 0 = default; others draw seed, hyperparameter and bootstrap."""
    specs = [(0, 0, False)]
    for k in range(1, K):
        specs.append((int(rng.integers(len(GRIDS[cls]))), k, bool(rng.random() < 0.5)))
    return specs


def fit_pool(cls, split, ytr_noisy, K=None, seed=0, specs=None, sample_weight=None,
             depth=None, n_jobs=N_JOBS):
    """Fit a pool; returns dict with train/val/test predictions and probabilities."""
    K = K or POOL_SIZE[cls]
    rng = np.random.default_rng(seed)
    specs = specs or pool_specs(cls, K, rng)
    Xtr, Xva, Xte = feats(split, cls)
    res = Parallel(n_jobs=n_jobs)(
        delayed(fit_one)(cls, GRIDS[cls][h], s, b, Xtr, ytr_noisy, (Xtr, Xva, Xte), sample_weight, depth)
        for h, s, b in specs)
    P = {}
    for j, nm in enumerate(("tr", "va", "te")):
        P[f"pred_{nm}"] = np.stack([r[j][0] for r in res])
        P[f"prob_{nm}"] = np.stack([r[j][1] for r in res])
    P["specs"] = np.array(specs, dtype=np.int32)
    return P

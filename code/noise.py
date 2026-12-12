"""Label-noise models and the three tolerance rules (Tol-O, Tol-C, Tol-S)."""
import numpy as np


def symmetric(y, eta, rng):
    flip = rng.random(len(y)) < eta
    return np.where(flip, 1 - y, y), flip


def group_dependent(y, groups, rates: dict, rng, default=0.0):
    r = np.array([rates.get(g, default) for g in groups])
    flip = rng.random(len(y)) < r
    return np.where(flip, 1 - y, y), flip


def tol_O(eps, **_):
    """Fixed tolerance in observed (noisy) training error."""
    return eps


def tol_C(eps, eta, **_):
    """Clean-equivalent: observed tolerance shrinks by (1 - 2 eta) (Lemma 1)."""
    return eps * (1 - 2 * eta)


def tol_S(R0, n, z=1.645, **_):
    """Statistical: one-sided 95% sampling error of the baseline error rate."""
    return z * np.sqrt(R0 * (1 - R0) / n)


RULES = {"O": tol_O, "C": tol_C, "S": tol_S}

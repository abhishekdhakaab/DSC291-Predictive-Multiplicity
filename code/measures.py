"""Multiplicity measures over a pool of models (Marx et al. 2020 + score-based)."""
import numpy as np


def level_set(train_err, eps):
    """Baseline h0 = argmin training error; members within eps (h0 included)."""
    h0 = int(np.argmin(train_err))
    members = np.flatnonzero(train_err <= train_err[h0] + eps + 1e-12)
    return h0, members


def person_ambiguous(preds, h0, members):
    """Per-person flag: some member disagrees with h0."""
    return (preds[members] != preds[h0]).any(axis=0)


def ambiguity(preds, h0, members):
    return person_ambiguous(preds, h0, members).mean()


def discrepancy(preds, h0, members):
    return (preds[members] != preds[h0]).mean(axis=1).max()


def matched_ambiguity(preds, h0, members, k=8, reps=50, rng=None, per_person=False):
    """Ambiguity using h0 plus k-1 random other members (averaged over reps)."""
    rng = rng or np.random.default_rng(0)
    others = members[members != h0]
    if len(others) <= k - 1:
        flags = person_ambiguous(preds, h0, np.append(others, h0)).astype(float)
        return flags if per_person else flags.mean()
    acc = np.zeros(preds.shape[1])
    for _ in range(reps):
        sub = rng.choice(others, k - 1, replace=False)
        acc += (preds[sub] != preds[h0]).any(axis=0)
    acc /= reps
    return acc if per_person else acc.mean()


def viable_range(probs, members):
    p = probs[members]
    return p.max(axis=0) - p.min(axis=0)


def churn(preds, members, max_pairs=300, rng=None):
    rng = rng or np.random.default_rng(0)
    if len(members) < 2:
        return 0.0
    pairs = [(a, b) for i, a in enumerate(members) for b in members[i + 1:]]
    if len(pairs) > max_pairs:
        pairs = [pairs[i] for i in rng.choice(len(pairs), max_pairs, replace=False)]
    return float(np.mean([(preds[a] != preds[b]).mean() for a, b in pairs]))


def err(pred, y):
    return (pred != y).mean(axis=-1)

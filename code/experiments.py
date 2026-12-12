"""Experiment runners. Each writes raw per-cell .npz files under results/raw/<exp>/.

Usage:  python experiments.py B C D E G A
Design notes (see paper Sec. 5):
  * noise is injected on the practitioner's labels (train + validation); test labels stay clean
  * every model pool stores train/val/test predictions so all tolerance rules are computed later
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

from data import load, make_split
from models import CLASSES, GRIDS, fit_pool, fit_one, feats
from noise import symmetric, group_dependent

ROOT = os.path.join(os.path.dirname(__file__), "..", "results", "raw")
N_SPLITS = 5
ETAS = (0.0, 0.1, 0.2, 0.3)
GROUP_NOISE = {"compas": ("African-American", 0.2, 0.1), "adult": ("Black", 0.2, 0.1)}


def noise_settings(ds):
    out = [(f"sym{int(e*100):02d}", "sym", e) for e in ETAS]
    if ds.name in GROUP_NOISE:
        out.append(("grp", "grp", None))
    return out


def noisy_labels(ds, split, kind, eta, seed):
    """Flip labels on train+val rows only. Returns (y_tr, y_va, mean flip rate)."""
    rng = np.random.default_rng(1000 * seed + 7)
    rows = np.concatenate([split.tr, split.va])
    y = ds.y[rows]
    if kind == "sym":
        yn, flip = symmetric(y, eta, rng)
    else:
        g, hi, lo = GROUP_NOISE[ds.name]
        grp = ds.groups[ds.main_group][rows]
        yn, flip = group_dependent(y, grp, {g: hi}, rng, default=lo)
    ntr = len(split.tr)
    return yn[:ntr], yn[ntr:], float(flip.mean())


def save(path, **kw):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **kw)


def pool_record(P, ytr_n, yva_n, ds, split):
    return dict(
        pred_va=P["pred_va"], pred_te=P["pred_te"], prob_te=P["prob_te"].astype(np.float16),
        err_tr=(P["pred_tr"] != ytr_n).mean(1), err_tr_clean=(P["pred_tr"] != ds.y[split.tr]).mean(1),
        err_va=(P["pred_va"] != yva_n).mean(1), err_va_clean=(P["pred_va"] != ds.y[split.va]).mean(1),
        err_te=(P["pred_te"] != ds.y[split.te]).mean(1), specs=P["specs"],
        pred_tr=P["pred_tr"] if len(split.tr) <= 5000 else np.zeros(0))


def split_meta(ds, split, s, out):
    p = os.path.join(out, f"{ds.name}_s{s}_meta.npz")
    if not os.path.exists(p):
        save(p, tr=split.tr, va=split.va, te=split.te)


# ---------------------------------------------------------------- B + C
def exp_B(datasets=("compas", "german", "adult", "synthetic")):
    """Noise x model class x tolerance rule (Experiments B and C)."""
    out = os.path.join(ROOT, "B")
    for nm in datasets:
        ds = load(nm)
        for s in range(N_SPLITS):
            split = make_split(ds, s)
            split_meta(ds, split, s, out)
            for tag, kind, eta in noise_settings(ds):
                ytr, yva, rate = noisy_labels(ds, split, kind, eta, s)
                for c in CLASSES:
                    path = os.path.join(out, f"{nm}_s{s}_{tag}_{c}.npz")
                    if os.path.exists(path):
                        continue
                    t = time.time()
                    P = fit_pool(c, split, ytr, seed=s)
                    save(path, eta=rate, **pool_record(P, ytr, yva, ds, split))
                    print(f"B {nm} s{s} {tag} {c} {time.time()-t:.1f}s", flush=True)


def exp_C(datasets=("compas", "adult"), depths=(2, 3, 4, 6, 8, 12, 16), etas=(0.0, 0.2)):
    """Flexibility sweep: tree depth."""
    out = os.path.join(ROOT, "C")
    for nm in datasets:
        ds = load(nm)
        for s in range(N_SPLITS):
            split = make_split(ds, s)
            for eta in etas:
                ytr, yva, rate = noisy_labels(ds, split, "sym", eta, s)
                for d in depths:
                    path = os.path.join(out, f"{nm}_s{s}_sym{int(eta*100):02d}_depth{d}.npz")
                    if os.path.exists(path):
                        continue
                    P = fit_pool("tree8", split, ytr, K=60, seed=s, depth=d)
                    save(path, eta=rate, depth=d, **pool_record(P, ytr, yva, ds, split))
                print(f"C {nm} s{s} eta={eta} done", flush=True)


# ---------------------------------------------------------------- D
def exp_D(sizes=(500, 1000, 2000, 5000, 10000, None), etas=(0.0, 0.2), classes=("linear", "tree8", "gb")):
    """Data size on Adult; None = the full training split. Val/test sets stay full."""
    out = os.path.join(ROOT, "D")
    ds = load("adult")
    for s in range(N_SPLITS):
        full = make_split(ds, s)
        for eta in etas:
            ytr_full, yva, rate = noisy_labels(ds, full, "sym", eta, s)
            for n in sizes:
                rng = np.random.default_rng(500 + s)
                sub = np.sort(rng.choice(len(full.tr), n, replace=False)) if n else np.arange(len(full.tr))
                sp_ = _subset_split(full, sub)
                for c in classes:
                    tag = n or "full"
                    path = os.path.join(out, f"adult_s{s}_sym{int(eta*100):02d}_n{tag}_{c}.npz")
                    if os.path.exists(path):
                        continue
                    P = fit_pool(c, sp_, ytr_full[sub], seed=s)
                    rec = pool_record(P, ytr_full[sub], yva, ds, _with_tr(full, full.tr[sub]))
                    save(path, eta=rate, n=len(sub), **rec)
            print(f"D s{s} eta={eta} done", flush=True)


class _S:  # lightweight split view
    pass


def _subset_split(full, sub):
    s = _S()
    s.tr = full.tr[sub]; s.va = full.va; s.te = full.te
    s.Xtr = full.Xtr[sub]; s.Xva = full.Xva; s.Xte = full.Xte
    s.Itr = full.Itr[sub]; s.Iva = full.Iva; s.Ite = full.Ite
    return s


def _with_tr(full, tr):
    s = _S(); s.tr = tr; s.va = full.va; s.te = full.te
    return s


# ---------------------------------------------------------------- E
def exp_E(nm="compas", classes=("linear", "tree8", "rf", "gb"), n_data=5, n_seed=4, etas=(0.0, 0.2)):
    """Fully crossed design: data resample x hyperparameter x seed, per class."""
    out = os.path.join(ROOT, "E")
    ds = load(nm)
    from joblib import Parallel, delayed
    for s in range(N_SPLITS):
        split = make_split(ds, s)
        for eta in etas:
            ytr, yva, rate = noisy_labels(ds, split, "sym", eta, s)
            path = os.path.join(out, f"{nm}_s{s}_sym{int(eta*100):02d}.npz")
            if os.path.exists(path):
                continue
            rec = {}
            for c in classes:
                Xtr, Xva, Xte = feats(split, c)
                jobs = []
                for d in range(n_data):
                    for h in range(len(GRIDS[c])):
                        for r in range(n_seed):
                            jobs.append((d, h, r))
                res = Parallel(n_jobs=10)(
                    delayed(_fit_resample)(c, h, r, d, s, Xtr, ytr, Xte) for d, h, r in jobs)
                prob = np.zeros((n_data, len(GRIDS[c]), n_seed, len(split.te)), np.float32)
                for (d, h, r), p in zip(jobs, res):
                    prob[d, h, r] = p
                rec[f"prob_{c}"] = prob
            save(path, eta=rate, y_te=ds.y[split.te], **rec)
            print(f"E s{s} eta={eta} done", flush=True)


def _fit_resample(c, h, r, d, s, Xtr, ytr, Xte):
    rng = np.random.default_rng(77_000 + 100 * s + d)  # data draw depends only on d
    idx = rng.integers(0, Xtr.shape[0], Xtr.shape[0])
    (_, p), = fit_one(c, GRIDS[c][h], r, False, Xtr[idx], ytr[idx], (Xte,))
    return p


if __name__ == "__main__":
    for e in sys.argv[1:]:
        t = time.time()
        globals()[f"exp_{e}"]()
        print(f"== exp {e} finished in {time.time()-t:.0f}s", flush=True)

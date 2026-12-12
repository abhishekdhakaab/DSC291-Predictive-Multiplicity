"""Dataset loaders and per-split preprocessing.

Every dataset is used in full (no subsampling). Group attributes are returned
separately and are never model inputs (except COMPAS `sex`, kept as in the
ProPublica / Marx et al. feature set; COMPAS groups are analysed by race only).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, PolynomialFeatures, StandardScaler

RAW = os.path.join(os.path.dirname(__file__), "..", "data", "raw")


@dataclass
class Dataset:
    name: str
    X: pd.DataFrame          # raw features (numeric + categorical)
    y: np.ndarray            # 0/1 labels
    num_cols: list
    cat_cols: list
    groups: dict             # attribute -> np.ndarray of group labels
    main_group: str          # attribute used for stratification / gap analysis
    gap_pair: tuple          # (disadvantaged, reference) groups for the headline gap


def load_compas() -> Dataset:
    df = pd.read_csv(os.path.join(RAW, "compas-scores-two-years.csv"))
    # ProPublica standard filters -> 6,172 people
    df = df[(df.days_b_screening_arrest <= 30) & (df.days_b_screening_arrest >= -30)
            & (df.is_recid != -1) & (df.c_charge_degree != "O") & (df.score_text != "N/A")]
    df = df.reset_index(drop=True)
    X = pd.DataFrame({
        "age": df.age, "priors_count": df.priors_count,
        "juv_fel_count": df.juv_fel_count, "juv_misd_count": df.juv_misd_count,
        "juv_other_count": df.juv_other_count,
        "felony": (df.c_charge_degree == "F").astype(int),
        "male": (df.sex == "Male").astype(int),
    })
    return Dataset("compas", X, df.two_year_recid.values.astype(int),
                   list(X.columns), [], {"race": df.race.values, "sex": df.sex.values},
                   "race", ("African-American", "Caucasian"))


GERMAN_COLS = ["status", "duration", "history", "purpose", "amount", "savings", "employment",
               "installment_rate", "personal_status", "debtors", "residence", "property", "age",
               "other_plans", "housing", "existing_credits", "job", "liable", "telephone",
               "foreign", "label"]


def load_german() -> Dataset:
    df = pd.read_csv(os.path.join(RAW, "german.data"), sep=r"\s+", header=None, names=GERMAN_COLS)
    sex = np.where(df.personal_status.isin(["A92", "A95"]), "female", "male")
    num = ["duration", "amount", "installment_rate", "residence", "age", "existing_credits", "liable"]
    cat = [c for c in GERMAN_COLS if c not in num + ["label", "personal_status"]]
    X = df[num + cat]
    y = (df.label.values == 2).astype(int)  # 1 = bad credit
    return Dataset("german", X, y, num, cat, {"sex": sex}, "sex", ("female", "male"))


ADULT_COLS = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
              "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
              "hours_per_week", "native_country", "income"]


def load_adult() -> Dataset:
    a = pd.read_csv(os.path.join(RAW, "adult.data"), header=None, names=ADULT_COLS,
                    skipinitialspace=True, na_values="?")
    b = pd.read_csv(os.path.join(RAW, "adult.test"), header=None, names=ADULT_COLS,
                    skipinitialspace=True, na_values="?", skiprows=1)
    df = pd.concat([a, b]).dropna().reset_index(drop=True)  # full: 45,222 rows
    y = df.income.str.rstrip(".").eq(">50K").astype(int).values
    num = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
    cat = ["workclass", "marital_status", "occupation", "relationship", "native_country"]
    return Dataset("adult", df[num + cat], y, num, cat,
                   {"race": df.race.values, "sex": df.sex.values}, "race", ("Black", "White"))


def load_synthetic(n=20000, d=5, bayes_sep=1.7, seed=0) -> Dataset:
    """Two Gaussian classes at +/- mu; group B (30%) has 1.5x the spread."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    g = np.where(rng.random(n) < 0.3, "B", "A")
    mu = np.zeros(d); mu[0] = bayes_sep / 2
    scale = np.where(g == "B", 1.5, 1.0)[:, None]
    X = rng.normal(size=(n, d)) * scale + np.where(y[:, None] == 1, mu, -mu)
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(d)])
    return Dataset("synthetic", X, y, list(X.columns), [], {"group": g}, "group", ("B", "A"))


LOADERS = {"compas": load_compas, "german": load_german, "adult": load_adult,
           "synthetic": load_synthetic}


def load(name: str) -> Dataset:
    return LOADERS[name]()


@dataclass
class Split:
    tr: np.ndarray; va: np.ndarray; te: np.ndarray          # row indices into the dataset
    Xtr: np.ndarray; Xva: np.ndarray; Xte: np.ndarray       # dense, standardized + one-hot
    Itr: sp.csr_matrix; Iva: sp.csr_matrix; Ite: sp.csr_matrix  # pairwise-interaction features


def make_split(ds: Dataset, seed: int) -> Split:
    """70/15/15 split stratified by label x main group; preprocessing fit on train only."""
    strat = pd.Series(ds.y).astype(str) + "_" + pd.Series(ds.groups[ds.main_group]).astype(str)
    counts = strat.value_counts()
    strat = strat.where(strat.map(counts) >= 10, "rare")  # tiny cells cannot be stratified
    idx = np.arange(len(ds.y))
    tr, rest = train_test_split(idx, test_size=0.30, random_state=seed, stratify=strat)
    va, te = train_test_split(rest, test_size=0.50, random_state=seed, stratify=strat.iloc[rest])
    parts = []
    if ds.num_cols:
        sc = StandardScaler().fit(ds.X.iloc[tr][ds.num_cols])
        parts.append(lambda r: sc.transform(ds.X.iloc[r][ds.num_cols]))
    if ds.cat_cols:
        oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(ds.X.iloc[tr][ds.cat_cols])
        parts.append(lambda r: oh.transform(ds.X.iloc[r][ds.cat_cols]))
    tf = lambda r: np.hstack([p(r) for p in parts]).astype(np.float64)
    Xtr, Xva, Xte = tf(tr), tf(va), tf(te)
    poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
    poly.fit(sp.csr_matrix(Xtr[:5]))
    I = lambda Z: poly.transform(sp.csr_matrix(Z)).tocsr()
    return Split(tr, va, te, Xtr, Xva, Xte, I(Xtr), I(Xva), I(Xte))


def alt_features(ds: Dataset, split: Split, kind: str):
    """Alternative preprocessing for the preprocessing-sensitivity fixes (Experiment G).

    'noscale': numeric columns left unscaled, categoricals one-hot.
    'ordinal': numeric columns standardized, categoricals as integer codes instead of one-hot.
    Both are fit on the training rows only, like the default pipeline."""
    tr = split.tr
    parts = []
    if ds.num_cols:
        if kind == "noscale":
            parts.append(lambda r: ds.X.iloc[r][ds.num_cols].to_numpy(float))
        else:
            sc = StandardScaler().fit(ds.X.iloc[tr][ds.num_cols])
            parts.append(lambda r: sc.transform(ds.X.iloc[r][ds.num_cols]))
    if ds.cat_cols:
        if kind == "ordinal":
            oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(ds.X.iloc[tr][ds.cat_cols])
            parts.append(lambda r: oe.transform(ds.X.iloc[r][ds.cat_cols]))
        else:
            oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(ds.X.iloc[tr][ds.cat_cols])
            parts.append(lambda r: oh.transform(ds.X.iloc[r][ds.cat_cols]))
    tf = lambda r: np.hstack([p(r) for p in parts]).astype(np.float64)
    return tf(split.tr), tf(split.va), tf(split.te)


if __name__ == "__main__":
    for nm in LOADERS:
        ds = load(nm)
        print(nm, ds.X.shape, "pos rate %.3f" % ds.y.mean(),
              {k: pd.Series(v).value_counts().to_dict() for k, v in ds.groups.items()})
        s = make_split(ds, 0)
        print("   split", len(s.tr), len(s.va), len(s.te), "dense", s.Xtr.shape, "inter", s.Itr.shape)

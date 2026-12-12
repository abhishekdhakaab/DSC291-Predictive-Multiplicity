"""Turn raw experiment outputs into tidy tables (results/tables) and figures (results/figures).

Usage: python analyze.py [B C D E F G A theory]   (default: all)
Primary outcome (fixed in advance): matched-count ambiguity (h0 + 7 random members)
on held-out test people, with the level set defined on noisy validation error, under
Tol-S and Tol-C (eps_clean = 1%).
"""
from __future__ import annotations

import glob
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from data import load, make_split
from measures import (churn, discrepancy, level_set, matched_ambiguity, person_ambiguous,
                      viable_range)
from noise import tol_C, tol_O, tol_S

HERE = os.path.dirname(__file__)
RAW = os.path.join(HERE, "..", "results", "raw")
TAB = os.path.join(HERE, "..", "results", "tables")
FIG = os.path.join(HERE, "..", "results", "figures")
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)

EPS_GRID = (0.005, 0.01, 0.02, 0.05)
CLASS_ORDER = ["linear", "linear_int", "tree3", "tree8", "rf", "gb"]
CLASS_LABEL = {"linear": "Linear", "linear_int": "Linear+int.", "tree3": "Tree d3",
               "tree8": "Tree d8", "rf": "Random forest", "gb": "Boosting"}
DS_LABEL = {"compas": "COMPAS", "german": "German Credit", "adult": "Adult", "synthetic": "Synthetic"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "figure.dpi": 150, "savefig.bbox": "tight",
                     "pdf.fonttype": 42, "ps.fonttype": 42})  # embed TrueType, not Type 3 (ICML rule)

_DS = {}


def ds_cache(nm):
    if nm not in _DS:
        _DS[nm] = load(nm)
    return _DS[nm]


def savefig(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf")); fig.savefig(os.path.join(FIG, name + ".png"))
    plt.close(fig)


# ------------------------------------------------------------------ statistics
def nb_ci(x, n_tr, n_te, alpha=0.05):
    """Mean and 95% CI with the Nadeau-Bengio corrected resampled t-test variance."""
    x = np.asarray(x, float); k = len(x)
    m = x.mean()
    if k < 2:
        return m, np.nan, np.nan
    v = (1 / k + n_te / n_tr) * x.var(ddof=1)
    h = stats.t.ppf(1 - alpha / 2, k - 1) * np.sqrt(v)
    return m, m - h, m + h


def nb_test(d, n_tr, n_te):
    d = np.asarray(d, float); k = len(d)
    v = (1 / k + n_te / n_tr) * d.var(ddof=1)
    if v == 0:
        return 0.0 if d.mean() != 0 else 1.0
    t = d.mean() / np.sqrt(v)
    return 2 * stats.t.sf(abs(t), k - 1)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (m - r) * p[i])); adj[i] = run
    return adj


SPLIT_SIZES = {"compas": (4320, 926), "german": (700, 150), "adult": (31655, 6784), "synthetic": (14000, 3000)}


# ------------------------------------------------------------------ core metrics for one pool
def rules_for(eta, n_val):
    out = [("O", e, lambda R0, e=e: tol_O(e)) for e in EPS_GRID]
    out += [("C", e, lambda R0, e=e: tol_C(e, eta)) for e in EPS_GRID]
    out += [("S", np.nan, lambda R0: tol_S(R0, n_val))]
    return out


def pool_metrics(z, eta, groups_te, gap_pair, defn="val", rng_seed=0, keep_person=False):
    """All metrics for one pool under every tolerance rule. defn: 'val' or 'train'."""
    errs = z["err_va"] if defn == "val" else z["err_tr"]
    n_ref = len(z["pred_va"][0]) if defn == "val" else None
    if defn == "train":
        n_ref = int(z["n_tr"]) if "n_tr" in z else None
    preds, probs = z["pred_te"], z["prob_te"].astype(np.float32)
    rows, persons = [], {}
    best_test = int(np.argmin(z["err_te"]))
    for rule, eps, f in rules_for(eta, n_ref):
        R0 = errs.min()
        tol = f(R0)
        h0, mem = level_set(errs, tol)
        rng = np.random.default_rng(rng_seed)
        a8 = matched_ambiguity(preds, h0, mem, rng=rng, per_person=True)
        af = person_ambiguous(preds, h0, mem)
        r = dict(rule=rule, eps=eps, tol=tol, R0=R0, n_members=len(mem),
                 amb8=a8.mean(), amb=af.mean(), disc=discrepancy(preds, h0, mem),
                 vrange=viable_range(probs, mem).mean(), churn=churn(preds, mem),
                 test_err=z["err_te"][h0], covers_best=best_test in mem,
                 disc_va=(z["pred_va"][mem] != z["pred_va"][h0]).mean(1).max(),
                 R0_va=z["err_va"][h0])
        if gap_pair is not None:
            a, b = gap_pair
            r["amb8_a"] = a8[groups_te == a].mean(); r["amb8_b"] = a8[groups_te == b].mean()
            r["gap8"] = r["amb8_a"] - r["amb8_b"]
            r["amb_a"] = af[groups_te == a].mean(); r["amb_b"] = af[groups_te == b].mean()
        rows.append(r)
        if keep_person and rule in ("S", "C") and (rule == "S" or eps == 0.01):
            persons[(rule, eps)] = (a8, af, probs[h0])
    return rows, persons


def parse(fn):
    m = re.match(r"(\w+?)_s(\d)_(sym\d\d|grp)_(.+)\.npz", os.path.basename(fn))
    return m.group(1), int(m.group(2)), m.group(3), m.group(4)


# ------------------------------------------------------------------ Experiment B (+ per-person for F)
def analyze_B():
    rows, person_store = [], []
    for fn in sorted(glob.glob(os.path.join(RAW, "B", "*_*.npz"))):
        if fn.endswith("_meta.npz"):
            continue
        nm, s, tag, cls = parse(fn)
        z = dict(np.load(fn))
        meta = np.load(os.path.join(RAW, "B", f"{nm}_s{s}_meta.npz"))
        ds = ds_cache(nm)
        g_te = ds.groups[ds.main_group][meta["te"]]
        eta_real = float(z["eta"])
        eta_nom = int(tag[3:]) / 100 if tag.startswith("sym") else round(eta_real, 3)
        z["n_tr"] = len(meta["tr"])
        for defn in ("val", "train"):
            rs, pers = pool_metrics(z, eta_nom, g_te, ds.gap_pair, defn=defn, keep_person=(defn == "val"))
            for r in rs:
                r.update(dataset=nm, split=s, noise=tag, cls=cls, defn=defn, eta=eta_nom, eta_real=eta_real)
                rows.append(r)
            for (rule, eps), (a8, af, p0) in pers.items():
                person_store.append(pd.DataFrame(dict(
                    dataset=nm, split=s, noise=tag, cls=cls, rule=rule, row=meta["te"],
                    amb8=a8, amb=af.astype(float), p0=p0)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(TAB, "B_metrics.csv"), index=False)
    pd.concat(person_store).to_parquet(os.path.join(TAB, "B_person.parquet")) if _has_parquet() else \
        pd.concat(person_store).to_csv(os.path.join(TAB, "B_person.csv.gz"), index=False)
    print("B rows", len(df))
    return df


def _has_parquet():
    try:
        import pyarrow  # noqa
        return True
    except ImportError:
        return False


def load_person():
    p = os.path.join(TAB, "B_person.parquet")
    return pd.read_parquet(p) if os.path.exists(p) else pd.read_csv(os.path.join(TAB, "B_person.csv.gz"))


def summarize(df, keys, val="amb8"):
    out = []
    for k, g in df.groupby(keys, dropna=False):
        ntr, nte = SPLIT_SIZES[g.dataset.iloc[0]]
        m, lo, hi = nb_ci(g[val], ntr, nte)
        out.append(dict(zip(keys, k if isinstance(k, tuple) else (k,)), mean=m, lo=lo, hi=hi, k=len(g)))
    return pd.DataFrame(out)


def figures_B(df):
    d = df[(df.defn == "val") & df.noise.str.startswith("sym")]
    sel = lambda r, e: (d.rule == r) & ((d.eps == e) if r != "S" else True)
    panels = [("O", 0.01, "Tol-O (1% observed)"), ("C", 0.01, "Tol-C (1% clean)"), ("S", None, "Tol-S (95%)")]
    for dsets, name in ((("compas", "adult"), "fig3_noise_tolerance"), (("german", "synthetic"), "figA_noise_tolerance_extra")):
        fig, axes = plt.subplots(len(dsets), 3, figsize=(6.75, 1.85 * len(dsets) + 0.3), sharex=True, sharey="row")
        for i, nm in enumerate(dsets):
            for j, (r, e, title) in enumerate(panels):
                ax = axes[i, j]
                sub = d[(d.dataset == nm) & sel(r, e)]
                sm = summarize(sub, ["cls", "eta"])
                for k, c in enumerate(CLASS_ORDER):
                    q = sm[sm.cls == c].sort_values("eta")
                    x = q.eta + (k - 2.5) * 0.006
                    lo = np.clip(q.lo, 0, None)
                    ax.errorbar(x, 100 * q["mean"], yerr=[100 * (q["mean"] - lo), 100 * (q.hi - q["mean"])],
                                marker="o", ms=2.5, capsize=1.5, lw=1, elinewidth=0.5, label=CLASS_LABEL[c])
                ax.set_title(f"{DS_LABEL[nm]}: {title}")
                if j == 0:
                    ax.set_ylabel("Matched ambiguity (%)")
                if i == len(dsets) - 1:
                    ax.set_xlabel("Label noise rate $\\eta$")
                ax.set_ylim(bottom=0); ax.set_xticks([0, .1, .2, .3]); ax.grid(alpha=.3)
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.03))
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        savefig(fig, name)


def artifact_table(df):
    """Share of the eta=0 -> 0.3 rise in ambiguity removed by matching the clean tolerance."""
    d = df[(df.defn == "val") & df.noise.str.startswith("sym") & df.rule.isin(["O", "C"])]
    out = []
    for (nm, c, e), g in d.groupby(["dataset", "cls", "eps"]):
        m = g.groupby(["rule", "eta"]).amb8.mean()
        rise_O = m[("O", 0.3)] - m[("O", 0.0)]
        rise_C = m[("C", 0.3)] - m[("C", 0.0)]
        out.append(dict(dataset=nm, cls=c, eps=e, rise_O=100 * rise_O, rise_C=100 * rise_C,
                        removed_share=(rise_O - rise_C) / rise_O if rise_O > 0.005 else np.nan))
    t = pd.DataFrame(out); t.to_csv(os.path.join(TAB, "B_artifact_share.csv"), index=False)
    t.groupby(["dataset", "eps"])[["rise_O", "rise_C", "removed_share"]].median().round(3) \
     .to_csv(os.path.join(TAB, "B_artifact_share_summary.csv"))
    return t


def tables_B(df):
    d = df[(df.defn == "val") & df.noise.str.startswith("sym")]
    out = []
    for (nm, c), g in d.groupby(["dataset", "cls"]):
        ntr, nte = SPLIT_SIZES[nm]
        for r, e in (("O", 0.01), ("C", 0.01), ("S", None)):
            gg = g[(g.rule == r) & ((g.eps == e) if e else True)]
            a0 = gg[gg.eta == 0].sort_values("split").amb8.values
            a3 = gg[gg.eta == 0.3].sort_values("split").amb8.values
            diff = a3 - a0
            m, lo, hi = nb_ci(diff, ntr, nte)
            out.append(dict(dataset=nm, cls=c, rule=r, amb_eta0=a0.mean(), amb_eta30=a3.mean(),
                            diff=m, lo=lo, hi=hi, p=nb_test(diff, ntr, nte)))
    t = pd.DataFrame(out)
    t["p_holm"] = holm(t.p.values)
    t.to_csv(os.path.join(TAB, "B_noise_effect.csv"), index=False)
    # tolerance artifact: Tol-O minus Tol-C at eta = 0.3 (same models)
    art = []
    for (nm, c), g in d[d.eta == 0.3].groupby(["dataset", "cls"]):
        ntr, nte = SPLIT_SIZES[nm]
        o = g[(g.rule == "O") & (g.eps == 0.01)].sort_values("split").amb8.values
        cc = g[(g.rule == "C") & (g.eps == 0.01)].sort_values("split").amb8.values
        m, lo, hi = nb_ci(o - cc, ntr, nte)
        art.append(dict(dataset=nm, cls=c, tolO=o.mean(), tolC=cc.mean(), diff=m, lo=lo, hi=hi,
                        p=nb_test(o - cc, ntr, nte)))
    a = pd.DataFrame(art); a["p_holm"] = holm(a.p.values)
    a.to_csv(os.path.join(TAB, "B_tolerance_artifact.csv"), index=False)
    # headline table: clean vs 30% noise, Tol-S and Tol-C, per class (main datasets)
    piv = []
    for (nm, c), g in d.groupby(["dataset", "cls"]):
        row = dict(dataset=nm, cls=c)
        for r, e, lab in (("S", None, "S"), ("C", 0.01, "C")):
            gg = g[(g.rule == r) & ((g.eps == e) if e else True)]
            for eta in (0.0, 0.3):
                row[f"{lab}_{int(eta*100)}"] = 100 * gg[gg.eta == eta].amb8.mean()
        gg = g[(g.rule == "S") & (g.eta == 0)]
        row["test_err"] = 100 * gg.test_err.mean(); row["members"] = gg.n_members.mean()
        row["gap_S_0"] = 100 * gg.gap8.mean()
        piv.append(row)
    pd.DataFrame(piv).to_csv(os.path.join(TAB, "B_headline.csv"), index=False)
    # group-dependent noise (COMPAS, Adult): gap under grp vs sym10 vs sym20
    gd = df[(df.defn == "val") & (df.rule == "S") & df.noise.isin(["sym00", "sym10", "sym20", "grp"])
            & df.dataset.isin(["compas", "adult"])]
    gd.groupby(["dataset", "cls", "noise"])[["amb8", "amb8_a", "amb8_b", "gap8"]].mean().mul(100).round(2) \
      .to_csv(os.path.join(TAB, "B_group_noise.csv"))
    # train-defined (Marx) vs validation-defined level sets
    cmp_ = df[df.noise.isin(["sym00", "sym30"]) & (df.rule == "O") & (df.eps == 0.01)]
    cmp_.groupby(["dataset", "cls", "noise", "defn"])[["amb8", "amb", "n_members", "covers_best"]].mean() \
        .round(3).to_csv(os.path.join(TAB, "B_train_vs_val_defn.csv"))
    # Tol-S coverage of the deployment-best model, and discrepancy bound tightness
    cov = df[(df.defn == "val")].groupby(["rule", "eps"], dropna=False)[["covers_best", "tol"]].mean()
    cov.to_csv(os.path.join(TAB, "B_coverage.csv"))
    b = df[(df.defn == "val")].copy()
    b["bound"] = 2 * b.R0_va + b.tol
    b["bound_holds"] = b.disc_va <= b.bound + 1e-9
    b["tightness"] = b.disc_va / b.bound
    b.groupby(["dataset", "cls"])[["bound_holds", "tightness"]].mean().round(3) \
     .to_csv(os.path.join(TAB, "B_disc_bound.csv"))


def analyze_interactions(B=None):
    """Linear+int. minus Linear, paired over splits (Nadeau-Bengio intervals)."""
    B = B if B is not None else pd.read_csv(os.path.join(TAB, "B_metrics.csv"))
    d = B[(B.defn == "val") & B.cls.isin(["linear", "linear_int"]) & B.noise.isin(["sym00", "sym10", "sym20", "sym30"])
          & ((B.rule == "S") | ((B.rule == "C") & (B.eps == 0.01)) | ((B.rule == "O") & (B.eps == 0.01)))]
    rows = []
    for (nm, noise, rule), g in d.groupby(["dataset", "noise", "rule"]):
        ntr, nte = SPLIT_SIZES[nm]
        a = g[g.cls == "linear"].set_index("split"); b = g[g.cls == "linear_int"].set_index("split")
        jj = a.index.intersection(b.index)
        for met in ("amb8", "test_err", "n_members"):
            dd = (b.loc[jj, met] - a.loc[jj, met]).values
            m, lo, hi = nb_ci(dd, ntr, nte)
            rows.append(dict(dataset=nm, noise=noise, rule=rule, metric=met, linear=a.loc[jj, met].mean(),
                             linear_int=b.loc[jj, met].mean(), diff=m, lo=lo, hi=hi, p=nb_test(dd, ntr, nte)))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(TAB, "B_interaction.csv"), index=False)
    return out


# ------------------------------------------------------------------ theory check (Lemma 1)
def analyze_theory():
    rows = []
    for fn in sorted(glob.glob(os.path.join(RAW, "B", "*_sym*_*.npz"))):
        nm, s, tag, cls = parse(fn)
        z = np.load(fn)
        eta = float(z["eta"])
        pred = z["err_va_clean"]
        rows.append(dict(dataset=nm, cls=cls, eta_nom=int(tag[3:]) / 100, eta=eta,
                         obs=z["err_va"].mean(), lemma=(eta + (1 - 2 * eta) * pred).mean(),
                         clean=pred.mean()))
    t = pd.DataFrame(rows)
    t["abs_dev"] = (t.obs - t.lemma).abs()
    t.groupby(["dataset", "eta_nom"])[["obs", "lemma", "clean", "abs_dev"]].mean().round(4) \
     .to_csv(os.path.join(TAB, "theory_lemma1.csv"))
    print("Lemma 1 max mean abs deviation:", t.groupby(["dataset", "eta_nom"]).abs_dev.mean().max())


# ------------------------------------------------------------------ Experiment C (depth sweep)
def analyze_C():
    rows = []
    for fn in sorted(glob.glob(os.path.join(RAW, "C", "*.npz"))):
        m = re.match(r"(\w+?)_s(\d)_sym(\d\d)_depth(\d+)\.npz", os.path.basename(fn))
        nm, s, eta, d = m.group(1), int(m.group(2)), int(m.group(3)) / 100, int(m.group(4))
        z = dict(np.load(fn)); ds = ds_cache(nm)
        meta = np.load(os.path.join(RAW, "B", f"{nm}_s{s}_meta.npz"))
        rs, _ = pool_metrics(z, eta, ds.groups[ds.main_group][meta["te"]], ds.gap_pair)
        for r in rs:
            r.update(dataset=nm, split=s, eta=eta, depth=d,
                     gen_gap=z["err_va"].mean() - z["err_tr"].mean())
            rows.append(r)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(TAB, "C_depth.csv"), index=False)
    # Spearman trend in depth, per dataset x eta x rule
    tr = []
    for (nm, eta, r), g in df[(df.rule == "S") | ((df.rule == "C") & (df.eps == 0.01))].groupby(["dataset", "eta", "rule"]):
        rho, p = stats.spearmanr(g.depth, g.amb8)
        tr.append(dict(dataset=nm, eta=eta, rule=r, rho=rho, p=p))
    t = pd.DataFrame(tr); t["p_holm"] = holm(t.p.values); t.to_csv(os.path.join(TAB, "C_trend.csv"), index=False)
    return df


# ------------------------------------------------------------------ Experiment D (data size)
def analyze_D():
    rows = []
    for fn in sorted(glob.glob(os.path.join(RAW, "D", "*.npz"))):
        m = re.match(r"adult_s(\d)_sym(\d\d)_n(\w+)_(\w+)\.npz", os.path.basename(fn))
        s, eta, cls = int(m.group(1)), int(m.group(2)) / 100, m.group(4)
        z = dict(np.load(fn)); ds = ds_cache("adult")
        meta = np.load(os.path.join(RAW, "B", f"adult_s{s}_meta.npz"))
        rs, _ = pool_metrics(z, eta, ds.groups["race"][meta["te"]], ds.gap_pair)
        for r in rs:
            r.update(split=s, eta=eta, cls=cls, n=int(z["n"]), full=m.group(3) == "full")
            rows.append(r)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(TAB, "D_size.csv"), index=False)
    # power-law floor fit: amb(n) = floor + c n^-a, bootstrap over splits
    from scipy.optimize import curve_fit
    f = lambda n, fl, c, a: fl + c * n ** (-a)
    fits = []
    for (cls, eta), g in df[df.rule == "S"].groupby(["cls", "eta"]):
        def fit(gg):
            mm = gg.groupby("n").amb8.mean()
            try:
                p, _ = curve_fit(f, mm.index.values.astype(float), mm.values,
                                 p0=[mm.values[-1], 1.0, 0.5], bounds=([0, 0, 0.05], [1, 100, 3]), maxfev=20000)
                return p
            except Exception:
                return np.array([np.nan] * 3)
        p = fit(g)
        rng = np.random.default_rng(0); boots = []
        splits = g.split.unique()
        for _ in range(200):
            pick = rng.choice(splits, len(splits))
            boots.append(fit(pd.concat([g[g.split == s] for s in pick]))[0])
        fits.append(dict(cls=cls, eta=eta, floor=p[0], c=p[1], a=p[2],
                         floor_lo=np.nanpercentile(boots, 2.5), floor_hi=np.nanpercentile(boots, 97.5),
                         amb_full=g[g.full].amb8.mean(), amb_500=g[g.n == 500].amb8.mean()))
    pd.DataFrame(fits).to_csv(os.path.join(TAB, "D_floor.csv"), index=False)
    return df


def figures_CD(dfC, dfD):
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 1.9))
    for nm, ls in (("compas", "-"), ("adult", "--")):
        for eta, col in ((0.0, "C0"), (0.2, "C3")):
            g = dfC[(dfC.dataset == nm) & (dfC.eta == eta) & (dfC.rule == "S")]
            mm = g.groupby("depth").amb8.agg(["mean", "std"])
            axes[0].plot(mm.index, 100 * mm["mean"], ls, color=col, marker="o", ms=3,
                         label=f"{DS_LABEL[nm]}, $\\eta$={eta}")
            gg = g.groupby("depth")[["gen_gap", "amb8"]].mean()
            axes[1].plot(100 * gg.gen_gap, 100 * gg.amb8, ls, color=col, marker="o", ms=3)
    axes[0].set_xlabel("Tree depth"); axes[0].set_ylabel("Matched ambiguity (%), Tol-S")
    axes[0].legend(frameon=False, fontsize=6); axes[0].set_xscale("log", base=2)
    axes[1].set_xlabel("Val. minus train error, noisy labels (pts)"); axes[1].set_ylabel("Matched ambiguity (%)")
    for cls in ("linear", "tree8", "gb"):
        for eta, ls in ((0.0, "-"), (0.2, "--")):
            g = dfD[(dfD.cls == cls) & (dfD.eta == eta) & (dfD.rule == "S")]
            mm = g.groupby("n").amb8.mean()
            axes[2].plot(mm.index, 100 * mm.values, ls, marker="o", ms=3,
                         color={"linear": "C0", "tree8": "C3", "gb": "C5"}[cls],
                         label=f"{CLASS_LABEL[cls]}" if eta == 0 else None)
    axes[2].set_xscale("log"); axes[2].set_xlabel("Training rows (Adult; last = full)")
    axes[2].set_ylabel("Matched ambiguity (%)"); axes[2].set_ylim(bottom=0); axes[2].legend(frameon=False, fontsize=6, loc="lower left")
    for a in axes:
        a.grid(alpha=.3)
    axes[0].set_title("(a) Flexibility"); axes[1].set_title("(b) Overfitting proxy")
    axes[2].set_title("(c) Data size (solid $\\eta$=0, dashed 0.2)")
    fig.tight_layout(); savefig(fig, "fig4_flex_size")


# ------------------------------------------------------------------ Experiment E (decomposition)
def sobol_shares(F):
    """F: array [f1, f2, ..., fk, persons]. First-order and total shares per factor,
    aggregated over people by variance weighting."""
    k = F.ndim - 1
    tot = F.reshape(-1, F.shape[-1]).var(axis=0)
    first, total = [], []
    for j in range(k):
        other = tuple(i for i in range(k) if i != j)
        first.append(F.mean(axis=other).var(axis=0).sum() / tot.sum())
        total.append(F.var(axis=j).mean(axis=tuple(range(k - 1))).sum() / tot.sum())
    return np.array(first), np.array(total), tot.mean()


def analyze_E():
    rows = []
    for fn in sorted(glob.glob(os.path.join(RAW, "E", "*.npz"))):
        m = re.match(r"(\w+?)_s(\d)_sym(\d\d)\.npz", os.path.basename(fn))
        s, eta = int(m.group(2)), int(m.group(3)) / 100
        z = np.load(fn)
        classes = [k[5:] for k in z.files if k.startswith("prob_")]
        for kind in ("prob", "label"):
            stack = []
            for c in classes:
                P = z[f"prob_{c}"].astype(float)
                F = P if kind == "prob" else (P >= 0.5).astype(float)
                stack.append(F)
                fo, to, tv = sobol_shares(F)
                rows.append(dict(split=s, eta=eta, kind=kind, scope=c, mean_var=tv,
                                 **{f"S_{f}": v for f, v in zip(("data", "hparam", "seed"), fo)},
                                 **{f"T_{f}": v for f, v in zip(("data", "hparam", "seed"), to)}))
            A = np.stack(stack)  # class x data x hp x seed x persons
            fo, to, tv = sobol_shares(A)
            rows.append(dict(split=s, eta=eta, kind=kind, scope="all", mean_var=tv,
                             **{f"S_{f}": v for f, v in zip(("class", "data", "hparam", "seed"), fo)},
                             **{f"T_{f}": v for f, v in zip(("class", "data", "hparam", "seed"), to)}))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(TAB, "E_decomp.csv"), index=False)
    summ = df.groupby(["kind", "eta", "scope"]).mean(numeric_only=True).drop(columns="split").round(3)
    summ.to_csv(os.path.join(TAB, "E_decomp_summary.csv"))
    # figure: stacked first-order shares (+ interactions) for label variance
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.3), sharey=True)
    for ax, eta in zip(axes, (0.0, 0.2)):
        g = df[(df.kind == "label") & (df.eta == eta)].groupby("scope").mean(numeric_only=True)
        order = ["linear", "tree8", "rf", "gb", "all"]
        bottom = np.zeros(len(order))
        for f, col in (("class", "C4"), ("data", "C0"), ("hparam", "C1"), ("seed", "C2")):
            v = np.array([g.loc[o].get(f"S_{f}", np.nan) if o in g.index else np.nan for o in order])
            v = np.nan_to_num(v)
            ax.bar(range(len(order)), 100 * v, bottom=100 * bottom, color=col, label=f)
            bottom += v
        ax.bar(range(len(order)), 100 * (1 - bottom), bottom=100 * bottom, color="lightgray", label="interactions")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([{"linear": "Lin", "tree8": "Tree", "rf": "RF", "gb": "GB", "all": "All"}[o] for o in order], fontsize=7)
        ax.set_title(f"$\\eta$={eta}", fontsize=8)
    axes[0].set_ylabel("% of label variance")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.02),
               handlelength=1, columnspacing=0.8)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); savefig(fig, "fig5_decomposition")
    return df


# ------------------------------------------------------------------ Experiment F (who bears it)
def geometry(nm, s):
    """Per test person: margin computed later from p0; density (mean distance to the 10 nearest
    training points), label disagreement among them, and uniqueness (distance to the single
    nearest training point, and the number of exact duplicates in the training set)."""
    from sklearn.neighbors import NearestNeighbors
    from experiments import noisy_labels
    ds = ds_cache(nm); sp_ = make_split(ds, s)
    nn = NearestNeighbors(n_neighbors=10).fit(sp_.Xtr)
    dist, idx = nn.kneighbors(sp_.Xte)
    out = {}
    for tag, eta in (("sym00", 0.0), ("sym20", 0.2)):
        ytr, _, _ = noisy_labels(ds, sp_, "sym", eta, s)
        frac = ytr[idx].mean(1)
        out[tag] = np.minimum(frac, 1 - frac)
    dup = (dist < 1e-9).sum(1)
    return pd.DataFrame(dict(row=sp_.te, density=dist.mean(1), dup=dup, nn1=dist[:, 0],
                             lld_sym00=out["sym00"], lld_sym20=out["sym20"]))


GAPS = [("compas", "race", "African-American", "Caucasian"),
        ("adult", "race", "Black", "White"), ("adult", "sex", "Female", "Male"),
        ("german", "sex", "female", "male"), ("synthetic", "group", "B", "A")]


def analyze_F(noise_tags=("sym00", "sym20")):
    import statsmodels.api as sm
    P = load_person()
    P = P[(P.rule == "S") & P.noise.isin(noise_tags)]
    geo = {}
    rows, cem_rows = [], []
    for nm, attr, a, b in GAPS:
        ds = ds_cache(nm)
        if nm not in geo:
            geo[nm] = pd.concat([geometry(nm, s).assign(split=s) for s in range(5)])
        G = geo[nm]
        Xraw = ds.X.copy()
        for c in ds.cat_cols:
            Xraw = pd.concat([Xraw.drop(columns=c), pd.get_dummies(Xraw[c], prefix=c, drop_first=True, dtype=float)], axis=1)
        Xraw = (Xraw - Xraw.mean()) / (Xraw.std() + 1e-12)
        for tag in noise_tags:
            for cls in CLASS_ORDER:
                q = P[(P.dataset == nm) & (P.noise == tag) & (P.cls == cls)].merge(G, on=["row", "split"])
                q["margin"] = (q.p0 - 0.5).abs()
                q["lld"] = q[f"lld_{tag}"]
                per = q.groupby("row")[["amb8", "amb", "margin", "density", "lld", "dup", "nn1"]].mean()
                grp = ds.groups[attr][per.index.values]
                keep = np.isin(grp, [a, b])
                per = per[keep]; grp = grp[keep]
                per["grp"] = (grp == a).astype(float)
                gap = per[per.grp == 1].amb8.mean() - per[per.grp == 0].amb8.mean()
                geo_cols = ["margin", "density", "lld", "dup", "nn1"]
                Z = per[geo_cols].copy()
                Z["margin2"] = Z.margin ** 2; Z["logdens"] = np.log(Z.density + 1e-6); Z["loguniq"] = np.log(Z.nn1 + 1e-6)
                def fit(cols, extra=None):
                    M = per[["grp"]].join(Z[cols]) if cols else per[["grp"]]
                    if extra is not None:
                        M = M.join(extra)
                    M = sm.add_constant(M.astype(float))
                    r = sm.OLS(per.amb8.values, M).fit(cov_type="HC1")
                    return r.params["grp"], r.bse["grp"]
                b0, se0 = fit([])
                cols = ["margin", "margin2", "logdens", "lld", "dup", "loguniq"]
                FG = {"margin": ["margin", "margin2"], "density": ["logdens"], "labelmix": ["lld"],
                      "uniqueness": ["loguniq", "dup"]}
                b1, se1 = fit(cols)
                raw = Xraw.loc[per.index].drop(columns=[c for c in Xraw.columns if c in ("male",) and attr == "sex"], errors="ignore")
                b2, se2 = fit(cols, raw.add_prefix("raw_"))
                # pooled Oaxaca-Blinder (geometry only): explained = (Xbar_a - Xbar_b) beta_pooled
                Mg = sm.add_constant(Z[cols].astype(float))
                beta = sm.OLS(per.amb8.values, Mg.join(per.grp)).fit().params
                dX = Mg[per.grp == 1].mean() - Mg[per.grp == 0].mean()
                explained = float((dX * beta.drop("grp")).sum())
                fac = {}
                for fk, fc in FG.items():
                    fac[f"ob_{fk}"] = float((dX[fc] * beta[fc]).sum())             # share of the gap this factor explains
                    fac[f"only_{fk}"] = fit(fc)[0]                                  # group coefficient controlling for this factor alone
                    fac[f"drop_{fk}"] = fit([c for c in cols if c not in fc])[0]    # group coefficient controlling for all but this factor
                # coarsened exact matching: margin decile x density decile
                per["mdec"] = pd.qcut(per.margin.rank(method="first"), 10, labels=False)
                per["ddec"] = pd.qcut(per.density.rank(method="first"), 10, labels=False)
                cells = per.groupby(["mdec", "ddec"])
                wsum, acc = 0, 0
                for _, cg in cells:
                    na, nb_ = (cg.grp == 1).sum(), (cg.grp == 0).sum()
                    if na and nb_:
                        acc += na * (cg[cg.grp == 1].amb8.mean() - cg[cg.grp == 0].amb8.mean()); wsum += na
                cem = acc / wsum if wsum else np.nan
                rows.append(dict(dataset=nm, attr=attr, a=a, b=b, noise=tag, cls=cls, n_a=int(per.grp.sum()),
                                 n_b=int((1 - per.grp).sum()), amb_a=per[per.grp == 1].amb8.mean(),
                                 amb_b=per[per.grp == 0].amb8.mean(), gap=gap,
                                 coef_raw=b0, se_raw=se0, coef_geo=b1, se_geo=se1, coef_full=b2, se_full=se2,
                                 ob_explained=explained, ob_share=explained / gap if gap else np.nan,
                                 cem_gap=cem, cem_matched_share=wsum / per.grp.sum(), **fac,
                                 margin_a=per[per.grp == 1].margin.mean(), margin_b=per[per.grp == 0].margin.mean()))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(TAB, "F_gaps.csv"), index=False)
    fcols = ["ob_margin", "ob_density", "ob_labelmix", "ob_uniqueness"]
    (df.groupby(["noise", "dataset", "a"])[["gap", "coef_raw", "coef_geo"] + fcols +
                                           [c.replace("ob_", "only_") for c in fcols] +
                                           [c.replace("ob_", "drop_") for c in fcols]].mean()
       .to_csv(os.path.join(TAB, "F_factors.csv")))
    corr = []
    for nm in sorted({g[0] for g in GAPS}):
        Pn = P[(P.dataset == nm) & (P.noise == "sym00")].merge(geo[nm], on=["row", "split"])
        Pn["margin"] = (Pn.p0 - 0.5).abs(); Pn["lld"] = Pn["lld_sym00"]
        cm = Pn.groupby("cls")[["margin", "density", "lld", "nn1"]].apply(lambda g: g.corr(method="spearman")).groupby(level=1).mean()
        for a_ in cm.index:
            for b_ in cm.columns:
                if a_ < b_:
                    corr.append(dict(dataset=nm, a=a_, b=b_, spearman=cm.loc[a_, b_]))
    pd.DataFrame(corr).to_csv(os.path.join(TAB, "F_factor_corr.csv"), index=False)
    # random-effects meta-analysis (DerSimonian-Laird) of the group coefficient, per noise level
    meta = []
    for (tag, which), _ in [((t, w), None) for t in noise_tags for w in ("raw", "geo", "full")]:
        d = df[df.noise == tag]
        y, v = d[f"coef_{which}"].values, d[f"se_{which}"].values ** 2
        w = 1 / v; ybar = (w * y).sum() / w.sum(); Q = (w * (y - ybar) ** 2).sum()
        tau2 = max(0, (Q - (len(y) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
        ws = 1 / (v + tau2); mu = (ws * y).sum() / ws.sum(); se = np.sqrt(1 / ws.sum())
        I2 = max(0, (Q - (len(y) - 1)) / Q) if Q > 0 else 0
        meta.append(dict(noise=tag, model=which, pooled=mu, lo=mu - 1.96 * se, hi=mu + 1.96 * se, tau2=tau2, I2=I2, k=len(y)))
    pd.DataFrame(meta).to_csv(os.path.join(TAB, "F_meta.csv"), index=False)
    # signs differ across datasets, so also summarise the absolute gap before/after controls
    absg = df.assign(**{c: df[c].abs() for c in ("coef_raw", "coef_geo", "coef_full", "cem_gap")}) \
             .groupby(["noise", "dataset", "a"])[["coef_raw", "coef_geo", "coef_full", "cem_gap"]].mean().mul(100).round(2)
    absg.to_csv(os.path.join(TAB, "F_absgap.csv"))
    df.assign(closer=(df.margin_a < df.margin_b), more=(df.gap > 0)) \
      .assign(direction_ok=lambda x: x.closer == x.more) \
      .groupby(["noise", "dataset", "a"]).direction_ok.mean().to_csv(os.path.join(TAB, "F_direction.csv"))
    # figure: gap raw vs after geometry vs CEM, per dataset-attribute, averaged over classes
    d = df[df.noise == "sym00"]
    short = {"African-American": "Afr.-Am.", "Caucasian": "Cauc.", "female": "Female", "male": "Male"}
    lab = d.dataset.map(DS_LABEL) + ": " + d.a.map(lambda x: short.get(x, x)) + " vs " + d.b.map(lambda x: short.get(x, x))
    d = d.assign(lab=lab)
    agg = d.groupby("lab")[["coef_raw", "coef_geo", "coef_full", "cem_gap"]].mean() * 100
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    yy = np.arange(len(agg))
    for k, (c, mk, l) in enumerate((("coef_raw", "o", "Raw gap"), ("coef_geo", "s", "+ geometry"),
                                     ("coef_full", "^", "+ geometry + features"), ("cem_gap", "x", "Matched (CEM)"))):
        ax.scatter(agg[c], yy + (k - 1.5) * 0.15, marker=mk, s=18, label=l)
    ax.axvline(0, color="k", lw=.6); ax.set_yticks(yy); ax.set_yticklabels(agg.index, fontsize=7)
    ax.set_xlabel("Ambiguity gap (points)"); ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    ax.grid(alpha=.3); savefig(fig, "fig6_group_gap")
    return df


# ------------------------------------------------------------------ Experiment G (fixes)
_CTRL = {}


def CTRL_PERSON(nm, s, eta, cls):
    """Per-person ambiguity of the Experiment B control pool under Tol-S (None if unavailable)."""
    if "P" not in _CTRL:
        P = load_person()
        _CTRL["P"] = P[(P.rule == "S") & P.dataset.isin(["compas", "adult"]) & P.cls.isin(["linear", "tree8", "gb"])]
    P = _CTRL["P"]
    g = P[(P.dataset == nm) & (P.split == s) & (P.noise == f"sym{int(round(eta * 100)):02d}") & (P.cls == cls)]
    return g if len(g) else None


def analyze_G():
    rows = []
    for fn in sorted(glob.glob(os.path.join(RAW, "G", "*.npz"))):
        m = re.match(r"(\w+?)_s(\d)_sym(\d\d)_(\w+?)_(M\d)\.npz", os.path.basename(fn))
        nm, s, eta, cls, fix = m.group(1), int(m.group(2)), int(m.group(3)) / 100, m.group(4), m.group(5)
        ds = ds_cache(nm); meta = np.load(os.path.join(RAW, "B", f"{nm}_s{s}_meta.npz"))
        g_te = ds.groups[ds.main_group][meta["te"]]; a, b = ds.gap_pair
        y_te = ds.y[meta["te"]]
        z = dict(np.load(fn))
        if fix == "M4":
            dva, dte = z["dec_va"], z["dec_te"]
            # validation error of each ensemble on its non-abstained (noisy val labels unknown here: use abstain-aware rank)
            err = np.array([((dte[e] != y_te) & (dte[e] >= 0)).sum() / max(1, (dte[e] >= 0).sum()) for e in range(len(dte))])
            h0 = 0
            pred_mask = dte[h0] >= 0
            conflict = np.zeros(dte.shape[1], bool)
            rng = np.random.default_rng(0); acc8 = np.zeros(dte.shape[1])
            for e in range(1, len(dte)):
                conflict |= (dte[e] >= 0) & pred_mask & (dte[e] != dte[h0])
            for _ in range(50):
                sub = rng.choice(np.arange(1, len(dte)), 7, replace=False)
                acc8 += ((dte[sub] >= 0) & pred_mask & (dte[sub] != dte[h0])).any(0)
            acc8 /= 50
            amb8 = acc8[pred_mask]
            r = dict(rule="S", amb8=amb8.mean(), amb=conflict[pred_mask].mean(), test_err=err[h0],
                     abstain=1 - pred_mask.mean(), abstain_a=1 - pred_mask[g_te == a].mean(),
                     abstain_b=1 - pred_mask[g_te == b].mean(),
                     amb8_a=acc8[pred_mask & (g_te == a)].mean(), amb8_b=acc8[pred_mask & (g_te == b)].mean())
            r["gap8"] = r["amb8_a"] - r["amb8_b"]
            rows.append(dict(dataset=nm, split=s, eta=eta, cls=cls, fix=fix, **r))
            continue
        rs, pers = pool_metrics(z, eta, g_te, ds.gap_pair, keep_person=True)
        # who is flagged: people some level-set member disagrees on, compared with the control pool
        af_fix = next(v[1] for k, v in pers.items() if k[0] == "S").astype(bool)
        cp = CTRL_PERSON(nm, s, eta, cls)
        extra = {}
        if cp is not None:
            af_ctl = cp.sort_values("row").set_index("row").loc[np.sort(meta["te"])].amb.values.astype(bool)
            order = np.argsort(meta["te"])
            af_f = af_fix[order]
            inter = (af_f & af_ctl).sum()
            extra = dict(jaccard=inter / max(1, (af_f | af_ctl).sum()), retained=inter / max(1, af_ctl.sum()),
                         new_share=(af_f & ~af_ctl).sum() / max(1, af_f.sum()))
        for r in rs:
            if r["rule"] == "S" or (r["rule"] == "C" and r["eps"] == 0.01):
                rows.append(dict(dataset=nm, split=s, eta=eta, cls=cls, fix=fix, abstain=0.0, **r,
                                 **(extra if r["rule"] == "S" else {})))
    # control from Experiment B
    B = pd.read_csv(os.path.join(TAB, "B_metrics.csv"))
    ctl = B[(B.defn == "val") & B.dataset.isin(["compas", "adult"]) & B.cls.isin(["linear", "tree8", "gb"])
            & B.noise.isin(["sym00", "sym20"]) & ((B.rule == "S") | ((B.rule == "C") & (B.eps == 0.01)))]
    ctl = ctl.assign(fix="control", abstain=0.0)
    df = pd.concat([pd.DataFrame(rows), ctl[[c for c in ctl.columns if c in rows[0] or c in ("rule", "eps")]]],
                   ignore_index=True)
    df.to_csv(os.path.join(TAB, "G_fixes.csv"), index=False)
    d = df[df.rule == "S"]
    summ = d.groupby(["dataset", "eta", "cls", "fix"])[["amb8", "test_err", "gap8", "abstain"]].mean().mul(100).round(2)
    summ.to_csv(os.path.join(TAB, "G_summary.csv"))
    # paired effects vs control (NB CI), Holm across all comparisons
    eff = []
    for (nm, eta, cls), g in d.groupby(["dataset", "eta", "cls"]):
        ntr, nte = SPLIT_SIZES[nm]
        c0 = g[g.fix == "control"].set_index("split")
        for fx in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"):
            f1 = g[g.fix == fx].set_index("split")
            jj = c0.index.intersection(f1.index)
            if len(jj) < 2:
                continue
            for met in ("amb8", "test_err", "gap8"):
                dd = (f1.loc[jj, met] - c0.loc[jj, met]).values
                m, lo, hi = nb_ci(dd, ntr, nte)
                eff.append(dict(dataset=nm, eta=eta, cls=cls, fix=fx, metric=met, diff=m, lo=lo, hi=hi,
                                p=nb_test(dd, ntr, nte)))
    ov = d[d.fix != "control"].dropna(subset=["jaccard"]) if "jaccard" in d else pd.DataFrame()
    if len(ov):
        ov.groupby(["dataset", "eta", "cls", "fix"])[["jaccard", "retained", "new_share"]].mean() \
          .to_csv(os.path.join(TAB, "G_overlap.csv"))
    e = pd.DataFrame(eff)
    e["p_holm"] = holm(e.p.values)
    e.to_csv(os.path.join(TAB, "G_effects.csv"), index=False)
    # figure
    fixes = ["control", "M1", "M2", "M3", "M4"]
    flab = {"control": "None", "M1": "Class bal.", "M2": "Group×class bal.", "M3": "Label cleaning", "M4": "Sel. ensemble"}
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.1))
    for ax, met, yl in zip(axes, ("amb8", "gap8", "abstain"),
                           ("Matched ambiguity (%)", "Group gap in ambiguity (pts)", "Abstention (%)")):
        for i, (nm, eta) in enumerate((("compas", 0.0), ("compas", 0.2), ("adult", 0.0), ("adult", 0.2))):
            g = d[(d.dataset == nm) & (d.eta == eta)].groupby("fix")[met].mean().reindex(fixes) * 100
            ax.bar(np.arange(len(fixes)) + (i - 1.5) * 0.2, g.values, width=0.2,
                   label=f"{DS_LABEL[nm]} $\\eta$={eta}")
        ax.set_xticks(range(len(fixes))); ax.set_xticklabels([flab[f] for f in fixes], rotation=30, ha="right")
        ax.set_ylabel(yl); ax.grid(alpha=.3, axis="y")
    if "abstain_a" in d:
        pass
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.04))
    for ax in axes:
        ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); savefig(fig, "fig7_fixes")
    # abstention by group for M4
    d[d.fix == "M4"].groupby(["dataset", "eta", "cls"])[["abstain", "abstain_a", "abstain_b", "amb8", "test_err"]] \
        .mean().mul(100).round(2).to_csv(os.path.join(TAB, "G_abstention_by_group.csv"))
    return df


# ------------------------------------------------------------------ Experiment A (samplers)
def analyze_A():
    import exp_A
    rows = []
    for fn in sorted(glob.glob(os.path.join(RAW, "A", "*_s*.npz"))):
        m = re.match(r"(\w+?)_s(\d)\.npz", os.path.basename(fn))
        nm, s = m.group(1), int(m.group(2))
        z = np.load(fn)
        n = int(z["n"]); R0n = int(round(float(z["R0"]) * n)); p0 = z["p0_te"]
        people = z["S5_people"]
        for e in exp_A.EPS:
            lim = R0n + int(np.floor(e * n))
            f2 = (z["S2_predte"][z["S2_errtr"] <= lim] != p0).any(0)[people]
            f3 = (z["S3_predte"][z["S3_errtr"] <= lim] != p0).any(0)[people]
            f4 = z[f"S4_{e}_flip"][people]
            f5 = z["S5_besterr"] <= lim
            fu = f2 | f3 | f4 | f5
            r = dict(dataset=nm, split=s, eps=e, n_people=len(people), S2=f2.mean(), S3=f3.mean(),
                     S23=(f2 | f3).mean(), S4=f4.mean(), S5=f5.mean(), union=fu.mean())
            rows.append(r)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(TAB, "A_samplers.csv"), index=False)
    summ = df.groupby(["dataset", "eps"]).mean(numeric_only=True).drop(columns="split")
    for c in ("S2", "S3", "S23", "S4", "S5"):
        summ[f"rec_{c}"] = summ[c] / summ.union
    summ.round(3).to_csv(os.path.join(TAB, "A_summary.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(3.4, 2.1), sharey=True)
    for ax, nm in zip(axes, ("compas", "german", "adult")):
        g = df[df.dataset == nm].groupby("eps").mean(numeric_only=True)
        for c, lab in (("S2", "Hyperparam. (S1)"), ("S3", "Bootstrap (S2)"), ("S4", "Weight walk (S3)"),
                       ("S5", "Flip retrain (S4)"), ("union", "Union")):
            ax.plot(100 * g.index, 100 * g[c], marker="o", ms=3, label=lab, lw=2 if c == "union" else 1)
        ax.set_title(DS_LABEL[nm], fontsize=7.5); ax.set_xlabel("$\\epsilon$ (%)"); ax.grid(alpha=.3)
        ax.tick_params(labelsize=6.5)
    axes[0].set_ylabel("Ambiguity found (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.03),
               handlelength=1.2, columnspacing=0.8)
    fig.tight_layout(rect=(0, 0.17, 1, 1)); savefig(fig, "fig2_samplers")
    p = os.path.join(RAW, "A", "german_exact.npz")
    if os.path.exists(p):
        z = np.load(p); r = z["rows"]
        found = r[:, 1][r[:, 1] >= 0]
        pd.DataFrame([dict(n_people=len(r), baseline_errors=int(z["R0n"]), n_train=int(z["n"]),
                           median_best=np.median(found), max_best=found.max(), min_best=found.min(),
                           share_below_baseline=(found < int(z["R0n"])).mean(),
                           median_lower_bound=np.median(r[:, 2]))]).to_csv(os.path.join(TAB, "A_german_exact.csv"), index=False)
    return df


if __name__ == "__main__":
    todo = sys.argv[1:] or ["B", "theory", "C", "D", "E", "F", "G", "A"]
    if "I" in todo and "B" not in todo:
        analyze_interactions()
    if "B" in todo:
        dfB = analyze_B() if not os.environ.get('REUSE_B') else pd.read_csv(os.path.join(TAB, 'B_metrics.csv'))
        figures_B(dfB); tables_B(dfB); artifact_table(dfB)
        analyze_interactions(dfB)
    if "theory" in todo:
        analyze_theory()
    dfC = analyze_C() if "C" in todo else None
    dfD = analyze_D() if "D" in todo else None
    if dfC is not None and dfD is not None:
        figures_CD(dfC, dfD)
    for e, fn in (("E", analyze_E), ("F", analyze_F), ("G", analyze_G), ("A", analyze_A)):
        if e in todo:
            fn(); print("done", e)

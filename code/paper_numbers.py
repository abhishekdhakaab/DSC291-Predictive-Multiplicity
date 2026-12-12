"""Generate LaTeX macros and tables for the paper from results/tables/*.csv.

Every number quoted in the paper's main.tex comes from here (numbers.tex, tab_*.tex, app_*.tex),
so re-running the pipeline updates the paper.
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(__file__)
TAB = os.path.join(HERE, "..", "results", "tables")
OUT = os.environ.get("PAPER_INPUTS", os.path.join(HERE, "..", "results", "paper_inputs"))
os.makedirs(OUT, exist_ok=True)
CL = {"linear": "Linear", "linear_int": "Linear+int.", "tree3": "Tree d3", "tree8": "Tree d8",
      "rf": "Forest", "gb": "Boosting"}
ORDER = ["linear", "linear_int", "tree3", "tree8", "rf", "gb"]
DS = {"compas": "COMPAS", "german": "German", "adult": "Adult", "synthetic": "Synthetic"}

macros = {}


def m(name, val):
    macros[name] = val


def pct(x, d=1):
    return f"{100 * x:.{d}f}\\%"


def sg(x, d=1):
    """Signed number without a negative zero (avoids '-0.0' in tables)."""
    v = round(float(x), d)
    return f"{0.0:.{d}f}" if v == 0 else f"{v:+.{d}f}"


def rd(path):
    return pd.read_csv(os.path.join(TAB, path))


# ---------------------------------------------------------------- theory + bound + coverage
th = rd("theory_lemma1.csv")
m("TheoryMaxDevMain", f"{100 * th[th.dataset != 'german'].abs_dev.max():.1f}")
m("TheoryMaxDevGerman", f"{100 * th[th.dataset == 'german'].abs_dev.max():.1f}")
bb = rd("B_disc_bound.csv")
m("BBoundTightness", pct(bb.tightness.mean(), 0))
cov = rd("B_coverage.csv")
m("BCoverageS", pct(cov[cov.rule == "S"].covers_best.iloc[0], 0))
m("BCoverageO", pct(cov[(cov.rule == "O") & (cov.eps == 0.01)].covers_best.iloc[0], 0))
m("BCoverageC", pct(cov[(cov.rule == "C") & (cov.eps == 0.01)].covers_best.iloc[0], 0))
m("BCoverageOFive", pct(cov[(cov.rule == "O") & (cov.eps == 0.05)].covers_best.iloc[0], 0))
m("BTolSMean", pct(cov[cov.rule == "S"].tol.iloc[0], 1))

# ---------------------------------------------------------------- B
B = rd("B_metrics.csv")
Bv = B[(B.defn == "val") & B.noise.str.startswith("sym")]


def amb(ds, cls, rule, eta, eps=None):
    g = Bv[(Bv.dataset == ds) & (Bv.cls == cls) & (Bv.rule == rule) & (Bv.eta == eta)]
    if eps is not None:
        g = g[g.eps == eps]
    return g.amb8.mean()


def arrow(ds, cls, rule, eps=None):
    return f"{100 * amb(ds, cls, rule, 0.0, eps):.1f}\\% to {100 * amb(ds, cls, rule, 0.3, eps):.1f}\\%"


m("BCompasLinS", arrow("compas", "linear", "S"))
m("BCompasTreeS", arrow("compas", "tree8", "S"))
m("BAdultLinS", arrow("adult", "linear", "S"))
m("BAdultTreeS", arrow("adult", "tree8", "S"))
m("BAdultLinC", arrow("adult", "linear", "C", 0.01))
ne = rd("B_noise_effect.csv")
s = ne[ne.rule == "S"]
m("BSigCountS", str(int((s.lo > 0).sum())))
m("BSigCountSHolm", str(int((s.p_holm < 0.05).sum())))
art = rd("B_artifact_share.csv")
med = lambda d, e: art[(art.dataset == d) & (art.eps == e)].removed_share.median()
m("ArtifactShareCompas", pct(med("compas", 0.02), 0))
m("ArtifactShareAdult", pct(med("adult", 0.01), 0))
ta = rd("B_tolerance_artifact.csv")  # Tol-O minus Tol-C at eta=0.3, eps=1%, per dataset x class
m("ArtSigCount", str(int((ta.lo > 0).sum())))
m("ArtSigHolm", str(int((ta.p_holm < 0.05).sum())))
tc = Bv[(Bv.rule == "C") & (Bv.eps == 0.01) & (Bv.eta == 0.3)]  # size of the Tol-C level sets at eta=0.3
m("TolCMembersCompas", f"{tc[tc.dataset == 'compas'].n_members.mean():.1f}")
m("TolCShareCompas", pct((tc[tc.dataset == 'compas'].n_members < 8).mean(), 0))

# headline table (main text): Tol-S and Tol-C at eta 0 / 0.3 for COMPAS and Adult
rows = []
for ds in ("compas", "adult"):
    for c in ORDER:
        r = [DS[ds] if c == "linear" else "", CL[c]]
        for rule, eps in (("O", 0.01), ("C", 0.01), ("S", None)):
            for eta in (0.0, 0.3):
                r.append(f"{100 * amb(ds, c, rule, eta, eps):.1f}")
        g = Bv[(Bv.dataset == ds) & (Bv.cls == c) & (Bv.rule == "S") & (Bv.eta == 0)]
        r.append(f"{100 * g.test_err.mean():.1f}")
        rows.append(" & ".join(r) + r" \\")
    if ds == "compas":
        rows.append(r"\midrule")
tabB = r"""\begin{table*}[t]
\caption{Matched ambiguity (\%) on clean test people at $\eta=0$ and $\eta=0.3$ under each tolerance rule (same models), and test error (\%) of $h_0$ at $\eta=0$. Means over 5 splits; intervals in \texttt{results/tables/B\_noise\_effect.csv}.}
\label{tab:B}
\centering\small
\begin{tabular}{llrrrrrrr}
\toprule
& & \multicolumn{2}{c}{\TolO{} 1\%} & \multicolumn{2}{c}{\TolC{} 1\%} & \multicolumn{2}{c}{\TolS} & \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}
Data & Class & $\eta{=}0$ & $0.3$ & $0$ & $0.3$ & $0$ & $0.3$ & Err. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
open(os.path.join(OUT, "tab_B.tex"), "w").write(tabB)

# ---------------------------------------------------------------- C
ct = rd("C_trend.csv")
m("CRhoAdultMin", f"{ct[ct.dataset == 'adult'].rho.min():.2f}")
m("CRhoCompasSzero", f"{ct[(ct.dataset == 'compas') & (ct.rule == 'S') & (ct.eta == 0)].rho.iloc[0]:.2f}")
m("CRhoCompasStwo", f"{ct[(ct.dataset == 'compas') & (ct.rule == 'S') & (ct.eta == 0.2)].rho.iloc[0]:.2f}")

# ---------------------------------------------------------------- D
D = rd("D_size.csv"); D = D[D.rule == "S"]
dm = D.groupby(["cls", "eta", "n"]).amb8.mean()
nfull = D.n.max()
m("DLinSmall", pct(dm[("linear", 0.0, 500)])); m("DLinFull", pct(dm[("linear", 0.0, nfull)]))
m("DGbSmall", pct(dm[("gb", 0.0, 500)])); m("DGbFull", pct(dm[("gb", 0.0, nfull)]))
m("DLinFullNoisy", pct(dm[("linear", 0.2, nfull)]))
m("DTreeFull", pct(dm[("tree8", 0.0, nfull)])); m("DTreeFullNoisy", pct(dm[("tree8", 0.2, nfull)]))
m("DTreeSmall", pct(dm[("tree8", 0.0, 500)])); m("DTreeSmallNoisy", pct(dm[("tree8", 0.2, 500)]))

# ---------------------------------------------------------------- E
E = rd("E_decomp_summary.csv")
El = E[(E.kind == "label")]
within = El[(El.scope != "all")]
m("EDataShareRange", f"{100 * within.S_data.min():.0f}--{100 * within.S_data.max():.0f}\\%")
m("EHparamRange", f"{100 * within.S_hparam.min():.0f}--{100 * within.S_hparam.max():.0f}\\%")
m("EHparamTotalMax", pct(within.T_hparam.max(), 0))
m("ESeedMax", pct(within.S_seed.max(), 1))
alls = El[El.scope == "all"]
m("EClassShare", f"{100 * alls.S_class.min():.0f}--{100 * alls.S_class.max():.0f}\\%")
m("EDataAll", f"{100 * alls.S_data.min():.0f}--{100 * alls.S_data.max():.0f}\\%")
v0 = alls[alls.eta == 0].mean_var.iloc[0]; v2 = alls[alls.eta == 0.2].mean_var.iloc[0]
m("EVarIncrease", pct(v2 / v0 - 1, 0))

# ---------------------------------------------------------------- feature interactions (Linear+int. vs Linear)
I_ = rd("B_interaction.csv").set_index(["dataset", "noise", "rule", "metric"])
ig = lambda ds, nz, rule, met, col: I_.loc[(ds, nz, rule, met), col]
for ds, nm in (("compas", "Compas"), ("adult", "Adult")):
    m(f"Int{nm}Szero", f"{100 * ig(ds, 'sym00', 'S', 'amb8', 'linear'):.1f}\\% to {100 * ig(ds, 'sym00', 'S', 'amb8', 'linear_int'):.1f}\\%")
    m(f"Int{nm}SzeroDiff", f"{100 * ig(ds, 'sym00', 'S', 'amb8', 'diff'):.1f}")
    m(f"Int{nm}SzeroLo", f"{100 * ig(ds, 'sym00', 'S', 'amb8', 'lo'):.1f}")
    m(f"Int{nm}SzeroHi", f"{100 * ig(ds, 'sym00', 'S', 'amb8', 'hi'):.1f}")
    m(f"Int{nm}Err", f"{100 * ig(ds, 'sym00', 'S', 'test_err', 'linear'):.1f}\\% and {100 * ig(ds, 'sym00', 'S', 'test_err', 'linear_int'):.1f}\\%")
    m(f"Int{nm}ErrP", f"{ig(ds, 'sym00', 'S', 'test_err', 'p'):.2f}")
    m(f"Int{nm}SthreeDiff", f"{100 * ig(ds, 'sym30', 'S', 'amb8', 'diff'):.1f}")
    m(f"Int{nm}Cthree", f"{100 * ig(ds, 'sym30', 'C', 'amb8', 'linear'):.1f}\\% for Linear and {100 * ig(ds, 'sym30', 'C', 'amb8', 'linear_int'):.1f}\\% for Linear+int.")
    m(f"Int{nm}CthreeDiff", f"{100 * ig(ds, 'sym30', 'C', 'amb8', 'diff'):+.1f}".replace("-", "$-$"))
    m(f"Int{nm}CthreeMembers", f"{ig(ds, 'sym30', 'C', 'n_members', 'linear_int'):.1f}")
m("IntCompasSzeroSig", "significant" if ig("compas", "sym00", "S", "amb8", "lo") > 0 else "not significant")
m("IntAdultSzeroSig", "significant" if ig("adult", "sym00", "S", "amb8", "lo") > 0 else "not significant")
m("IntCompasSthreeSig", "significant" if ig("compas", "sym30", "S", "amb8", "lo") > 0 else "not significant")
m("IntAdultSthreeSig", "significant" if ig("adult", "sym30", "S", "amb8", "lo") > 0 else "not significant")
# ---------------------------------------------------------------- F
F = rd("F_gaps.csv"); A_ = rd("F_absgap.csv"); fd = rd("F_direction.csv")
f0 = F[F.noise == "sym00"]
# Text and Table F both use the signed mean over the six model types (group minus reference).
# The mean of absolute gaps is larger when model types disagree in sign; it is quoted separately.
sm_ = f0.groupby(["dataset", "a"])[["coef_raw", "coef_geo", "coef_full", "cem_gap"]].mean().mul(100)
ab = A_[A_.noise == "sym00"].set_index(["dataset", "a"])


def s1(x):
    v = round(float(x), 1)
    return "0.0" if v == 0 else f"{v:.1f}"


m("FCompasRaw", s1(sm_.loc[("compas", "African-American")].coef_raw))
m("FCompasGeo", s1(sm_.loc[("compas", "African-American")].coef_geo))
m("FCompasCEM", s1(sm_.loc[("compas", "African-American")].cem_gap))
m("FCompasGeoAbs", f"{ab.loc[('compas', 'African-American')].coef_geo:.1f}")
cg = f0[f0.dataset == "compas"]
m("FCompasRawRange", f"{100 * cg.gap.min():.1f}--{100 * cg.gap.max():.1f}")
m("FCompasMarginA", f"{cg.margin_a.mean():.3f}"); m("FCompasMarginB", f"{cg.margin_b.mean():.3f}")
m("FAdultRaceRaw", s1(abs(sm_.loc[("adult", "Black")].coef_raw)))
m("FAdultRaceGeo", s1(sm_.loc[("adult", "Black")].coef_geo))
m("FAdultSexRaw", s1(abs(sm_.loc[("adult", "Female")].coef_raw)))
m("FAdultSexGeo", s1(sm_.loc[("adult", "Female")].coef_geo))
ar = f0[(f0.dataset == "adult") & (f0.a == "Black")]
m("FAdultMarginA", f"{ar.margin_a.mean():.3f}"); m("FAdultMarginB", f"{ar.margin_b.mean():.3f}")
m("FGermanRaw", s1(sm_.loc[("german", "female")].coef_raw))
m("FGermanGeo", s1(sm_.loc[("german", "female")].coef_geo))
m("FGermanCEM", s1(sm_.loc[("german", "female")].cem_gap))
m("FGermanGeoAbs", f"{ab.loc[('german', 'female')].coef_geo:.1f}")
real = f0[f0.dataset != "synthetic"]
m("FDirectionReal", str(int(((real.margin_a < real.margin_b) == (real.gap > 0)).sum())))
meta = rd("F_meta.csv")
m("FMetaIsq", f"{meta[(meta.noise == 'sym00') & (meta.model == 'raw')].I2.iloc[0]:.2f}")

# --- F: which measure explains the gap (Oaxaca-Blinder, one term per measure)
Fa = rd("F_factors.csv"); Fa = Fa[Fa.noise == "sym00"].set_index(["dataset", "a"])
FAC = [("ob_margin", "Margin"), ("ob_density", "Density"), ("ob_labelmix", "Label mix"), ("ob_uniqueness", "Uniqueness")]
frows = []
for (ds, a), r_ in Fa.iterrows():
    short = {"African-American": "Afr.-Am.", "Black": "Black", "Female": "Female", "female": "Female", "B": "Group B"}
    left = r_.gap - sum(r_[c] for c, _ in FAC)
    frows.append(f"{DS[ds]}: {short.get(a, a)} & {sg(100 * r_.gap)} & " + " & ".join(sg(100 * r_[c]) for c, _ in FAC)
                 + f" & {sg(100 * left)} \\\\")
Fc = rd("F_factor_corr.csv")
cdu = Fc[(Fc.a == "density") & (Fc.b == "nn1")].spearman
cmm = Fc[(Fc.a == "lld") & (Fc.b == "margin")].spearman
m("FUniqCorrRange", f"{cdu.min():.1f}--{cdu.max():.1f}")
m("FMixMarginCorrRange", f"{abs(cmm).min():.1f}--{abs(cmm).max():.1f}")
m("FCompasMarginPts", s1(100 * Fa.loc[("compas", "African-American")].ob_margin))
m("FCompasUniqPts", s1(100 * Fa.loc[("compas", "African-American")].ob_uniqueness))
m("FCompasDensPts", s1(100 * Fa.loc[("compas", "African-American")].ob_density))
m("FCompasMixPts", s1(100 * Fa.loc[("compas", "African-American")].ob_labelmix))
m("FAdultRaceMarginPts", s1(100 * Fa.loc[("adult", "Black")].ob_margin))
m("FAdultSexMarginPts", s1(100 * Fa.loc[("adult", "Female")].ob_margin))
rl = Fa.loc[[i for i in Fa.index if i[0] in ("compas", "adult")]]
m("FUniqMaxReal", f"{100 * rl.ob_uniqueness.abs().max():.1f}")
m("FDensMaxReal", f"{100 * rl.ob_density.abs().max():.1f}")
m("FGermanDensPts", s1(100 * Fa.loc[("german", "female")].ob_density))
m("FGermanMarginPts", s1(100 * Fa.loc[("german", "female")].ob_margin))
m("FSynthDensPts", s1(100 * Fa.loc[("synthetic", "B")].ob_density))
open(os.path.join(OUT, "app_Ffactors.tex"), "w").write(r"""\begin{table}[H]
\caption{Which measure explains the group gap (\TolS, $\eta=0$, points, mean over 6 model types; Oaxaca-Blinder split with one term per measure). Margin is the distance to the decision boundary, Density the mean distance to the 10 nearest training points, Label mix the share of the minority label among those 10 points, and Uniqueness the distance to the single nearest training point together with the number of exact duplicates. ``Left'' is the part of the gap the four measures do not account for. Density and Uniqueness are strongly related (rank correlation \FUniqCorrRange), so they share credit; Label mix is related to Margin (\FMixMarginCorrRange).}
\label{tab:Ffactors}
\centering\small
\begin{tabular}{lrrrrrr}
\toprule
Group vs.\ ref. & Gap & Margin & Density & Label mix & Uniqueness & Left \\
\midrule
""" + "\n".join(frows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

rows = []
for (ds, a), g in f0.groupby(["dataset", "a"], sort=False):
    g = g.set_index("cls").loc[ORDER]
    short = {"African-American": "Afr.-Am.", "Black": "Black", "Female": "Female", "female": "Female", "B": "Group B"}
    lab = f"{DS[ds]}: {short.get(a, a)}"
    rows.append(f"{lab} & {int(g.n_a.iloc[0])}/{int(g.n_b.iloc[0])} & "
                f"{sg(100 * g.coef_raw.mean())} & {sg(100 * g.coef_geo.mean())} & {sg(100 * g.coef_full.mean())} & "
                f"{sg(100 * g.cem_gap.mean())} & {g.margin_a.mean():.2f}/{g.margin_b.mean():.2f} \\\\")
tabF = r"""\begin{table}[t]
\caption{Group gap in matched ambiguity (points, group minus reference, mean over 6 model types, \TolS, $\eta=0$): raw; controlling for geometry; also controlling for all features; matched within margin$\times$density deciles. Last column: mean margin of each group. Each person's outcome is averaged over the splits in which they were a test case, so raw gaps differ slightly from the per-split means.}
\label{tab:F}
\centering\scriptsize\setlength{\tabcolsep}{2.5pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lrrrrrr}
\toprule
Group vs.\ ref. & $n$ & Raw & +Geo & +All & CEM & Margin \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
open(os.path.join(OUT, "tab_F.tex"), "w").write(tabF.replace("Africa n-American", "African-Am."))

# ---------------------------------------------------------------- A (if available)
if os.path.exists(os.path.join(TAB, "A_summary.csv")):
    As = rd("A_summary.csv")
    rows = []
    for ds in ("compas", "german", "adult"):
        for _, r in As[As.dataset == ds].iterrows():
            rows.append(f"{DS[ds] if r.eps == 0.005 else ''} & {100 * r.eps:.1f} & {100 * r.S2:.1f} & {100 * r.S3:.1f} & "
                        f"{100 * r.S4:.1f} & {100 * r.S5:.1f} & {100 * r.union:.1f} & {100 * r.rec_S23:.0f}\\% \\\\")
        if ds != "adult":
            rows.append(r"\midrule")
    tabA = r"""\begin{table}[t]
\caption{Ambiguity (\%) of the same linear level set found by each sampler ($\eta=0$, training-error definition, mean of 5 splits). Last column: share of the union recovered by retraining (S1$\cup$S2).}
\label{tab:A}
\centering\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrrrrr}
\toprule
Data & $\eps$ & S1 & S2 & S3 & S4 & Union & Rec. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(OUT, "tab_A.tex"), "w").write(tabA)
    rec = As[As.eps == 0.01].rec_S23
    m("AsamplerRecovery", f"{100 * rec.min():.0f}--{100 * rec.max():.0f}\\%")
    a1 = As[As.eps == 0.01].set_index("dataset")
    for ds, key in (("compas", "Compas"), ("german", "German"), ("adult", "Adult")):
        m(f"AUnion{key}", pct(a1.loc[ds, "union"], 0)); m(f"ARetrain{key}", pct(a1.loc[ds, "S23"], 0))
        m(f"AWalk{key}", pct(a1.loc[ds, "S4"], 0)); m(f"AFlip{key}", pct(a1.loc[ds, "S5"], 0))
    ratio = (a1["union"] / a1["S23"])
    m("ARatioRange", f"{ratio.min():.1f}--{ratio.max():.1f}")
else:
    open(os.path.join(OUT, "tab_A.tex"), "w").write("")
    m("AsamplerRecovery", "[A pending]")

with open(os.path.join(OUT, "numbers.tex"), "w") as f:
    f.write("% Auto-generated by code/paper_numbers.py. Do not edit by hand.\n")
    for k, v in macros.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"wrote {len(macros)} macros")
for k, v in macros.items():
    print(f"  {k} = {v}")


# ================================================================ appendix tables
def write(name, body):
    open(os.path.join(OUT, name), "w").write(body)


# train- vs validation-defined level sets (Tol-O 1%)
dv = rd("B_train_vs_val_defn.csv")
rows = []
for ds in ("compas", "adult", "german", "synthetic"):
    for c in ("linear", "tree8", "rf", "gb"):
        g = dv[(dv.dataset == ds) & (dv.cls == c)].set_index(["noise", "defn"])
        cell = lambda nz, d, col: g.loc[(nz, d), col]
        rows.append(f"{DS[ds] if c == 'linear' else ''} & {CL[c]} & "
                    + " & ".join(f"{100 * cell(nz, d, 'amb8'):.1f}" for d in ("train", "val") for nz in ("sym00", "sym30"))
                    + " & " + " & ".join(f"{100 * cell('sym00', d, 'covers_best'):.0f}" for d in ("train", "val")) + r" \\")
write("app_defn.tex", r"""\begin{table}[H]
\caption{Training-error (Marx et al.) versus validation-error level sets, \TolO{} 1\%. Matched ambiguity (\%) at $\eta\in\{0,0.3\}$ and the share of splits (\%) whose level set contains the deployment-best model (lowest clean test error) at $\eta=0$.}
\label{tab:defn}
\centering\small
\begin{tabular}{llrrrrrr}
\toprule
& & \multicolumn{2}{c}{Train-defined} & \multicolumn{2}{c}{Val-defined} & \multicolumn{2}{c}{Covers best} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}
Data & Class & $\eta{=}0$ & $0.3$ & $0$ & $0.3$ & Train & Val \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

# artifact share
art = rd("B_artifact_share.csv")
rows = []
for ds in ("compas", "adult", "german", "synthetic"):
    g = art[art.dataset == ds].groupby("eps")[["rise_O", "rise_C", "removed_share"]].median()
    for e, r in g.iterrows():
        sh = "--" if np.isnan(r.removed_share) else f"{100 * r.removed_share:.0f}\\%"
        rows.append(f"{DS[ds] if e == 0.005 else ''} & {100 * e:.1f} & {r.rise_O:.1f} & {r.rise_C:.1f} & {sh} \\\\")
write("app_artifact.tex", r"""\begin{table}[H]
\caption{Rise in matched ambiguity from $\eta=0$ to $0.3$ (points) under \TolO{} and \TolC{} at the same $\eps$ on identical models, and the share of the \TolO{} rise removed by \TolC{} (medians over six classes). Shares above 100\% mean ambiguity under \TolC{} fell below its clean value, which happens when the clean-equivalent tolerance is smaller than the validation sampling error.}
\label{tab:artifact}
\centering\small
\begin{tabular}{lrrrr}
\toprule
Data & $\eps$ (\%) & Rise \TolO & Rise \TolC & Removed \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

# Lemma 1 check
th = rd("theory_lemma1.csv")
rows = [f"{DS[r.dataset]} & {r.eta_nom:.1f} & {100 * r.clean:.2f} & {100 * r.lemma:.2f} & {100 * r.obs:.2f} & {100 * r.abs_dev:.2f} \\\\"
        for r in th.itertuples() if r.eta_nom > 0]
write("app_theory.tex", r"""\begin{table}[H]
\caption{Check of \cref{lem:noise}: mean clean validation error, the value predicted by the lemma from the realized flip rate, the observed noisy validation error, and the mean absolute deviation over pools (all in \%).}
\label{tab:theory}
\centering\small
\begin{tabular}{lrrrrr}
\toprule
Data & $\eta$ & Clean & Lemma & Observed & $|$Dev.$|$ \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

# Decomposition full table
E = rd("E_decomp_summary.csv")
rows = []
for r in E[E.kind == "label"].itertuples():
    sc = "All classes" if r.scope == "all" else CL[r.scope]
    cls_ = "--" if np.isnan(r.S_class) else f"{100 * r.S_class:.0f}/{100 * r.T_class:.0f}"
    rows.append(f"{r.eta:.1f} & {sc} & {cls_} & {100 * r.S_data:.0f}/{100 * r.T_data:.0f} & "
                f"{100 * r.S_hparam:.0f}/{100 * r.T_hparam:.0f} & {100 * r.S_seed:.1f}/{100 * r.T_seed:.0f} & {r.mean_var:.3f} \\\\")
write("app_E.tex", r"""\begin{table}[H]
\caption{Variance decomposition of predicted labels on COMPAS: first-order / total shares (\%) per factor, and mean per-person label variance.}
\label{tab:E}
\centering\small
\begin{tabular}{llrrrrr}
\toprule
$\eta$ & Scope & Class & Data & Hyperparam. & Seed & Var. \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

# group-dependent noise
gn = rd("B_group_noise.csv")
rows = []
for ds in ("compas", "adult"):
    for c in ORDER:
        g = gn[(gn.dataset == ds) & (gn.cls == c)].set_index("noise")
        rows.append(f"{DS[ds] if c == 'linear' else ''} & {CL[c]} & " +
                    " & ".join(sg(g.loc[nz, 'gap8']) for nz in ("sym00", "sym10", "sym20", "grp")) + r" \\")
write("app_groupnoise.tex", r"""\begin{table}[H]
\caption{Group gap in matched ambiguity (points, \TolS) under symmetric noise and under group-dependent noise in which the disadvantaged group's labels flip at 0.2 and everyone else's at 0.1.}
\label{tab:grpnoise}
\centering\small
\begin{tabular}{llrrrr}
\toprule
Data & Class & $\eta{=}0$ & $0.1$ & $0.2$ & Group-dep. \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
print("appendix tables written")


# ================================================================ G
G = rd("G_summary.csv").set_index(["dataset", "eta", "cls", "fix"])
g = lambda ds, eta, c, f, col="amb8": G.loc[(ds, eta, c, f), col]
m("GCleanCompasGb", f"{g('compas', 0.2, 'gb', 'control'):.1f}\\% to {g('compas', 0.2, 'gb', 'M3'):.1f}\\%")
m("GCleanCompasTree", f"{g('compas', 0.2, 'tree8', 'control'):.1f}\\% to {g('compas', 0.2, 'tree8', 'M3'):.1f}\\%")
m("GCleanCompasLin", f"{g('compas', 0.2, 'linear', 'control'):.1f}\\% to {g('compas', 0.2, 'linear', 'M3'):.1f}\\%")
m("GCleanAdultTree", f"{g('adult', 0.2, 'tree8', 'control'):.1f}\\% to {g('adult', 0.2, 'tree8', 'M3'):.1f}\\%")
m("GCleanCompasGapLin", f"{g('compas', 0.2, 'linear', 'control', 'gap8'):.1f} to {g('compas', 0.2, 'linear', 'M3', 'gap8'):.1f}")
m("GBalCompasGapLin", f"{g('compas', 0.0, 'linear', 'control', 'gap8'):.1f} to {g('compas', 0.0, 'linear', 'M1', 'gap8'):.1f}")
m("GBalAdultTree", f"{g('adult', 0.0, 'tree8', 'control'):.1f}\\% to {g('adult', 0.0, 'tree8', 'M1'):.1f}\\%")
m("GBalAdultErrLin", f"{g('adult', 0.0, 'linear', 'control', 'test_err'):.1f}\\% to {g('adult', 0.0, 'linear', 'M1', 'test_err'):.1f}\\%")
m("GGrpCompasTree", f"{g('compas', 0.0, 'tree8', 'control'):.1f}\\% to {g('compas', 0.0, 'tree8', 'M2'):.1f}\\%")
Ab = rd("G_abstention_by_group.csv").set_index(["dataset", "eta", "cls"])
cab = Ab.loc[("compas", slice(None), slice(None)), "abstain"]
m("GAbstCompasRange", f"{cab.min():.0f}--{cab.max():.0f}\\%")
aab = Ab.loc[("adult", slice(None), slice(None)), "abstain"]
m("GAbstAdultRange", f"{aab.min():.1f}--{aab.max():.1f}\\%")
r = Ab.loc[("compas", 0.2, "tree8")]
m("GAbstCompasTreeAB", f"{r.abstain_a:.1f}\\% of African-American vs.\\ {r.abstain_b:.1f}\\% of Caucasian")
r = Ab.loc[("adult", 0.2, "tree8")]
m("GAbstAdultTreeAB", f"{r.abstain_a:.1f}\\% of Black vs.\\ {r.abstain_b:.1f}\\% of White")
E_ = rd("G_effects.csv")
sigM3 = E_[(E_.fix == "M3") & (E_.metric == "amb8") & (E_.hi < 0)]
m("GCleanSigCount", str(len(sigM3)))
amb_e = lambda fx: E_[(E_.fix == fx) & (E_.metric == "amb8")]
m("GCleanSigHolm", str(int((amb_e("M3").p_holm < 0.05).sum())))
err3 = E_[(E_.fix == "M3") & (E_.metric == "test_err")]
m("GCleanErrLower", str(int((err3["diff"] < 0).sum())))
m("GCleanErrMaxUp", f"{100 * err3['diff'].max():.1f}")
m("GBalCompasGapLinNoisy", f"{g('compas', 0.2, 'linear', 'control', 'gap8'):.1f} to {g('compas', 0.2, 'linear', 'M1', 'gap8'):.1f}")
m1a = amb_e("M1")[amb_e("M1").dataset == "adult"]
assert (m1a["diff"] > 0).all() and len(m1a) == 6, "text says class balancing raised Adult ambiguity in all six settings"
m("GBalAdultSig", str(int((m1a.lo > 0).sum())))
m2 = amb_e("M2")
m("GGrpUp", str(int((m2["diff"] > 0).sum())))
m("GGrpSig", str(int((m2.lo > 0).sum())))
# full appendix table
rows = []
FIX = {"control": "None", "M1": "Class bal.", "M2": "Grp$\\times$cls bal.", "M3": "Cleaning", "M4": "Sel. ens.",
       "M5": "Oversample", "M6": "Undersample", "M7": "No scaling", "M8": "Ordinal codes"}
for ds in ("compas", "adult"):
    for eta in (0.0, 0.2):
        for c in ("linear", "tree8", "gb"):
            for f in ("control", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"):
                if (ds, eta, c, f) not in G.index:
                    continue
                x = G.loc[(ds, eta, c, f)]
                lead = f"{DS[ds]} & {eta:.1f} & {CL[c]}" if f == "control" else " & & "
                rows.append(f"{lead} & {FIX[f]} & {x.amb8:.1f} & {x.test_err:.1f} & {sg(x.gap8)} & {x.abstain:.1f} \\\\")
            rows.append(r"\addlinespace[2pt]")
write("app_G.tex", r"""\begin{longtable}{llllrrrr}
\caption{All fixes, including the sampling and preprocessing variants (means over 5 splits, \TolS): matched ambiguity among people who receive a prediction, test error of $h_0$ (for M4: error on non-abstained people), group gap in ambiguity (points) and abstention (\%).}
\label{tab:Gfull}\\
\toprule
Data & $\eta$ & Class & Fix & Amb. & Err. & Gap & Abst. \\
\midrule
\endhead
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{longtable}\n")

# ---- sampling, preprocessing and who-gets-flagged additions
TAG = {"M1": "Bal", "M2": "Grp", "M3": "Clean", "M5": "Over", "M6": "Under", "M7": "NoScale", "M8": "Ord"}
for fx in ("M5", "M6", "M7", "M8"):
    x = amb_e(fx)
    m(f"G{TAG[fx]}N", str(len(x)))
    m(f"G{TAG[fx]}Up", str(int((x["diff"] > 0).sum())))
    m(f"G{TAG[fx]}SigUp", str(int((x.lo > 0).sum())))
    m(f"G{TAG[fx]}Down", str(int((x["diff"] < 0).sum())))
    m(f"G{TAG[fx]}SigDown", str(int((x.hi < 0).sum())))
    t = E_[(E_.fix == fx) & (E_.metric == "test_err")]
    m(f"G{TAG[fx]}ErrSigUp", str(int((t.lo > 0).sum())))
    m(f"G{TAG[fx]}ErrN", str(len(t)))
m("GMEightLin", f"{g('adult', 0.0, 'linear', 'control'):.1f}\\% to {g('adult', 0.0, 'linear', 'M8'):.1f}\\%")
m("GMEightLinErr", f"{g('adult', 0.0, 'linear', 'control', 'test_err'):.1f}\\% to {g('adult', 0.0, 'linear', 'M8', 'test_err'):.1f}\\%")
m("GMSixAdultTree", f"{g('adult', 0.0, 'tree8', 'control'):.1f}\\% to {g('adult', 0.0, 'tree8', 'M6'):.1f}\\%")
_sh = [1 - ab.loc[k].coef_geo / ab.loc[k].coef_raw for k in
       (("compas", "African-American"), ("adult", "Black"), ("adult", "Female"))]
m("FShrinkAbsLo", f"{100 * min(_sh):.0f}"); m("FShrinkAbsHi", f"{100 * max(_sh):.0f}")
_gc = gn[(gn.dataset == "compas") & (gn.noise == "sym00")].gap8
m("FCompasRawRangeSplit", f"{_gc.min():.1f}--{_gc.max():.1f}")
OV = rd("G_overlap.csv")
ovm = OV.groupby("fix")[["jaccard", "retained", "new_share"]].mean()
ovd = OV.groupby(["fix", "dataset"])[["jaccard", "retained"]].mean()
for fx in ("M1", "M2", "M3", "M5", "M6", "M7", "M8"):
    m(f"GOv{TAG[fx]}J", f"{ovm.loc[fx].jaccard:.2f}")
    m(f"GOv{TAG[fx]}New", f"{100 * ovm.loc[fx].new_share:.0f}\\%")
    m(f"GOv{TAG[fx]}Keep", f"{100 * ovm.loc[fx].retained:.0f}\\%")
m("GOvBalAdultJ", f"{ovd.loc[('M1', 'adult')].jaccard:.2f}")
m("GOvBalCompasJ", f"{ovd.loc[('M1', 'compas')].jaccard:.2f}")
m("GOvCleanAdultJ", f"{ovd.loc[('M3', 'adult')].jaccard:.2f}")
m("GOvCleanCompasJ", f"{ovd.loc[('M3', 'compas')].jaccard:.2f}")
OV = OV.assign(size=OV.retained / (1 - OV.new_share))
ovs = OV.groupby("fix")["size"].mean()
m("GOvCleanSize", f"{100 * ovs.loc['M3']:.0f}\\%")
m("GOvBalSize", f"{100 * ovs.loc['M1']:.0f}\\%")
ovrows = []
for fx in ("M1", "M2", "M3", "M5", "M6", "M7", "M8"):
    r = ovm.loc[fx]
    ovrows.append(f"{FIX[fx]} & {r.jaccard:.2f} & {100 * r.retained:.0f} & {100 * r.new_share:.0f} & {100 * ovs.loc[fx]:.0f} \\\\")
write("app_Goverlap.tex", r"""\begin{table}[t]
\caption{Do the same people stay flagged? For each fix, the people flagged as ambiguous (\TolS, by any model in the level set) are compared with those flagged in the control pool of the same split, noise level and model type. Columns: Jaccard overlap of the two flagged sets; share of the control's flagged people who are still flagged; share of the fix's flagged people who were not flagged in the control; number of people flagged after the fix as a share of the number flagged in the control. There is no baseline for two untreated pools that differ only in seed, so low overlap is not by itself evidence of movement. Means over datasets, noise levels, model types and splits.}
\label{tab:Goverlap}
\centering\small
\begin{tabular}{lrrrr}
\toprule
Fix & Jaccard & Still flagged (\%) & Newly flagged (\%) & Flagged vs.\ control (\%) \\
\midrule
""" + "\n".join(ovrows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

def _compas_exact_text():
    """COMPAS side check of the exact solver (code/exact_compas_pilot.py)."""
    p = os.path.join(TAB, "A_compas_exact.csv")
    if not os.path.exists(p):
        return ""
    c = pd.read_csv(p)
    k = lambda v: f"{int(v):,}".replace(",", "{,}")  # LaTeX-safe thousands separator
    return (f"On COMPAS (split 0, {k(c.n_train.iloc[0])} training rows, the first {len(c)} test people, "
            f"{int(c.time_limit.iloc[0])} seconds each) the incumbents made {k(c.best_errors.min())}--{k(c.best_errors.max())} "
            f"training errors, all above the baseline's {k(c.baseline_errors.iloc[0])}, and the lower bounds were only "
            f"{k(c.lower_bound.min())}--{k(c.lower_bound.max())}, so nothing could be certified on either dataset. ")


p_ex = os.path.join(TAB, "A_german_exact.csv")
if os.path.exists(p_ex):
    ex = rd("A_german_exact.csv").iloc[0]
    m("AppExactText", (
        f"We ran the FlipMIP of \\citet{{marx2020predictive}} (Eq.~4) with HiGHS on German Credit, split 0, for the first "
        f"{int(ex.n_people)} test people with a 30-second limit each. Features were the same standardized and one-hot "
        f"features used by the logistic baseline (57 columns, 700 training rows); the baseline makes {int(ex.baseline_errors)} training errors. "
        f"For every person the solver found a linear classifier that flips their prediction while making only "
        f"{int(ex.min_best)}--{int(ex.max_best)} training errors (median {ex.median_best:.0f}), far \\emph{{fewer}} than the baseline "
        f"({100 * ex.share_below_baseline:.0f}\\% of people). With a logistic baseline the training-error level set therefore contains much "
        f"better 0--1 classifiers, and every person is ambiguous at any $\\epsilon\\ge 0$: in 57 dimensions with 700 rows the 0--1 class "
        f"overfits the training data. The solver's lower bounds stayed near zero (median {ex.median_lower_bound:.0f}). " +
        _compas_exact_text() +
        f"Marx et al.\\ used a commercial solver with up to 6 hours per program; certifying exact ambiguity "
        f"at our scale needs comparable resources."))
with open(os.path.join(OUT, "numbers.tex"), "w") as f:
    f.write("% Auto-generated by code/paper_numbers.py. Do not edit by hand.\n")
    for k, v in macros.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print("G macros written", len(macros))

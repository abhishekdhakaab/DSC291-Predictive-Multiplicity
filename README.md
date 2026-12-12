# Where Does Predictive Multiplicity Come From?

This project extends Marx, Calmon & Ustun (ICML 2020), *Predictive Multiplicity in Classification*. It asks what causes equally accurate models to give the same person different predictions: label noise, data, model class or training randomness. It also asks who bears this disagreement, and which fixes help.

- **Paper (ICML 2024 format):** the LaTeX sources and compiled `main.pdf` are in the separate `paper/` folder of the submission.
- **Code:** `code/`
- **Results:** `results/tables/*.csv`, `results/figures/*.pdf`, `results/logs/`. The raw per-model predictions (about 270 MB) are not in the repository; `code/run_all.sh` regenerates them.

## Course project option

This is Paper 8 (Marx, Calmon & Ustun, *Predictive Multiplicity in Classification*) with both of its suggested directions:

- *Is multiplicity driven by data or model class?* Experiments B (label noise), C (flexibility), D (data size), E (variance sources) and the interaction-feature linear model.
- *What determines who bears multiplicity?* Experiment F (boundary distance, data density, label mix, group membership) and Experiment G (class balancing, over/undersampling, scaling and encoding changes, cleaning, selective ensembles, and whether the same people stay flagged). Individual-level ambiguity is computed on COMPAS, Adult and German Credit.

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r code/requirements.txt
export PY=$PWD/.venv/bin/python
brew install tectonic          # optional: only needed to rebuild the paper PDF
code/run_all.sh                # download data, run all experiments, rebuild tables and figures
```

The full run takes about 1.5–2 hours on a 10-core laptop CPU, and no GPU is needed. Every script skips cells whose results already exist, so an interrupted run resumes where it stopped. The numbers and LaTeX tables for the paper are written to `results/paper_inputs/`. If the paper folder sits next to this one (`../paper`), `run_all.sh` also copies them there and rebuilds the PDF.

## Code map

| File | What it does |
|---|---|
| `data.py` | Loaders for COMPAS (6,172 rows), German Credit (1,000), Adult (45,222) and synthetic data (20,000). Every dataset is used in full. 70/15/15 splits stratified by label × group. |
| `models.py` | Six model classes, their hyperparameter grids, and pool construction (seeds, hyperparameters, bootstrap). |
| `noise.py` | Symmetric and group-dependent label noise, and the three tolerance rules: Tol-O (observed), Tol-C (clean-equivalent), Tol-S (statistical). |
| `measures.py` | Level set, ambiguity, discrepancy, matched-count ambiguity, viable prediction range, churn. |
| `experiments.py` | Experiments B (noise × class × tolerance), C (tree depth), D (data size), E (crossed variance decomposition). |
| `exp_A.py`, `exact.py` | Experiment A: sampler validity for linear models (hyperparameter search, bootstrap, weight-space walk, per-person flip retraining), plus the FlipMIP exact check on the synthetic data. |
| `exact_compas_pilot.py` | Runs the same exact check on 4 COMPAS test people (60 s each) and writes `results/tables/A_compas_exact.csv`, as a side check on the solver result. |
| `exp_G.py` | Experiment G: eight fixes (class balancing, group×class balancing, confident-learning cleaning, selective ensembles, over- and undersampling, no feature scaling, ordinal category codes) and who is flagged after each (`results/tables/G_overlap.csv`). |
| `analyze.py` | Builds all tables and figures. Experiment F (who bears it: geometry regressions, Oaxaca-Blinder decomposition, coarsened exact matching, meta-analysis) is here. |
| `paper_numbers.py` | Writes every number quoted in the paper (`numbers.tex`) and the LaTeX tables to `results/paper_inputs/`, so the paper always matches the results. |

## Main findings

1. Retraining-based samplers recover only about 14–45% of the ambiguity found by direct per-person search, so most reported numbers are loose lower bounds.
2. A fixed error tolerance widens in clean terms under label noise (by a factor of 1/(1−2η)). Correcting for this removes part of the noise-driven rise in ambiguity, but only a few of the per-model differences are individually significant.
3. On COMPAS, the training sample, not the random seed, is the dominant source of prediction variance for the four model types tested.
4. Group gaps in ambiguity follow distance to the decision boundary. On Adult the gap even reverses sign.
5. Label cleaning is the best fix that still gives everyone a prediction. Selective ensembles remove ambiguity only by abstaining, and the abstentions fall disproportionately on the group nearer the boundary. Balancing fixes can raise ambiguity.

## Deviations from the project plan

These deviations are not described in the paper, which has no appendix:

- Level sets are defined on noisy validation error, not training error.
- Noise is applied to both the training and validation labels.
- Exact integer programs could not certify bounds with the free HiGHS solver, on synthetic data or on the 4 COMPAS people tried.
- Neural networks, the ACS datasets and instance-dependent noise were dropped.
- With 5 splits, a Wilcoxon test cannot reach p < 0.05, so corrected t-tests are used instead.

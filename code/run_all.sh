#!/bin/bash
# Full pipeline: data -> experiments -> tables/figures -> numbers and tables for the paper.
# One math thread per worker; joblib parallelises across models.
# If a sibling folder ../../paper (the LaTeX sources) exists, the figures, numbers and
# tables are copied there and the PDF is rebuilt with tectonic.
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PY=${PY:-python3}
mkdir -p ../results/logs
[ -f ../data/raw/adult.test ] || ./download_data.sh
$PY -u experiments.py B C D E               > ../results/logs/run_BCDE.log 2>&1
$PY -u exp_G.py                             > ../results/logs/run_G.log 2>&1
$PY -u exp_A.py compas german adult exact   > ../results/logs/run_A.log 2>&1
$PY -u exact_compas_pilot.py                > ../results/logs/run_A_compas_exact.log 2>&1
$PY analyze.py                              > ../results/logs/analyze.log 2>&1
$PY paper_numbers.py                        > ../results/logs/paper_numbers.log 2>&1
echo "done: results/tables, results/figures, results/paper_inputs"
if [ -d ../../paper ]; then
  cp ../results/figures/*.pdf ../../paper/figures/
  cp ../results/paper_inputs/numbers.tex ../results/paper_inputs/tab_A.tex ../results/paper_inputs/tab_B.tex \
     ../results/paper_inputs/tab_F.tex ../../paper/
  sed -i.bak 's/\\centering\\small$/\\centering\\footnotesize/' ../../paper/tab_B.tex && rm -f ../../paper/tab_B.tex.bak
  (cd ../../paper && tectonic -X compile main.tex)
  echo "done: paper/main.pdf"
fi

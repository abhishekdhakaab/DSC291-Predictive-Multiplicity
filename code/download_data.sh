#!/bin/bash
# Downloads the three public datasets into data/raw (each used in full).
set -e
D="$(dirname "$0")/../data/raw"; mkdir -p "$D"; cd "$D"
curl -sSfL -o compas-scores-two-years.csv https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv
curl -sSfL -o german.data https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data
curl -sSfL -o adult.data  https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data
curl -sSfL -o adult.test  https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test
wc -l *

#!/bin/bash
set -eu
cd "$(dirname "$0")"
: "${ADADIP_DATA:?Set ADADIP_DATA to the authorised extract folder}"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for SITE in 0 1; do
 export SITE
 for MASK_SEED in 713 714 715 716 717; do
  export MASK_SEED
  python3 experiment.py
 done
done
python3 report.py
python3 figure.py

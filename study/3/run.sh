#!/bin/bash
set -eu
cd "$(dirname "$0")"
: "${ADADIP_DATA:?Specify the original extract directory as an absolute path}"
export ADADIP_OUT="$PWD/results" OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p results paper
python3 reproduce.py --data "$ADADIP_DATA" --out rerun
for mod in europe bench hospital update check charts; do python3 "$mod.py"; done

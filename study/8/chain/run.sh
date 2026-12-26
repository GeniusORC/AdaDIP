#!/bin/sh
set -eu
if [ -d /opt/homebrew/lib/python3.14/site-packages/sklearn/.dylibs ]; then export DYLD_LIBRARY_PATH=/opt/homebrew/lib/python3.14/site-packages/sklearn/.dylibs; fi
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
SITE=0 python3 experiment.py
SITE=1 python3 experiment.py
python3 report.py
python3 figure.py

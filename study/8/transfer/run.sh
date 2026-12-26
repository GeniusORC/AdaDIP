#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
if [ -d /opt/homebrew/lib/python3.14/site-packages/sklearn/.dylibs ]; then
  export DYLD_LIBRARY_PATH=/opt/homebrew/lib/python3.14/site-packages/sklearn/.dylibs
fi
PYTHON=${PYTHON:-../../../.env/bin/python}
"$PYTHON" transfer.py
"$PYTHON" report.py

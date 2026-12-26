set -eu
cd "$(dirname "$0")"
for y in 2022 2023 2024; do python3 run.py "$y" > "$y.log"; done
python3 check.py

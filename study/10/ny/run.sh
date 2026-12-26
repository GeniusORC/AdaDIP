set -eu
cd "$(dirname "$0")"
for y in 2022 2023 2024; do
 python3 rolling.py "$y" > "$y.log"
done
grep -hE '^[0-9a-f]{64} ' 202?.log | sort -u > inputs.sha256
python3 verify.py

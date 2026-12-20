"""Offline AdaDIP analysis and comparison with the archived aggregate outputs."""
from pathlib import Path
import argparse, hashlib, os, subprocess, sys
import pandas as pd

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--data', required=True, type=Path)
parser.add_argument('--out', required=True, type=Path)
args = parser.parse_args()
data, out = args.data.resolve(), args.out.resolve()
if out.exists() and any(out.iterdir()):
    parser.error('Choose an empty output directory')
for line in (root/'inputs.sha256').read_text().splitlines():
    digest, name = line.split()
    with (data/name).open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest() != digest:
            raise ValueError('Extract differs from the reference input: '+name)
for module in ('ny','external'):
    dest = out/module
    dest.mkdir(parents=True)
    env = dict(os.environ, ADADIP_DATA=str(data), ADADIP_OUT=str(dest))
    subprocess.run([sys.executable, str(root/module/'run.py')],env=env,check=True)
    expected = root/'expected'/module
    for ref in sorted(expected.glob('*.csv')):
        pd.testing.assert_frame_equal(pd.read_csv(ref),pd.read_csv(dest/ref.name),
                                      check_exact=False,rtol=1e-9,atol=1e-9)
        print('Verified',module,ref.name)
subprocess.run([sys.executable,str(root/'plot.py'),str(out)],check=True)

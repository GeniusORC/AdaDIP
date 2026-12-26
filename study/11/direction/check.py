import pandas as pd, numpy as np
from pathlib import Path
x=pd.concat(pd.read_csv(f'results{y}.csv') for y in (2022,2023,2024))
z=x.query("pop=='training' and comparator=='Frozen'").pivot(index=['testyear','rule','revisions'],columns='metric',values='estimate')
z.to_csv('summary.csv')
assert len(z)==27
if Path('../../Extension/ny/summary.csv').exists():
 orig=pd.read_csv('../../Extension/ny/summary.csv').set_index(['testyear','rule','revisions'])
 for name in ['Joint60','Frozen','MAE60','Guarded','EligibleAll','Shrink']:
  for key in ['MAE','sn','other','gap']:
   np.testing.assert_allclose(z.xs(name,level='rule')[key],orig.xs(name,level='rule')[key],atol=1e-9,rtol=0)

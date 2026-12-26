import pandas as pd, numpy as np
from pathlib import Path
x=pd.concat([pd.read_csv(f'year{y}.csv').assign(year=y) for y in range(2022,2025)])
assert len(x)==180
p=Path('../../Extension/cai/comparisons.csv')
if p.exists():np.testing.assert_allclose(x[x.year==2023].drop(columns='year').select_dtypes('number'), pd.read_csv(p).select_dtypes('number'))
x.to_csv('pooled.csv',index=False)
print(x.query('metric=="MAE" and update=="Joint60"').round(2).to_string(index=False))

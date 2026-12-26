import pandas as pd, numpy as np
from pathlib import Path
r=pd.concat([pd.read_csv(f'results{year}.csv') for year in (2022,2023,2024)],ignore_index=True)
assert np.isfinite(r.select_dtypes('number')).all().all()
s=r.query('pop=="training" and comparator=="Frozen"').pivot(index=['testyear','rule','revisions','n','hospitals'],columns='metric',values='estimate').reset_index()
s.to_csv('summary.csv',index=False)
print(s[s.rule.isin(['Joint60','Frozen','MAE60','Shrink','Volume60','Drift60'])].round(3).to_string(index=False))
print(r.query('pop=="training" and rule=="Joint60" and comparator in ["MAE60","Frozen"] and metric=="gap"')[['testyear','comparator','delta','lo','hi']].round(3))
old=Path('../../Followup/year/results.csv')
if old.exists():
 z=pd.read_csv(old).replace({'seen2021':'training'})
 j=r[r.testyear==2023].merge(z,on=['pop','rule','comparator','metric'],validate='1:1')
 assert len(j)==len(z)
 for k in ['estimate','delta','lo','hi']: np.testing.assert_allclose(j[k+'_x'],j[k+'_y'],atol=1e-9)
 print('All original 2023 contrasts match')

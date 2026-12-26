import pandas as pd,numpy as np
x=pd.read_csv('draws.csv')
keys=['design','country','pct','repeat','model']
assert len(x)==24*6*5*32 and not x.duplicated(keys).any()
z=pd.read_csv('original.csv')
j=x.merge(z,on=keys,validate='1:1')
assert len(j)==24*6*5*8 and np.allclose(j.MAE_x,j.MAE_y,rtol=0,atol=1e-8)
t=x.groupby(['pct','country','model']).MAE.mean().unstack()
t.to_csv('blend_countries.csv')
m=t.groupby(level=0).mean().T
print(m.round(4))
m.to_csv('means.csv')
rng=np.random.default_rng(7741)
idx=rng.integers(24,size=(20000,24))
rows=[]
for pct,g in t.groupby(level=0):
 for base in ['AdaDIP','LightGBM','Age','Static']:
  for comp in [base,'Local '+base,'Equal '+base,'10 Age','10 LightGBM','10 AdaDIP','Intercept '+base]:
   d=(g['10 '+base]-g[comp]).values
   rows.append([pct,base,comp,d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),sum(d<0)])
pd.DataFrame(rows,columns='pct method comparator delta lo hi wins'.split()).to_csv('contrasts.csv',index=False)

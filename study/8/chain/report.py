import itertools
import pandas as pd
import numpy as np
mods=['M1','M2','M3','M4']
idx=['maskseed','seed']
outputs=['MAE','gap','sn','other','updates','affected']
for prefix in ['case','site']:
 d=pd.read_csv(prefix+'_splits.csv')
 assert len(d)==1600 and not d.duplicated(idx+mods).any() and d.notna().all().all()
 assert np.allclose(d.sn-d.other,d.gap)
 cells=d.groupby(mods)[outputs].mean()
 cells.to_csv(prefix+'_cells.csv')
 print(prefix,cells.round(2))
 results=[]
 def record(name,delta):
  for var in outputs[:4]:
   z=delta[var]
   results.append([name,var,z.mean(),z.min(),z.max(),(z<0).sum()])
 paired=d.set_index(idx).sort_index()
 for n in range(1,5):
  for combo in itertools.combinations(mods,n):
   weight=(2*paired[list(combo)]-1).prod(axis=1)/(2**(4-n))
   record(' x '.join(combo),paired[outputs].mul(weight,axis=0).groupby(level=idx).sum())
 for m in mods:
  fixed=[j for j in mods if j!=m]
  full=paired[paired[mods].sum(axis=1)==4]
  omit=paired[(paired[fixed].sum(axis=1)==3)&(paired[m]==0)]
  record('full minus no '+m,full[outputs]-omit[outputs])
 record('full minus none',full[outputs]-paired[paired[mods].sum(axis=1)==0][outputs])
 record('full minus calibrated static with recovery',full[outputs]-paired[(paired.M1==1)&(paired.M2==0)&(paired.M3==1)&(paired.M4==0)][outputs])
 z=pd.DataFrame(results,columns=['contrast','metric','mean','min','max','negative_in_100'])
 z.to_csv(prefix+'_effects.csv',index=False)
 print(z[z.metric=='MAE'].round(2).to_string(index=False))

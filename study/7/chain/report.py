import pandas as pd,numpy as np
r=pd.concat([pd.read_csv('splits%d.csv'%i).assign(draw=i) for i in range(713,718)])
keys=['mask','M1','M2','M3','M4']
assert len(r)==8000 and not r.duplicated(keys+['seed','draw']).any() and r.n.eq(13085).all()
s=r.groupby(keys)[['MAE','gap','updates','affected']].mean()
s.to_csv('all.csv')
a=r.query('mask==0.2').set_index(keys[1:]).sort_index()
def val(k):
 q=a.loc[k].reset_index().set_index(['draw','seed']).sort_index()
 assert len(q)==100
 return q
full=val((1,1,1,'guarded'))
rows=[]
for k in [(0,0,0,'frozen'),(0,1,1,'guarded'),(1,0,1,'guarded'),(1,1,0,'guarded')]+[(1,1,1,x) for x in ['replace','threshold','frozen','shrink','guarded']]:
 q=val(k);diff=q.MAE-full.MAE
 rows.append([*k,q.MAE.mean(),q.gap.mean(),q.updates.mean(),q.affected.mean()*100,diff.mean(),diff.min(),diff.max(),(diff>0).sum()])
z=pd.DataFrame(rows,columns='M1 M2 M3 M4 MAE gap updates percent delta min max higher'.split())
z.to_csv('contrasts.csv',index=False)
print(z.round(2).to_string(index=False));print(s.reset_index().query('M2==1 and M3==1 and M4=="guarded"').round(2))
h=pd.concat([pd.read_csv('sitesplits%d.csv'%i).assign(draw=i) for i in range(713,718)])
assert len(h)==8000 and not h.isna().any().any()
j=h.groupby(keys)[['MAE','gap','updates','affected']].mean()
j.to_csv('site_all.csv')
print(j.loc[(.2,1,1,1)])

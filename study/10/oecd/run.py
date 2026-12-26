"""Rolling diagnosis-level catalogue checks. External file path as first argument."""
import pandas as pd, numpy as np,sys,hashlib
from pathlib import Path
src=Path(sys.argv[1]) if len(sys.argv)>1 else Path('../../Final/OECD/full.csv')
assert hashlib.sha256(src.read_bytes()).hexdigest()=='c8409cfb231a39d9be32a00d260c58589c47c4169def473872d7fa2a5c20cb5c'
d=pd.read_csv(src,low_memory=False)
assert set(d.UNIT_MEASURE)=={'D'} and not d.duplicated(['REF_AREA','DIAGNOSTIC_TYPE','TIME_PERIOD']).any()
eu=set('AUT BEL CHE CYP CZE DEU ESP FIN FRA HRV HUN IRL ISL ITA LTU LVA MLT NLD NOR POL PRT ROU SRB SWE SVN SVK'.split())
d=d[d.DIAGNOSTIC_TYPE.str.fullmatch(r'DICD[A-Z]\d{3}')&~d.DIAGNOSTIC_TYPE.str.endswith('00')&d.OBS_VALUE.between(.5,120)].copy()
d['flag']=d[['OBS_STATUS','OBS_STATUS2','OBS_STATUS3']].notna().any(axis=1)
rows=[]
for mode,frame in [('primary',d),('unflagged',d[~d.flag])]:
 for c,block in frame.groupby('REF_AREA'):
  a=block.pivot(index='DIAGNOSTIC_TYPE',columns='TIME_PERIOD',values='OBS_VALUE').reindex(columns=range(2010,2025)).sort_index()
  for y in range(2014,2025):
   hist=a.loc[:,y-4:y-2]
   n=hist.count(axis=1)
   eligible=(n>=1)&a[y-1].notna()
   x=a.loc[eligible]; n=n[eligible]
   if len(x)<50:continue
   old=hist.loc[eligible].mean(axis=1)
   change=(x[y-1]-old)/(n+1)
   assert len(x)==len(change)
   ix=np.arange(len(x)); rank=np.argsort(-change.abs().values,kind='stable')
   freq=np.argsort(-n.values,kind='stable')
   valid=x[y].notna()
   if valid.sum()<50:continue
   def log(method,cap,idx,delta=change):
    z=old.copy()
    z.iloc[idx]+=delta.iloc[idx]
    loss=(z-x[y]).abs()
    rows.append([mode,c,c not in eu,y,len(x),valid.sum(),method,cap,len(idx),int((z!=old).sum()),loss.mean()])
   log('frozen',0,ix[:0]);log('all',100,ix);log('replace',100,ix,x[y-1]-old)
   for pct in [5,60/929*100,10,25,50]:
    k=int(np.ceil(len(x)*pct/100))
    log('drift',pct,rank[:k]);log('frequency',pct,freq[:k])
    raw=x[y-1]-old
    log('top_replace',pct,np.argsort(-raw.abs().values,kind='stable')[:k],raw)
    u=(old-x[y]).abs().mean();v=(x[y-1]-x[y]).abs().mean()
    rows.append([mode,c,c not in eu,y,len(x),valid.sum(),'random_replace',pct,k,k*(raw!=0).mean(),u+(v-u)*k/len(x)])
    # Exact expectation over all uniformly sampled k-element sets.
    u=(old-x[y]).abs().mean();v=(old+change-x[y]).abs().mean()
    rows.append([mode,c,c not in eu,y,len(x),valid.sum(),'random',pct,k,k*(change!=0).mean(),u+(v-u)*k/len(x)])
r=pd.DataFrame(rows,columns='mode country outside test candidates observed method budget selected changed MAE'.split())
r.to_csv('windows.csv',index=False)
summ=[]
for mode in ['primary','unflagged']:
 for subset in ['all','outside','overlap']:
  f=r[r['mode']==mode]
  if subset!='all':f=f[f.outside==(subset=='outside')]
  tab=f.pivot(index=['country','test'],columns=['method','budget'],values='MAE')
  a=tab.groupby(level=0).mean()
  rng=np.random.default_rng(637)
  ix=rng.integers(0,len(a),(10000,len(a)))
  for m,b in a:
   row=[mode,subset,len(a),len(tab),int(f[f.method=='all'].observed.sum()),m,b,a[m,b].mean()]
   for ref in [('frozen',0),('all',100),('frequency',b),('random_replace' if m=='top_replace' else 'random',b)]:
    if ref not in a:row.extend([np.nan]*4);continue
    z=(a[m,b]-a[ref]).values
    row.extend([z.mean(),*np.percentile(z[ix].mean(1),[2.5,97.5]),int((z<0).sum())])
   summ.append(row)
  if mode=='primary' and subset=='outside':
   print(a[['all','frozen','drift']].round(4));print(tab.groupby(level=1).size())
out=pd.DataFrame(summ,columns='mode subset countries windows cells method pct MAE'.split()+[m+'_'+v for m in ['frozen','all','freq','random'] for v in ['delta','lower','upper','wins']])
out.to_csv('summary.csv',index=False)
print(out.query('method=="drift" and pct==10').round(4).to_string(index=False))

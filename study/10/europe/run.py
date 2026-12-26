import pandas as pd,numpy as np,os,hashlib
from pathlib import Path
root=Path(os.getenv('ADADIP_DATA','../../../../AdaDIP_NC_Complete_Submission_Master_Package-2/04_Datasets_OpenAccess'))
old=root/'cohort4_europe_eurostat_hlth_co_inpst.csv.gz'
for f,l in zip([Path('recent.gz'),old],open('inputs.sha256')):
 assert hashlib.sha256(f.read_bytes()).hexdigest()==l.split()[0]
h=pd.read_csv(old,low_memory=False).query("indic_he=='ALOS' and unit=='NR'")
keys=['geo','icd10','age','sex']
h=h.pivot(index=keys,columns='TIME_PERIOD',values='OBS_VALUE')
r=pd.read_csv('recent.gz',sep='\t',dtype=str,compression='gzip')
k=r.pop(r.columns[0]).str.split(',',expand=True)
k.columns='freq icd10 sex age hospcare unit geo'.split()
assert set(k.hospcare)=={'ALOS'} and set(k.unit)=={'NR'}
r.columns=r.columns.str.strip().astype(int)
r.index=pd.MultiIndex.from_frame(k[keys])
r=r.apply(lambda x:pd.to_numeric(x.str.split().str[0],errors='coerce'))
x=pd.concat([h,r],axis=1).reset_index()
x=x[x.geo.str.len().eq(2)&x.sex.isin(['F','M'])&x.age.isin(set(h.index.levels[2])-{'TOTAL','UNK'})&x.icd10.isin(h.index.levels[1].intersection(r.index.levels[1]))]
x=x[~x.icd10.isin('A-T_Z A-T_Z_XNB A_B C00-D48 D50-D89 H00-H59 S_T TOTAL'.split()) & x.icd10.str.len().gt(1)]
rows=[]
for year in range(2021,2025):
 for geo,d in x.groupby('geo'):
  v=d[[year-2,year-1,year]].to_numpy(float)
  eligible=((v>=.5)&(v<=120))
  ok=eligible[:,:2].all(1)
  if ok.sum()<500:continue
  b,u,t=v[ok].T
  valid=eligible[ok,2]
  if valid.sum()<500:continue
  g,c=pd.factorize(d.icd10.to_numpy()[ok],sort=True)
  count=lambda w:np.bincount(g,weights=w)
  n=np.bincount(g)
  drift=count(u)/count(b)-1
  shr=drift*n/(n+100)
  cap=int(np.ceil(60*len(n)/929))
  pred={'frozen':b,'latest':u,'average':(b+u)/2,'all':b*(1+shr[g])}
  for name,s in [('budget',np.clip(shr,-.3,.3)*(n>=15)),('matched',shr)]:
   gain=count(abs(u-b)-abs(u-b*(1+s[g])))
   keep=np.argsort(-gain,kind='stable')[:cap]
   shift=np.zeros(len(n))
   shift[keep]=s[keep]*(gain[keep]>0)
   pred[name]=b*(1+shift[g])
   if name=='budget':changes=np.count_nonzero(shift)
  rows.append([year,geo,len(b),valid.sum(),len(n),np.count_nonzero(shr),cap,changes,*[abs(p[valid]-t[valid]).mean() for p in pred.values()]])
z=pd.DataFrame(rows,columns='test geo prior n groups revised cap changed frozen latest average all budget matched'.split())
z.to_csv('results.csv',index=False)
print(z.groupby('test').agg({'geo':'count','n':'sum','groups':'mean','revised':'mean','changed':'mean',**{k:'mean' for k in pred}}).round(4).to_string())
print(z.geo.nunique(),z.n.sum(),z.query("test==2024").geo.tolist())
rng=np.random.default_rng(47)
a=[]
for y in (2021,2022,2023,2024,'macro'):
 q=z.groupby('geo').mean() if y=='macro' else z[z.test==y]
 idx=rng.integers(len(q),size=(20000,len(q)))
 for c in ['frozen','all','average','latest']:
  d=(q.budget-q[c]).to_numpy()
  a.append([y,len(q),c,(d<0).sum(),d.mean(),*np.quantile(d[idx].mean(1),[.025,.975])])
m=pd.DataFrame(a,columns='test countries comparator wins mean lo hi'.split())
m.to_csv('paired.csv',index=False)
print(m.tail(8))

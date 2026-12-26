"""Exploratory patient-partition revision analysis. Only aggregate data saved."""
from pathlib import Path
import os, io, hashlib, zipfile
import pandas as pd
import numpy as np
out=Path(__file__).resolve().parent
root=Path(os.environ.get('ADADIP_DATA',out.parents[3]/'AdaDIP_NC_Complete_Submission_Master_Package-2/04_Datasets_OpenAccess'))
raw=root/'cohort2_us_uci_130_hospitals.zip'
assert hashlib.sha256(raw.read_bytes()).hexdigest()=='f82ac129da2ddd2299391ff6fbae3a6a58b3edcf59ac9d7bd480c00fe453112a'
with zipfile.ZipFile(raw) as f:
    d=pd.read_csv(io.BytesIO(f.read('diabetic_data.csv')),usecols=['patient_nbr','diag_1','age','gender','time_in_hospital'],na_values=['?'])
d=d.dropna()
d=d[d.gender.isin(['Male','Female'])].reset_index(drop=True)
zpath=root/'cohort5_china_zigong_sichuan_dat.csv'
assert hashlib.sha256(zpath.read_bytes()).hexdigest()=='f2be23eeaf2e6f457512ad7653f6ce98a87ac23376596eef6d3bf46e4f311ae8'
z=pd.read_csv(zpath)
assert z['inpatient.number'].is_unique
rows=[]; result=[]
def evaluate(name,idv,keys,y):
    assert (y>0).all() and np.isfinite(y).all()
    pid,people=pd.factorize(idv,sort=True)
    g,groups=pd.factorize(keys,sort=True)
    N=len(groups)
    fold=np.empty(len(people),int)
    for i,index in enumerate(np.array_split(np.random.default_rng(1541).permutation(len(people)),5)):
        fold[index]=i
    loss={};changes={}
    for i in range(5):
        h=fold[pid]==i;u=fold[pid]==(i+1)%5;t=~(h|u)
        assert not (h&u).any() and len(set(pid[t])|set(pid[h])|set(pid[u]))==sum(len(set(pid[k])) for k in (t,h,u))
        count=lambda k,w=None:np.bincount(g[k],weights=w,minlength=N)
        base=(count(t,y[t])+10*y[t].mean())/(count(t)+10)
        n=count(u)
        ratio=count(u,y[u])/np.maximum(1,n*base)
        shift=(ratio-1)*n/(n+100)
        candidate=np.clip(shift,-.30,.30)*(n>=15)
        p=base[g[u]]
        gain=count(u,np.abs(y[u]-p)-np.abs(y[u]-p*(1+candidate[g[u]])))
        cap=int(np.ceil((n>0).sum()*60/929))
        # Fixed diagnosis-group medians are a loss-matched comparator, with global fallback.
        med=pd.Series(y[t]).groupby(g[t]).median().reindex(range(N),fill_value=np.median(y[t])).to_numpy()
        rules={'Frozen':shift*0,'Shrink':shift,'Eligible':candidate,'Median':shift*0}
        for k,score in [('Volume',n),('Gain',gain)]:
            take=np.argsort(-score,kind='stable')[:cap]
            chosen=np.zeros(N)
            chosen[take]=candidate[take]*(score[take]>0)
            rules[k]=chosen
        for k,a in rules.items():
            baseline=med if k=='Median' else base
            err=np.abs(y[h]-baseline[g[h]]*(1+a[g[h]]))
            loss.setdefault(k,np.full(len(y),np.nan))[h]=err
            changes.setdefault(k,[]).append(np.count_nonzero(a))
            rows.append([name,i,t.sum(),u.sum(),h.sum(),(n>0).sum(),cap,k,np.count_nonzero(a),err.mean()])
    l=pd.DataFrame(loss)
    assert np.isfinite(l.values).all()
    agg=np.column_stack([np.bincount(pid,weights=w) for w in (l.values-l[['Gain']].values).T])
    n=np.bincount(pid)
    rng=np.random.default_rng(7450)
    boot=[]
    for i in range(2000):
        w=np.bincount(rng.integers(len(n),size=len(n)),minlength=len(n))
        boot.append((w@agg)/(w@n))
    for j,k in enumerate(l):
        result.append([name,len(y),len(n),k,np.mean(changes[k]),l[k].mean(),l[k].mean()-l.Gain.mean(),*np.percentile(np.array(boot)[:,j],[2.5,97.5])])
age=d.age.str.extract(r'(\d+)')[0].astype(float).to_numpy()+5
evaluate('UCI',d.patient_nbr,d.diag_1.str.split('.').str[0]+'|'+np.digitize(age,[15,65,80]).astype(str),d.time_in_hospital.to_numpy(float))
evaluate('Zigong',z['inpatient.number'],z['type.of.heart.failure']+'|'+z['NYHA.cardiac.function.classification'],z.dischargeDay.to_numpy(float))
pd.DataFrame(rows,columns='cohort fold train update test groups cap rule changed MAE'.split()).to_csv(out/'folds.csv',index=False)
r=pd.DataFrame(result,columns='cohort records ids rule changed MAE delta_vs_gain lower upper'.split())
r.to_csv(out/'results.csv',index=False)
print(r.to_string(index=False))

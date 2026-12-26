"""Patient-disjoint UCI length-of-stay component replication."""
from pathlib import Path
import os, io, hashlib, zipfile
import pandas as pd
import numpy as np
import lightgbm, xgboost, sklearn
from sklearn.preprocessing import OneHotEncoder
from scipy.sparse import hstack
out=Path(__file__).resolve().parent
raw=Path(os.environ.get('ADADIP_DATA',out.parents[3]/'AdaDIP_NC_Complete_Submission_Master_Package-2/04_Datasets_OpenAccess'))/'cohort2_us_uci_130_hospitals.zip'
digest=hashlib.sha256(raw.read_bytes()).hexdigest()
assert digest=='f82ac129da2ddd2299391ff6fbae3a6a58b3edcf59ac9d7bd480c00fe453112a'
with zipfile.ZipFile(raw) as f:
    d=pd.read_csv(io.BytesIO(f.read('diabetic_data.csv')),usecols=['patient_nbr','diag_1','age','gender','time_in_hospital'],na_values=['?'])
print('Original',len(d),'missing diagnosis',d.diag_1.isna().sum())
d=d.dropna().reset_index(drop=True)
print(d.gender.value_counts())
d=d[d.gender.isin(['Male','Female'])].reset_index(drop=True)
y=d.time_in_hospital.to_numpy(float)
assert (y>0).all()
idcode,patients=pd.factorize(d.patient_nbr,sort=True)
dx,codes=pd.factorize(d.diag_1.str.split('.').str[0])
age=d.age.str.extract(r'(\d+)')[0].astype(float).to_numpy()+5
grp=4*dx+np.digitize(age,[15,65,80])
X=np.column_stack([age/100,(age/100)**2,age>=65,age>=80,age<15,d.gender=='Female']).astype(float)
fold=np.empty(len(patients),int)
for i,index in enumerate(np.array_split(np.random.default_rng(42).permutation(len(patients)),10)):
    fold[index]=i
print('Encounters',len(y),'patients',len(patients),'codes',len(codes))
loss={}; rows=[]
for i in range(10):
    t=np.where(fold[idcode]!=i)[0]
    v=np.where(fold[idcode]==i)[0]
    assert not np.intersect1d(idcode[t],idcode[v]).size
    n=np.bincount(dx[t],minlength=len(codes))
    m=np.divide(np.bincount(dx[t],y[t],minlength=len(codes)),n,out=np.full(len(n),y[t].mean()),where=n>0)
    z=(np.bincount(grp[t],y[t],minlength=len(n)*4)+10*m.repeat(4))/(np.bincount(grp[t],minlength=len(n)*4)+10)
    def calibrated(base):
        Z=np.column_stack([np.ones(len(y)),(X-X[t].mean(0))/np.maximum(X[t].std(0),1e-8)])
        r=np.log(y[t]/base[t])
        b=np.linalg.solve(Z[t].T@Z[t]+np.diag([0]+[20]*X.shape[1]),Z[t].T@r)
        return base[v]*np.exp(Z[v]@b)*np.exp(np.clip(r-Z[t]@b,-3,3)).mean()
    p={'Static':m[dx[v]],'Age':z[grp[v]],'Static calibrated':calibrated(m[dx]),'AdaDIP components':calibrated(z[grp])}
    enc=OneHotEncoder(handle_unknown='ignore').fit(dx[t,None])
    mat=hstack([enc.transform(dx[:,None]),X],format='csr')
    for name,model in [('LightGBM',lightgbm.LGBMRegressor(n_estimators=160,num_leaves=31,learning_rate=.08,n_jobs=2,random_state=42,verbosity=-1)),('XGBoost',xgboost.XGBRegressor(n_estimators=160,max_depth=6,learning_rate=.08,n_jobs=2,random_state=42))]:
        model.fit(mat[t],y[t]);p[name]=model.predict(mat[v])
    for k,vec in p.items():
        loss.setdefault(k,np.full(len(y),np.nan))[v]=abs(vec-y[v])
        rows.append([i,k,len(t),len(v),len(np.unique(idcode[v])),loss[k][v].mean()])
    print('fold',i,flush=True)
pd.DataFrame(rows,columns='fold model train test test_patients mae'.split()).to_csv(out/'folds.csv',index=False)
L=pd.DataFrame(loss)
assert np.isfinite(L.values).all()
D=L.values-L[['AdaDIP components']].values
s=np.column_stack([np.bincount(idcode,w) for w in D.T])
count=np.bincount(idcode)
rng=np.random.default_rng(719)
b=[]
for _ in range(2000):
    w=np.bincount(rng.integers(len(count),size=len(count)),minlength=len(count))
    b.append(w@s/(w@count))
r=pd.DataFrame(dict(mae=L.mean(),advantage=D.mean(0),lo=np.quantile(b,.025,axis=0),hi=np.quantile(b,.975,axis=0)))
print(r);r.to_csv(out/'results.csv',index_label='model')
print(digest, np.__version__,pd.__version__,sklearn.__version__,lightgbm.__version__,xgboost.__version__)

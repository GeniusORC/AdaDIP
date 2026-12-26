from ny import *
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import Ridge,GammaRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from scipy.sparse import hstack
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
out=Path(os.environ['ADADIP_OUT'])
df=pd.concat([clean_sparcs(pd.read_csv(Path(os.environ['ADADIP_DATA'])/f'cohort1_us_ny_sparcs_{i}_40k.csv.gz',low_memory=False),np.inf) for i in [2021,2022]],ignore_index=True)
cols=['is_severe','is_surg','is_elderly','is_emerg','is_ed','is_safetynet']
def threshold(x):
 h=x.groupby('hosp_id').is_medicaid.agg(['mean','size'])
 return h.loc[h['size']>=50,'mean'].quantile(.75)
def run(train,test,design,fold):
 frames=[]
 for yr in sorted(train.year.unique()):
  t=train[train.year==yr].copy()
  v=test.copy() if design.startswith('Time') else test[test.year==yr].copy()
  if design!='Untrimmed':
   cap=t.cost.quantile(.995);t=t[t.cost<=cap].copy()
   if design=='TrimBoth':v=v[v.cost<=cap].copy()
  cut=threshold(t)
  shares=t.groupby('hosp_id').is_medicaid.mean()
  t['is_safetynet']=(t.hosp_id.map(shares)>=cut).astype(int)
  v['is_safetynet']=(v.groupby('hosp_id').is_medicaid.transform('mean')>=cut).astype(int)
  if design=='TimePrior':
   v=v[v.hosp_id.isin(shares.index)].copy()
   v['is_safetynet']=(v.hosp_id.map(shares)>=cut).astype(int)
  frames.extend([t.assign(train=True),v.assign(train=False)])
 d=pd.concat(frames,ignore_index=True)
 tr=np.where(d.train)[0];te=np.where(~d.train)[0]
 if not design.startswith('Time'):assert not set(d.hosp_id[tr])&set(d.hosp_id[te])
 y=d.log_cost.values[tr];X=d[cols].to_numpy(float)
 scores=d.iloc[te][['cost','hosp_id','year','is_safetynet']].copy()
 scores.loc[:,'fold']=fold
 raw=d.dx+'|'+d.proc;a=d.dx+'|'+d.proc_cat;b=d.dx+'|ANY'
 def ok(s):return s.isin(s.iloc[tr].value_counts().loc[lambda x:x>=15].index)
 base=raw.where(ok(raw),('M1|'+a).where(ok(a),('M2|'+b).where(ok(b),'M3|'+d.dx_cat)))
 def back(u,v):return np.exp(v)*np.exp(y-u).mean()-1
 def group(key,name,n=0):
  m=pd.Series(y).groupby(key.iloc[tr].reset_index(drop=True)).mean()
  z=key.map(m).fillna(y.mean()).values;u=z[tr];v=z[te]
  if n:
   r,s,_=ridge_fit_predict(X[tr,:n],y-u,X[te,:n],20);u+=r;v+=s
  scores[name]=back(u,v)
 static=raw.where(ok(raw),'COMP|'+d.dx_cat)
 group(static,'Static');group(static,'Static + calibration',6)
 group(d.apr_drg_code.astype(str)+'|'+d.sev.astype(str),'APR severity')
 for sn in [True,False]:
  g,_,_,rules=build_groups_m2_merge_split(d.iloc[tr].reset_index(drop=True),sn=sn)
  key=base.copy();axes=base.map({r[0]:r[1] for r in rules})
  for ax in axes.dropna().unique():
   mask=axes==ax;key.loc[mask]=base[mask]+'|S:'+ax+'='+d.loc[mask,ax].astype(str)
  assert np.array_equal(g.values,key.values[tr])
  if sn:group(key,'M2');group(key,'AdaDIP',6)
  else:group(key,'No status',5);group(key,'Calibration only status',6)
 if design in ['TrainCap','TimePrior','TimeAll']:
  cat=d[['dx','proc','dx_cat','proc_cat']]
  enc=OneHotEncoder(handle_unknown='ignore').fit(cat.iloc[tr])
  mat=hstack([enc.transform(cat),X],format='csr')
  for name,model in [('Log ridge',Ridge(alpha=20,solver='lsqr')),('Gamma GLM',GammaRegressor(alpha=.001,max_iter=500)),('Tree',DecisionTreeRegressor(max_depth=12,min_samples_leaf=30,random_state=42)),('Forest',RandomForestRegressor(n_estimators=80,max_depth=15,min_samples_leaf=15,max_features=.2,n_jobs=3,random_state=42)),('XGBoost',XGBRegressor(n_estimators=160,max_depth=6,learning_rate=.08,n_jobs=3,random_state=42)),('LightGBM',LGBMRegressor(n_estimators=160,num_leaves=31,learning_rate=.08,n_jobs=3,random_state=42,verbosity=-1))]:
   gamma=name=='Gamma GLM'
   model.fit(mat[tr],d.cost.values[tr] if gamma else y)
   v=model.predict(mat[te])
   scores[name]=v if gamma else back(model.predict(mat[tr]),v)
 print(design,fold,len(scores),flush=True)
 return scores
rows=[];intervals=[]
def evaluate(d,design):
 y=d.cost.values;sn=d.is_safetynet.values.astype(bool);h=pd.factorize(d.hosp_id)[0];N=h.max()+1
 draws=np.random.default_rng(42).multinomial(N,np.ones(N)/N,5000)
 def sums(x):return draws@np.bincount(h,weights=np.asarray(x,float))
 num=sums(np.ones(len(y)));ss=sums(y*y)-sums(y)**2/num
 n1=sums(sn);n0=sums(~sn);boot={}
 for name in d.columns[5:]:
  p=d[name].values;assert np.isfinite(p).all()
  err=y-p
  for k in (1.5,2,2.5,3):
   event=y>p*k
   r1,r0=[100*event[q].mean() for q in (sn,~sn)]
   rows.append([design,name,len(y),N,sn.sum(),k,100*(1-np.sum(err**2)/np.sum((y-y.mean())**2)),abs(err).mean(),r1,r0,r1-r0,r1/r0,err[sn].mean(),err[~sn].mean()])
   if k==2:boot[name]=np.array([100*(1-sums(err**2)/ss),sums(abs(err))/num,100*(sums(event&sn)/n1-sums(event&~sn)/n0)])
 for other in boot:
  for label,vals in zip(['RIV','MAE','Gap'],boot['AdaDIP']-boot[other]):intervals.append([design,other,label,*np.nanpercentile(vals,[2.5,97.5])])
 pd.DataFrame(rows,columns='design model n hospitals sn_n threshold RIV MAE sn other gap ratio sn_bias other_bias'.split()).to_csv(out/'hospital.csv',index=False)
 pd.DataFrame(intervals,columns='design comparator metric low high'.split()).to_csv(out/'intervals.csv',index=False)
for design in ['TimePrior','TimeAll','Untrimmed','TrimBoth','TrainCap']:
 if design.startswith('Time'):evaluate(run(df[df.year==2021],df[df.year==2022],design,0),design)
 else:evaluate(pd.concat([run(df.iloc[t],df.iloc[v],design,j) for j,(t,v) in enumerate(group_kfold_indices(df.hosp_id.values,5))]),design)

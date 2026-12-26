from ny import *
import hashlib, itertools
os.environ.setdefault('ADADIP_DATA',str(Path(__file__).resolve().parents[4]/'AdaDIP_NC_Complete_Submission_Master_Package-2/04_Datasets_OpenAccess'))
for line in Path('inputs.sha256').read_text().splitlines():
 digest,name=line.split()
 assert hashlib.sha256((Path(os.environ['ADADIP_DATA'])/name).read_bytes()).hexdigest()==digest
def load(y):
 d=clean_sparcs(pd.read_csv(Path(os.environ['ADADIP_DATA'])/f'cohort1_us_ny_sparcs_{y}_40k.csv.gz',low_memory=False),None if y==2021 else np.inf)
 assert d.year.eq(y).all()
 return d
t=load(2021);v=load(2022);v=v[v.hosp_id.isin(t.hosp_id)].reset_index(drop=True)
assert len(v)==26171
v['is_safetynet']=v.hosp_id.map(t.groupby('hosp_id').is_safetynet.first())
for d in [t,v]:
 d['prefix']=d.dx_desc.str.lower().str.split().str[:2].str.join(' ')
 d['tp']=d.prefix+'|'+d.proc
 d['ta']=d.prefix+'|'+d.age_group.astype(str)+'|'+d.gender.astype(str)
def lookup(k):
 n=t.groupby([k,'dx']).size().rename('n').reset_index()
 n['score']=n.n/(1+n.groupby(k).n.transform('sum'))
 z=n.sort_values(['n','dx'],ascending=[False,True]).drop_duplicates(k).set_index(k)
 return list(zip(v[k].map(z.score).fillna(0),v[k].map(z.dx).fillna('UNK')))
pairs=list(map(max,zip(*map(lookup,['prefix','tp','ta']))))
guess=np.array([a if s>=.7 else 'UNK' for s,a in pairs])
y=v.cost.to_numpy();sn=v.is_safetynet.to_numpy().astype(bool)
X=['is_severe','is_surg','is_elderly','is_emerg','is_ed','is_safetynet']
Y=t.log_cost.to_numpy()
def keys(d,adaptive):
 raw=d.dx+'|'+d.proc
 def ok(a):return a.isin(a.iloc[:len(t)].value_counts().loc[lambda x:x>=15].index)
 if not adaptive:return raw.where(ok(raw),'COMP|'+d.dx_cat)
 a=d.dx+'|'+d.proc_cat;b=d.dx+'|ANY'
 key=raw.where(ok(raw),('M1|'+a).where(ok(a),('M2|'+b).where(ok(b),'M3|'+d.dx_cat)))
 g,_,_,rules=build_groups_m2_merge_split(t)
 for name,ax,*_ in rules:
  mask=key==name;key.loc[mask]=name+'|S:'+ax+'='+d.loc[mask,ax].astype(str)
 assert np.array_equal(g,key.iloc[:len(t)])
 return key
rows=[]
boostrows=[]
from sklearn.preprocessing import OneHotEncoder
from scipy.sparse import hstack
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
cat=['dx','proc','dx_cat','proc_cat']
enc=OneHotEncoder(handle_unknown='ignore').fit(t[cat])
def features(frame):
 return hstack([enc.transform(frame[cat]),frame[X].to_numpy(float)],format='csr')
mat=features(t)
boosters={}
for name,model in [('XGBoost',XGBRegressor(n_estimators=160,max_depth=6,learning_rate=.08,n_jobs=2,random_state=42)),('LightGBM',LGBMRegressor(n_estimators=160,num_leaves=31,learning_rate=.08,n_jobs=2,random_state=42,verbosity=-1))]:
 model.fit(mat,Y)
 boosters[name]=(model,np.exp(Y-model.predict(mat)).mean())

hospital,unique=pd.factorize(v.hosp_id)
is_sn=v.groupby('hosp_id').is_safetynet.first().reindex(unique).to_numpy(bool)
rng=np.random.default_rng(1881)
weights=np.ones((2001,len(unique)))
for flag in [is_sn,~is_sn]:
 size=flag.sum()
 weights[1:,flag]=rng.multinomial(size,np.ones(size)/size,2000)
draws=np.zeros((2,2,2,2,2001,2))
print('train,test,sites,sn sites',len(t),len(v),v.hosp_id.nunique(),v[sn].hosp_id.nunique())
for seedmask in range(713,718):
 mask=np.random.default_rng(seedmask).random(len(v))
 for rate,recover in [(.2,0),(.2,1)]:
  f=v.copy();hidden=mask<rate
  f.loc[hidden,'dx']=guess[hidden] if recover else 'UNK'
  f['dx_cat']=f.dx.str[:3]
  d=pd.concat([t,f],ignore_index=True)
  matrix=features(f)
  boosted={name:np.exp(model.predict(matrix))*scale-1 for name,(model,scale) in boosters.items()}
  for adaptive,cal in itertools.product([0,1],repeat=2):
   if rate>.2 and not adaptive*cal:continue
   key=keys(d,adaptive);k=key.iloc[:len(t)]
   z=key.map(pd.Series(Y).groupby(k).mean()).fillna(Y.mean()).to_numpy()
   if cal:
    a,b,_=ridge_fit_predict(t[X].to_numpy(float),Y-z[:len(t)],f[X].to_numpy(float),20)
    z=z+np.r_[a,b]
   pred=np.exp(z[len(t):])*np.exp(Y-z[:len(t)]).mean()-1
   groups=pd.factorize(key.iloc[len(t):])[0]
   for seed in range(42,62):
    if os.getenv('SITE')=='1':
     left=np.random.default_rng(seed).permutation(v.hosp_id.unique())[:33]
     inside=v.hosp_id.isin(left).to_numpy()
     u,h=np.where(inside)[0],np.where(~inside)[0]
     assert not set(v.hosp_id.iloc[u])&set(v.hosp_id.iloc[h])
    else:
     idx=np.random.default_rng(seed).permutation(len(v));u,h=np.array_split(idx,2)
    assert not np.intersect1d(u,h).size
    if adaptive*cal:
     for name,bp in boosted.items():
      event=y[h]>2*bp[h]
      safety=sn[h]
      boostrows.append([name,seedmask,seed,recover,abs(y[h]-bp[h]).mean(),100*(event[safety].mean()-event[~safety].mean())])
    n=np.bincount(groups[u],minlength=groups.max()+1)
    ratio=np.bincount(groups[u],weights=y[u],minlength=len(n))/np.maximum(1,np.bincount(groups[u],weights=pred[u],minlength=len(n)))
    drift=np.where(n>0,ratio-1,0)
    rules={'frozen':drift*0,'guarded':np.clip(drift,-.3,.3)*n/(n+100)*(n>=30)*(abs(drift)>.15)}
    for rule,shift in rules.items():
     p=pred[h]*(1+shift[groups[h]])
     assert np.isfinite(p).all() and p.min()>0
     a=sn[h];out=y[h]>2*p
     if os.getenv('SITE')!='1':
      sums=np.column_stack([np.bincount(hospital[h],weights=q,minlength=len(unique))
             for q in (np.ones(len(h)),abs(y[h]-p),a,a*out,(~a)*out)])
      total,err,cases,flagged,rest=(weights@sums).T
      draws[recover,adaptive,cal,int(rule=='guarded')]+=np.column_stack(
         [err/total,100*(flagged/cases-rest/(total-cases))])/100
     rows.append([seedmask,100*out[a].mean(),100*out[~a].mean(),rate,recover,adaptive,cal,rule,seed,len(h),abs(y[h]-p).mean(),100*(out[a].mean()-out[~a].mean()),np.count_nonzero(shift),np.mean(shift[groups[h]]!=0)])
r=pd.DataFrame(rows,columns='maskseed sn other mask M1 M2 M3 M4 seed n MAE gap updates affected'.split())
prefix='site' if os.getenv('SITE')=='1' else 'case'
r['M4']=r.M4.eq('guarded').astype(int)
r.to_csv(prefix+'_splits.csv',index=False)

if prefix=='case':
 summary=[]
 for i in range(4):
  full=(1,1,1,1)
  minus=tuple(int(j!=i) for j in range(4))
  for kind,delta in [('marginal',np.diff(draws,axis=i).mean(axis=(0,1,2,3))),
                     ('conditional',draws[full]-draws[minus])]:
   for label,vals in zip(['MAE','gap'],delta.T):
    summary.append([kind,'M'+str(i+1),label,vals[0],*np.quantile(vals[1:],[.025,.975])])
 for label,vals in zip(['MAE','gap'],(draws[full]-draws[1,0,1,0]).T):
  summary.append(['full minus static with recovery and calibration','M2+M4',label,vals[0],*np.quantile(vals[1:],[.025,.975])])
 pd.DataFrame(summary,columns=['type','module','metric','estimate','low','high']).to_csv('cluster.csv',index=False)

boost=pd.DataFrame(boostrows,columns=['model','maskseed','seed','M1','MAE','gap'])
boost.to_csv(prefix+'_boost_splits.csv',index=False)
boost.groupby(['model','M1'])[['MAE','gap']].mean().to_csv(prefix+'_boost.csv')

from ny import *
import itertools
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
seedmask=int(os.getenv("MASK_SEED","713"))
mask=np.random.default_rng(seedmask).random(len(v))
for rate,recover in [(0,0),(.2,0),(.2,1),(.5,0),(.5,1),(1,0),(1,1)]:
 f=v.copy();hidden=mask<rate
 f.loc[hidden,'dx']=guess[hidden] if recover else 'UNK'
 f['dx_cat']=f.dx.str[:3]
 d=pd.concat([t,f],ignore_index=True)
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
   n=np.bincount(groups[u],minlength=groups.max()+1)
   ratio=np.bincount(groups[u],weights=y[u],minlength=len(n))/np.maximum(1,np.bincount(groups[u],weights=pred[u],minlength=len(n)))
   drift=np.where(n>0,ratio-1,0)
   rules={'frozen':drift*0,'replace':drift,'threshold':drift*(abs(drift)>.15),'shrink':drift*n/(n+100),'guarded':np.clip(drift,-.3,.3)*n/(n+100)*(n>=30)*(abs(drift)>.15)}
   for rule,shift in rules.items():
    p=pred[h]*(1+shift[groups[h]])
    assert np.isfinite(p).all() and p.min()>0
    a=sn[h];out=y[h]>2*p
    rows.append([rate,recover,adaptive,cal,rule,seed,len(h),abs(y[h]-p).mean(),100*(out[a].mean()-out[~a].mean()),np.count_nonzero(shift),np.mean(shift[groups[h]]!=0)])
r=pd.DataFrame(rows,columns='mask M1 M2 M3 M4 seed n MAE gap updates affected'.split())
prefix='site' if os.getenv('SITE')=='1' else ''
r.to_csv(prefix+f'splits{seedmask}.csv',index=False)
r.groupby(list(r.columns[:5])).mean(numeric_only=True).drop(columns='seed').to_csv(prefix+f'summary{seedmask}.csv')

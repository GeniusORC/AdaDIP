from ny import *
import hashlib
here=Path(__file__).resolve().parent
os.environ.setdefault('ADADIP_DATA',str(here.parents[3]/'AdaDIP_NC_Complete_Submission_Master_Package-2'/'04_Datasets_OpenAccess'))
os.environ['ADADIP_DATA']=str(Path(os.environ['ADADIP_DATA']).resolve())
disjoint=os.getenv('SITE')=='1'
outdir=here/'disjoint' if disjoint else here
outdir.mkdir(exist_ok=True)
os.chdir(outdir)
with open('inputs.sha256','w') as fp:
 for yr in (2021,2022):
  path=Path(os.environ['ADADIP_DATA'])/f'cohort1_us_ny_sparcs_{yr}_40k.csv.gz'
  print(hashlib.sha256(path.read_bytes()).hexdigest(),path.name,file=fp)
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
site=pd.factorize(v.hosp_id)[0]
H=site.max()+1
print(len(t),len(v),H,flush=True)
def rules(g,target,p,flag):
 # Only update-half arrays enter revision selection.
 count=lambda w:np.bincount(g,weights=w,minlength=gmax)
 n=count(np.ones(len(g)))
 drift=count(target)/np.maximum(1,count(p))-(n>0)
 shift=drift*n/(n+100)
 yield 'Frozen',shift*0
 yield 'Shrink',shift
 yield 'Guarded',np.clip(drift,-.3,.3)*n/(n+100)*(n>=30)*(abs(drift)>.15)
 candidate=np.clip(shift,-.30,.30)*(n>=15)
 after=p*(1+candidate[g])
 gain=count(abs(target-p)-abs(target-after))/len(p)
 events=(target>2*after).astype(float)-(target>2*p)
 da=100*count(events*flag)/flag.sum()
 db=100*count(events*(~flag))/(~flag).sum()
 penalty=np.maximum(0,da-db)+np.maximum(0,da)+np.maximum(0,db)
 for name,score in [('MAE',gain),('Joint',gain-200*penalty)]:
  for budget in (15,30,60):
   rank=np.argsort(-score,kind='stable')[:budget]
   take=np.zeros(gmax)
   take[rank]=candidate[rank]*(score[rank]>0)
   yield name+str(budget),take
for scenario,seeds in [('masked',range(713,718)),('intact',[713])]:
 bysite={}
 for seedmask in seeds:
  f=v.copy()
  hidden=np.random.default_rng(seedmask).random(len(v))<(.2 if scenario=='masked' else 0)
  f.loc[hidden,'dx']=guess[hidden]
  f['dx_cat']=f.dx.str[:3]
  key=keys(pd.concat([t,f],ignore_index=True),True)
  z=key.map(pd.Series(Y).groupby(key.iloc[:len(t)]).mean()).fillna(Y.mean()).to_numpy()
  a,b,_=ridge_fit_predict(t[X].to_numpy(float),Y-z[:len(t)],f[X].to_numpy(float),20)
  z=z+np.r_[a,b]
  pred=np.exp(z[len(t):])*np.exp(Y-z[:len(t)]).mean()-1
  groups=pd.factorize(key.iloc[len(t):],sort=True)[0]
  gmax=groups.max()+1
  for seed in range(42,62):
   if disjoint:
    pool=np.random.default_rng(seed).permutation(H)[:H//2]
    inside=np.isin(site,pool)
    u,h=np.where(inside)[0],np.where(~inside)[0]
    assert not np.intersect1d(site[u],site[h]).size
   else:
    u,h=np.array_split(np.random.default_rng(seed).permutation(len(v)),2)
   assert not np.intersect1d(u,h).size
   for rule,shift in rules(groups[u],y[u],pred[u],sn[u]):
    p=pred[h]*(1+shift[groups[h]])
    assert np.isfinite(p).all() and p.min()>0
    a=sn[h];out=y[h]>2*p
    costs=abs(y[h]-p)
    rows.append([scenario,seedmask,seed,rule,len(h),costs.mean(),100*out[a].mean(),100*out[~a].mean(),100*(out[a].mean()-out[~a].mean()),np.count_nonzero(shift),100*np.mean(shift[groups[h]]!=0)])
    vals=np.stack([np.bincount(site[h],weights=w,minlength=H) for w in (np.ones(len(h)),costs,a,out*a,out*(~a))])
    bysite[rule]=bysite.get(rule,0)+vals
 # Hospital resampling on pooled test appearances; no refitting.
 w=np.vstack([np.ones(H),np.random.default_rng(818).multinomial(H,np.ones(H)/H,5000)])
 def effects(vals):
  n,loss,ns,es,eo=(w@vals.T).T
  return np.stack([loss/n,100*es/ns,100*eo/(n-ns),100*(es/ns-eo/(n-ns))],axis=1)
 res={k:effects(val) for k,val in bysite.items()}
 intervals=[]
 for k in res:
  for r in ['Frozen','Guarded','Shrink','MAE60']:
   if k==r:continue
   delta=res[k]-res[r]
   for m,col in enumerate(['MAE','sn','other','gap']):
    intervals.append([k,r,col,delta[0,m],*np.percentile(delta[1:,m],[2.5,97.5])])
 pd.DataFrame(intervals,columns=['rule','reference','metric','pooled_delta','low','high']).to_csv(scenario+'_hospital.csv',index=False)
r=pd.DataFrame(rows,columns='scenario mask seed rule n MAE sn other gap updates affected'.split())
r.to_csv('splits.csv',index=False)
stats=r.groupby(['scenario','rule'])[['MAE','sn','other','gap','updates','affected']]
out=stats.mean()
out.to_csv('means.csv')
stats.std().to_csv('sd.csv')
print(out.round(3))

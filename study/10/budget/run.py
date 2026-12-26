from ny import *
import hashlib
here=Path(__file__).resolve().parent
os.environ.setdefault('ADADIP_DATA',str(here.parents[3]/'AdaDIP_NC_Complete_Submission_Master_Package-2'/'04_Datasets_OpenAccess'))
os.environ['ADADIP_DATA']=str(Path(os.environ['ADADIP_DATA']).resolve())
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
 yield 'Eligible',candidate
 for name,score in [('Volume',n),('Drift',abs(shift)),('MAE',gain),('Joint',gain-200*penalty),('Low',gain-50*penalty),('High',gain-500*penalty)]:
  score=np.where(n>=15,score,0.)
  for budget in (15,30,60,90,120,180,240,500):
   rank=np.argsort(-score,kind='stable')[:budget]
   take=np.zeros(gmax)
   take[rank]=candidate[rank]*(score[rank]>0)
   yield name+str(budget),take
src=Path(os.getenv('NY2023',here/'../../Followup/year/ny2023.csv.gz'))
with open('inputs.sha256','a') as fp: print(hashlib.sha256(src.read_bytes()).hexdigest(),src.name,file=fp)
data=pd.read_csv(src,low_memory=False)
assert data.discharge_year.eq(2023).all() and len(data)==40000
w=clean_sparcs(data,np.inf)
print('clean',len(w), w.hosp_id.nunique())
w=w[w.hosp_id.isin(t.hosp_id)].copy()
w['is_safetynet']=w.hosp_id.map(t.groupby('hosp_id').is_safetynet.first())
f=pd.concat([v,w],ignore_index=True)
key=keys(pd.concat([t,f],ignore_index=True),True)
z=key.map(pd.Series(Y).groupby(key.iloc[:len(t)]).mean()).fillna(Y.mean()).to_numpy()
a,b,_=ridge_fit_predict(t[X].to_numpy(float),Y-z[:len(t)],f[X].to_numpy(float),20)
z=z+np.r_[a,b]
pred=np.exp(z[len(t):])*np.exp(Y-z[:len(t)]).mean()-1
groups=pd.factorize(key.iloc[len(t):],sort=True)[0]
gmax=groups.max()+1
policies=dict(rules(groups[:len(v)],y,pred[:len(v)],sn))
for pop,keep in [('seen2021',np.ones(len(w),bool)),('both',w.hosp_id.isin(v.hosp_id).to_numpy())]:
 s=w[keep]; flag=s.is_safetynet.to_numpy(bool); target=s.cost.to_numpy()
 hosp=pd.factorize(s.hosp_id)[0];H=hosp.max()+1
 print(pop,len(s),H,len(set(hosp[flag])),sum(flag))
 rng=np.random.default_rng(315)
 W=np.ones((5001,H))
 for strata in (np.unique(hosp[flag]),np.unique(hosp[~flag])):
  W[1:,strata]=rng.multinomial(len(strata),np.ones(len(strata))/len(strata),5000)
 agg=lambda x:W@np.bincount(hosp,weights=x,minlength=H)
 estimates={}
 for name,shift in policies.items():
  change=shift[groups[len(v):][keep]]
  p=pred[len(v):][keep]*(1+change)
  loss=np.abs(target-p)
  event=target>2*p
  aa=100*agg(event&flag)/agg(flag);bb=100*agg(event&~flag)/agg(~flag)
  estimates[name]=np.column_stack([agg(loss)/agg(np.ones(len(s))),aa,bb,aa-bb])
  for ref in ['Frozen','Shrink','Eligible','Volume60','Drift60','MAE60']:
   if ref not in estimates: continue
   delta=estimates[name]-estimates[ref]
   for j,metric in enumerate(['MAE','sn','other','gap']):
    rows.append([pop,len(s),H,len(set(hosp[flag])),name,np.count_nonzero(shift),100*np.mean(change!=0),ref,metric,estimates[name][0,j],delta[0,j],*np.percentile(delta[1:,j],[2.5,97.5])])
r=pd.DataFrame(rows,columns='pop n hospitals high rule revisions pct comparator metric estimate delta lo hi'.split())
r.to_csv('results.csv',index=False)

# Post hoc concentration of test improvements. Never used for ranking.
k=groups[len(v):]
p=pred[len(v):]
target=w.cost.to_numpy()
res=[]
for name in ['Joint60','MAE60','Shrink','Volume60','Drift60']:
 change=policies[name][k]
 gain=abs(target-p)-abs(target-p*(1+change))
 vals=np.bincount(k,weights=gain,minlength=gmax)[policies[name]!=0]/len(w)
 res.append([name,len(vals),sum(vals>0),sum(vals<0),sum(vals==0),sum(vals),max(vals),sum(sorted(vals)[-5:]),min(vals)])
pd.DataFrame(res,columns='policy revisions improved worsened neutral mean_gain best_one best_five worst_one'.split()).to_csv('concentration.csv',index=False)
eligible=np.flatnonzero(policies['Eligible'])
gains=np.bincount(k,weights=abs(target-p)-abs(target-p*(1+policies['Eligible'][k])),minlength=gmax)[eligible]/len(w)
rng=np.random.default_rng(411)
random60=np.array([rng.choice(gains,60,replace=False).sum() for _ in range(20000)])
pd.DataFrame({'mean':[random60.mean()],'p025':[np.quantile(random60,.025)],'p975':[np.quantile(random60,.975)],'max':[random60.max()]}).to_csv('random60.csv',index=False)

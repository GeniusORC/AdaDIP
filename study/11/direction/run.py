from ny import *
import hashlib
here=Path(__file__).resolve().parent
os.environ.setdefault('ADADIP_DATA',str(here.parents[3]/'AdaDIP_NC_Complete_Submission_Master_Package-2'/'04_Datasets_OpenAccess'))
os.environ['ADADIP_DATA']=str(Path(os.environ['ADADIP_DATA']).resolve())
import sys
year=int(sys.argv[1])
assert year in [2022,2023,2024]
def getpath(y):
 if y in (2021,2022):
  return Path(os.environ['ADADIP_DATA'])/f'cohort1_us_ny_sparcs_{y}_40k.csv.gz'
 if y==2023:
  return Path(os.environ.get('NY2023',here/'../../Followup/year/ny2023.csv.gz'))
 return Path(os.environ.get(f'NY{y}',here/f'../../Extension/ny/ny{y}.csv.gz'))
def load(y):
 path=getpath(y)
 print(hashlib.sha256(path.read_bytes()).hexdigest(),path.name)
 raw=pd.read_csv(path,low_memory=False)
 assert len(raw)==40000 and raw.discharge_year.eq(y).all()
 d=clean_sparcs(raw,None if y==year-2 else np.inf)
 assert d.year.eq(y).all()
 return d
t=load(year-2);v=load(year-1);v=v[v.hosp_id.isin(t.hosp_id)].reset_index(drop=True)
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
 yield 'EligibleAll',candidate
 after=p*(1+candidate[g])
 gain=count(abs(target-p)-abs(target-after))/len(p)
 events=(target>2*after).astype(float)-(target>2*p)
 da=100*count(events*flag)/flag.sum()
 db=100*count(events*(~flag))/(~flag).sum()
 penalty=np.maximum(0,da-db)+np.maximum(0,da)+np.maximum(0,db)
 def choose(score):
  rank=np.argsort(-score,kind='stable')[:60]
  take=np.zeros(gmax)
  take[rank]=candidate[rank]*(score[rank]>0)
  return take
 yield 'MAE60', choose(gain)
 yield 'Joint60',choose(gain-200*penalty)
 baseline=target>2*p
 gap=100*(baseline[flag].mean()-baseline[~flag].mean())
 print('Update gap',gap)
 def score(gap,da,db):
  penalty=np.maximum(0,abs(gap+da-db)-abs(gap))+np.maximum(0,da)+np.maximum(0,db)
  return gain-200*penalty
 symmetric=score(gap,da,db)
 assert np.allclose(symmetric,score(-gap,db,da))
 yield 'Sym60',choose(symmetric)
 # No candidate may increase either observed update-year rate.
 yield 'Veto60',choose(np.where((da<=0)&(db<=0),symmetric,0))
 # Positive changes only protect both rates pointwise at fixed records.
 yield 'Up60',choose(np.where(candidate>0,symmetric,0))
w=load(year)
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
assert np.array_equal(policies['Joint60'],policies['Sym60'])
for pop,keep in [('training',np.ones(len(w),bool)),('both',w.hosp_id.isin(v.hosp_id).to_numpy())]:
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
  estimates[name]=np.column_stack([agg(loss)/agg(np.ones(len(s))),aa,bb,aa-bb,abs(aa-bb)])
  for ref in ['Frozen','MAE60','Shrink','Joint60']:
   if ref not in estimates: continue
   delta=estimates[name]-estimates[ref]
   for j,metric in enumerate(['MAE','sn','other','gap','absolute']):
    rows.append([pop,len(s),H,len(set(hosp[flag])),name,np.count_nonzero(shift),100*np.mean(change!=0),ref,metric,estimates[name][0,j],delta[0,j],*np.percentile(delta[1:,j],[2.5,97.5])])
r=pd.DataFrame(rows,columns='pop n hospitals high rule revisions pct comparator metric estimate delta lo hi'.split())
r.insert(0,'testyear',year)
r.to_csv(f'results{year}.csv',index=False)
print(r.query('rule=="Joint60"').round(3).to_string(index=False))

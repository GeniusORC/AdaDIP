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
 if adaptive=="parent": return key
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
src=Path(os.getenv('NY2023',here.parent.parent/'Followup/year/ny2023.csv.gz'))
with open('inputs.sha256','a') as fp: print(hashlib.sha256(src.read_bytes()).hexdigest(),src.name,file=fp)
data=pd.read_csv(src,low_memory=False)
assert data.discharge_year.eq(2023).all() and len(data)==40000
w=clean_sparcs(data,np.inf)
print('clean',len(w), w.hosp_id.nunique())
w=w[w.hosp_id.isin(t.hosp_id)].copy()
w['is_safetynet']=w.hosp_id.map(t.groupby('hosp_id').is_safetynet.first())
f=pd.concat([v,w],ignore_index=True)

d=pd.concat([t,f],ignore_index=True)
base=keys(d,"parent")
outputs={}
specs={}
for method in ['M2','Parent','ConstrainedCV','MeanCV','CostCART']:
 key=keys(d,True) if method=='M2' else base.copy()
 if method not in ['M2','Parent']:
  for name,idx in base.iloc[:len(t)].groupby(base.iloc[:len(t)]).groups.items():
   if len(idx)<120:continue
   costs=t.cost.to_numpy()[idx]
   options=[]
   for axis in ['is_severe','is_surg','is_elderly','is_emerg','is_safetynet']:
    flag=t[axis].to_numpy()[idx].astype(bool)
    parts=[costs[flag],costs[~flag]]
    if min(map(len,parts))<30:continue
    means=[p.mean() for p in parts]
    cvs=[p.std()/p.mean() for p in parts]
    riv=1-sum(p.var()*len(p) for p in parts)/(len(idx)*costs.var())
    if method=='ConstrainedCV' and (max(cvs)>.60 or riv<.30 or max(means)<=1.20*min(means)):continue
    if method=='CostCART' and riv<.04:continue
    if method=='MeanCV' and np.mean(cvs)>=costs.std()/costs.mean():continue
    options.append((-riv if method=='CostCART' else np.mean(cvs),axis))
   if options:
    ax=min(options)[1]
    sel=base==name
    key.loc[sel]=name+'|S:'+ax+'='+d.loc[sel,ax].astype(str)
 print(method,key[:len(t)].nunique())
 z=key.map(pd.Series(Y).groupby(key.iloc[:len(t)]).mean()).fillna(Y.mean()).to_numpy()
 a,b,_=ridge_fit_predict(t[X].to_numpy(float),Y-z[:len(t)],f[X].to_numpy(float),20)
 z=z+np.r_[a,b]
 pred=np.exp(z[len(t):])*np.exp(Y-z[:len(t)]).mean()-1
 groups=pd.factorize(key.iloc[len(t):],sort=True)[0]
 gmax=groups.max()+1
 policies=dict(rules(groups[:len(v)],y,pred[:len(v)],sn))

 for strategy in ['Frozen','Joint60','Shrink']:
  shift=policies[strategy]
  outputs[method,strategy]=pred[len(v):]*(1+shift[groups[len(v):]])
  specs[method,strategy]=[key[:len(t)].nunique(),np.count_nonzero(shift)]
s=w
flag=s.is_safetynet.to_numpy(bool);target=s.cost.to_numpy()
hosp=pd.factorize(s.hosp_id)[0];H=hosp.max()+1
print(len(s),H,len(set(hosp[flag])),sum(flag))
rng=np.random.default_rng(315)
W=np.ones((5001,H))
for strata in (np.unique(hosp[flag]),np.unique(hosp[~flag])):
 W[1:,strata]=rng.multinomial(len(strata),np.ones(len(strata))/len(strata),5000)
agg=lambda x:W@np.bincount(hosp,weights=x,minlength=H)
estimates={}

for (m,r),p in outputs.items():
 event=target>2*p
 aa=100*agg(event&flag)/agg(flag);bb=100*agg(event&~flag)/agg(~flag)
 val=np.column_stack([agg(abs(target-p))/agg(np.ones(len(s))),aa,bb,aa-bb])
 estimates[m,r]=val
 delta=estimates['M2',r]-val
 for j,metric in enumerate(['MAE','sn','other','gap']):
  rows.append([m,r,*specs[m,r],metric,val[0,j],delta[0,j],*np.percentile(delta[1:,j],[2.5,97.5])])
res=pd.DataFrame(rows,columns='grouping update train_groups revised metric estimate M2_minus_comparator lo hi'.split())
res.to_csv('comparisons.csv',index=False)
print(res.query('metric=="MAE"').round(2).to_string(index=False))

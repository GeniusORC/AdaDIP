import numpy as np,pandas as pd
from scipy.stats import binomtest
x=pd.read_csv('benchmark.csv').pivot(index='country',columns='model',values='MAE').drop('Pooled')
assert len(x)==26
i=np.random.default_rng(1109).integers(26,size=(20000,26))
rows=[]
for c in x.drop(columns='AdaDIP'):
 d=(x.AdaDIP-x[c]).values
 w=int(sum(d<0))
 rows.append([c,w,d.mean(),*np.percentile(d[i].mean(1),[2.5,97.5]),binomtest(w,int(sum(d!=0))).pvalue])
r=pd.DataFrame(rows,columns=['baseline','wins','delta','lower','upper','p']).sort_values('p')
r['holm']=(r.p*np.arange(5,0,-1)).cummax().clip(upper=1)
r.to_csv('country_tests.csv',index=False)
print(r)

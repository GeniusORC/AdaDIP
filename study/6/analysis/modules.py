from pathlib import Path
import pandas as pd, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
p=Path(__file__).resolve().parent
def read(n):return pd.read_csv(p/(n+'.csv'))
m=read('m1').iloc[1]
h=read('hospital').query("design=='TimePrior' and threshold==2").set_index('model').loc[['Static','M2','Static + calibration','AdaDIP']]
assert (h.n==26171).all() and (h.hospitals==66).all()
h[['MAE','gap','sn','other','RIV']].to_csv(p/'NY_components.csv')
e=read('euro_benchmark').pivot(index='country',columns='model',values='MAE')
e=e.drop('Pooled');e['increment']=e.Age-e.AdaDIP
assert len(e)==26 and (e.increment>0).sum()==22
e.to_csv(p/'EU_components.csv')
u=read('updates').query("place=='NY'").pivot(index='seed',columns='method',values='MAE')
assert len(u)==20
u['change']=u.Threshold-u.Frozen
u.to_csv(p/'NY_updates.csv')
i=read('intervals').query("design=='TimePrior' and comparator=='Static + calibration'");print(i,h.MAE.iloc[-1]-h.MAE.iloc[2],h.gap.iloc[-1]-h.gap.iloc[2],e.increment.mean(),u.change.describe())
fig,ax=plt.subplots(figsize=(7.1,4.4));ax.set(xlim=(0,100),ylim=(0,100));ax.axis('off')
ink='#183247';teal='#006F78';rust='#984315'
def label(x,y,t,size=9,c=ink,w='normal'):ax.text(x,y,t,fontsize=size,color=c,fontweight=w,va='center_baseline')
for j,(k,title,q,r,s) in enumerate([
('M1','Recover a masked diagnosis','Two words retained from a standard label',f'{m.Acc_All_Pct:.2f}% correct across all cases',f'{m.Coverage_Tau070_Pct:.2f}% accepted at a score of 0.70'),
('M2','Refine the case group','Static groups versus adaptive groups',f'MAE (USD)   {h.MAE.iloc[0]:,.0f}  →  {h.MAE.iloc[1]:,.0f}','Same 26,171 New York admissions'),
('M3','Calibrate the prediction','Adaptive groups before and after calibration',f'Outlier gap   {h.gap.iloc[1]:.2f}  →  {h.gap.iloc[3]:.2f} points','Cost above twice the predicted amount'),
('M4','Reassess group weights','Frozen weights versus a 15% update rule',f'MAE (USD)   {u.Frozen.mean():,.0f}  →  {u.Threshold.mean():,.0f}','Mean across 20 update and test splits')]):
 y=100-25*j;c=teal if j in (1,2) else rust
 ax.add_patch(Rectangle((0,y-23),100,22,color='#edf6f5' if c==teal else '#faf4ed'))
 ax.add_patch(Rectangle((0,y-23),.8,22,color=c))
 label(2,y-8,k,10,c,'bold');label(10,y-8,title,10,ink,'bold');label(10,y-16,q,8)
 label(55,y-8,r,10,c,'bold');label(55,y-16,s,8)
fig.subplots_adjust(0,0,1,1);fig.savefig(p.parent/'Module_summary.pdf')

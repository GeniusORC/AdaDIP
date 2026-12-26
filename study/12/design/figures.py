"""Regenerate the four figures with python figures.py [path_to_output_folder]."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
base=Path(__file__).resolve().parent
src=Path(sys.argv[1]) if len(sys.argv)>1 else base/'inputs'
def ext(n):return pd.read_csv(next((src/'external').glob(n+'*.csv')))
u,m,e,z=[ext(k) for k in ['uci','cohort3','cohort4','cohort5']]
def ny(s):return pd.read_csv(src/'ny'/f'{s}.csv')
def costs(s):return ny(s).set_index(['mode','target','model']).sort_index().loc['LHO','cost']
pt,lo,hi=map(costs,['point','low','high'])
G,B,O,T='#597189','#006F83','#C45127','#385E9F'
ink='#172F44'
plt.rcParams.update({'font.size':8.3,'font.family':'Arial','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.linewidth':.6,'axes.edgecolor':'#8597A4','xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.labelcolor':ink,'axes.labelpad':5})
def start(h):
 global fig
 fig=plt.figure(figsize=(7,h))
def panel(rect,title,lab,n,labels=None):
 a=fig.add_axes(rect);a.set_ylim(n-.5,-.5);a.set_yticks(range(n),labels if labels else ['']*n)
 a.set_title(lab+'   '+title,loc='left',weight='bold',fontsize=9,pad=10)
 for iy in range(0,n,2):a.axhspan(iy-.46,iy+.46,color='#f2f6f8',zorder=-5)
 a.grid(axis='x',color='#DBE3E9',lw=.6)
 return a
def legend(pos,style=(('s',G,'Static'),('o',B,'AdaDIP'))):
 fig.legend([Line2D([],[],marker=k,color=c,lw=0,ms=5) for k,c,s in style],[s for k,c,s in style],loc='upper center',bbox_to_anchor=pos,frameon=False,ncol=2,handletextpad=.2,columnspacing=1.4,borderpad=0)
def pair(a,x,y,colors=(G,B),offset=0):
 r=np.arange(len(x))
 for j,(v,w) in enumerate(zip(x,y)):a.plot([v,w],[j-offset,j+offset],color="#A8B7C3",lw=1.3)
 for v,c,k,dy in zip([x,y],colors,['s','o'],[-offset,offset]):
  a.scatter(v,r+dy,color=c,marker=k,s=22,zorder=3)
def save(n):
 for typ in ['png','pdf']:fig.savefig(base/f'Fig{n}.{typ}',dpi=500)
 fig.savefig(base/f'preview{n}.png',dpi=105);plt.close(fig)
def pick(d,col):return d.iloc[[0,2],col].to_numpy(float)
start(5.45)
x,y=np.vstack([pt.loc[['static','full'],'RIV'],pick(u,5),pick(m,4),pick(e,4),pick(z,3)]).T
a=panel([.208,.57,.422,.32],'Variance explained','a',5,['New York · cost','US diabetes · stay','Medicare · payment','Europe · mean stay','Zigong · stay'])
a.set_xlim(0,111);a.set_xticks(range(0,101,20));a.set_xlabel('RIV (%)')
for i,(v,w) in enumerate(zip(x,y)):
 for q,d,c in [(v,-.154,G),(w,.154,B)]:
  a.hlines(i+d,0,q,color=c,lw=1.3);a.scatter(q,i+d,color=c,s=19,marker='s' if d<0 else 'o',zorder=3);a.text(q+1.4,i+d,f'{q:.2f}',va='center',color=c,fontsize=7.6)
legend((.485,.997),(('s',G,'Static grouping'),('o',B,'AdaDIP')))
b=panel([.725,.57,.25,.32],'Gain in RIV','b',5)
b.set_xlim(0,12.5);b.set_xticks([0,3,6,9,12]);b.set_xlabel('Percentage points')
for i,v in enumerate(y-x):
 b.hlines(i,0,v,color=B,lw=2);b.scatter(v,i,color=B,s=28);b.text(v+.48,i,f'+{v:.2f}',va='center',color=B,weight='bold')
eu=pd.read_csv(base/'Europe26.csv').iloc[:-1].copy()
eu['gain']=eu.FullRIV-eu.StaticRIV
eu=eu.sort_values('gain',ascending=False)
c=fig.add_axes([.09,.107,.885,.264])
c.set_title('c   Change in variance explained by country',loc='left',weight='bold',fontsize=9,pad=11)
c.bar(range(26),eu.gain,color=np.where(eu.gain>0,B,O),width=.76)
c.set_xticks(range(26),eu.Country,fontsize=7.4);c.set_xlim(-.6,25.6);c.axhline(0,color=ink,lw=.65);c.grid(axis='y',color='#DFE7EA',lw=.5);c.set_ylabel('Percentage points');c.set_xlabel('Held-out country')
save(1)
start(4.08)
models=['static','M2','APR','APRsev','noSN','status_split_only','status_ridge_only','full']
P,L,H=[q.loc[models] for q in (pt,lo,hi)]
for i,(left,name,col) in enumerate(zip([.225,.49,.765],['Cost RIV','Outlier rates','Rate gap'],['RIV','sn','gap'])):
 a=panel([left,.16,.2,.68],name,'abc'[i],8,['Static','Adaptive groups','APR-DRG','APR-DRG + severity','Neither','Splitting only','Calibration only','Both (AdaDIP)'] if not i else None)
 a.axhspan(6.52,7.48,color="#DFF0F0",zorder=-2);a.axhline(3.5,c='#9DAFB7',lw=.7,ls='--')
 if i==1:
  pair(a,P.other,P.sn,(T,O));a.set_xlim(4,25);a.set_xticks([5,10,15,20,25])
 else:
  for j,v in enumerate(P[col]):
   c=G if j<4 else B
   a.hlines(j,L[col].iloc[j],H[col].iloc[j],color=c,lw=1.3);a.scatter([L[col].iloc[j],H[col].iloc[j]],[j,j],marker='|',s=20,c=c);a.scatter(v,j,s=20,color=c)
  if i==2:a.axvline(0,c=G,lw=.8,ls='--')
 a.set_xlabel(['RIV (%)','Admissions (%)','Percentage points'][i])
legend((.62,.995),(('s',T,'Other hospitals'),('o',O,'Safety-net hospitals')))
save(2)
start(3.85)
d=ny('m1');a=panel([.185,.19,.22,.61],'Code recovery','a',3,['All cases','Accepted cases','Coverage'])
for i in [0,1]:
 v=d.iloc[i,2:5].to_numpy(float)
 for j,val in enumerate(v):
  k=j+(.13 if i else -.13)
  a.scatter(val,k,c=[G,B][i],marker=['s','o'][i],s=20);a.text(val-.55,k,f'{val:.2f}',va='center',ha='right',color=[G,B][i],fontsize=7.8)
a.set_xlim(89,100);a.set_xticks([90,95,100]);a.set_xlabel('Percentage')
legend((.26,.993),(('s',G,'Admissions'),('o',B,'Hospitals')))
r=ny('m4')
for j,col in enumerate(['RIV_percent','MAE']):
 a=panel([.515+j*.257,.19,.203,.61],['Change in RIV','Change in error'][j],'bc'[j],5,['25%','15%','10%','5%','All'] if not j else None)
 s=r.pivot(index='seed',columns='delta',values=col)
 a.axvline(0,color=G,lw=.8,ls='--')
 for i,k in enumerate([.25,.15,.10,.05,0]):
  v=s[k]-s[np.inf]
  a.hlines(i,v.min(),v.max(),color="#BED0D9",lw=1.2);a.scatter(v,i+np.linspace(-.21,.21,len(v)),s=11,alpha=.72,c='#8197AB')
  a.scatter(v.mean(),i,c=O,marker='D',s=23,zorder=4)
 a.set_xlabel(['Percentage points','US dollars'][j])
legend((.735,.993),(('o','#8197AB','Partition'),('D',O,'Mean')))
save(3)
start(3.3)
a=panel([.172,.21,.33,.59],'Outlier rate ratios','a',4,['US diabetes','Medicare','Europe','Zigong'])
a.set_xscale('log');a.set_xlim(.53,4.4);a.set_xticks([.6,1,2,3,4],['0.6','1','2','3','4']);a.minorticks_off();a.axvspan(.53,1,color='#e3f2f1',alpha=.56,zorder=-2);a.axvline(1,ls='--',c=G,lw=.9)
pair(a,*np.vstack([pick(d,-1) for d in [u,m,e,z]]).T,offset=.11)
a.set_xlabel('Rate ratio (log scale)')
b=panel([.708,.21,.262,.59],'US diabetes','b',3,['Specialty','Patient','Known specialty\nonly'])
pair(b,u.RIV_pct[::3].values,u.RIV_pct[2::3].values)
b.set_xlim(10,32);b.set_xlabel('RIV (%)')
legend((.51,.99))
for i,(v,w) in enumerate(zip(u.RIV_pct[::3],u.RIV_pct[2::3])):
 b.text(v-.8,i,f"{v:.1f}",va="center",ha="right",color=G);b.text(w+.8,i,f"{w:.1f}",va="center",color=B,weight="bold")
b.set_xlim(9,35);save(4)

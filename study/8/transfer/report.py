from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
x=pd.read_csv('draws.csv')
assert len(x)==50*5*(4+8*6)
assert not x.duplicated(['design','country','repeat','pct','model']).any()
m=x.groupby(['design','country','pct','model']).MAE.mean().unstack()
m.to_csv('countries.csv')
avg=m.groupby(level=['design','pct']).mean()
avg.to_csv('macro.csv')
out=[]
for design in ['future','blocked']:
    u=m.loc[design]
    base=u.xs(0,level='pct').AdaDIP
    draws=np.random.default_rng(141).integers(0,len(base),(10000,len(base)))
    for f,v in u.groupby(level='pct'):
        v=v.droplevel('pct').assign(Zero=base)
        for name in v.drop(columns='AdaDIP').dropna(axis=1):
            delta=v.AdaDIP-v[name]
            lo,hi=np.quantile(delta.to_numpy()[draws].mean(axis=1),[.025,.975])
            out.append([design,f,name,delta.mean(),lo,hi,(delta<0).sum(),len(v)])
d=pd.DataFrame(out,columns='design pct comparator delta lo hi wins countries'.split())
d.to_csv('paired.csv',index=False)
print(d.query("design=='future' and comparator in ['Local AdaDIP','Age','LightGBM']").round(4).to_string(index=False))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.6,'xtick.major.size':2,'ytick.major.size':2})
fig,(a,b)=plt.subplots(1,2,figsize=(7.12,3.14))
fig.subplots_adjust(left=.084,right=.982,bottom=.28,top=.85,wspace=.31)
colors=['#006E74','#9D470B','#51428E']
for ax,letter,title in [(a,'a','Forecast error in 2021'),(b,'b','Transfer minus local fit')]:
    ax.text(-.155,1.087,letter,weight='bold',fontsize=11,transform=ax.transAxes,va='baseline')
    ax.text(0,1.087,title,weight='bold',fontsize=9,transform=ax.transAxes,va='baseline')
    ax.grid(axis='y',color='#e5e8ea',lw=.55);ax.set_axisbelow(True)
    ax.set_xlabel('Local training cells used (%)',labelpad=4)
u=avg.loc['future']
for i,(k,label,ls) in enumerate([('AdaDIP','Transferred AdaDIP','-'),('Local AdaDIP','Local AdaDIP','--'),('Age','Transferred age strata',':')]):
    a.plot(range(7),u[k],marker=['o','s','^'][i],ms=3.2,color=colors[i],lw=1.25,label=label,ls=ls)
a.set_xticks(range(7),u.index)
a.set_ylabel('Mean absolute error (days)')
a.set_ylim(1.8,3.85)
b.axhline(0,color='#333',lw=.75)
for i,design in enumerate(['future','blocked']):
    z=d.query("design==@design and comparator=='Local AdaDIP'")
    b.errorbar(np.arange(6)+(i-.5)*.18,z.delta,yerr=[z.delta-z.lo,z.hi-z.delta],color=colors[i],fmt=['o','s'][i],ms=3.3,capsize=2,lw=.95,label=['2021, 24 countries','Blocked, 26 countries'][i])
b.set_xticks(range(6),z.pct);b.set_ylabel('Paired MAE difference (days)')
b.set_xlim(-.55,5.55)
for ax in [a,b]:ax.legend(frameon=False,ncol=1,loc='upper right' if ax==a else 'lower right',fontsize=7,handlelength=1.7,handletextpad=.6)
fig.savefig('Transfer.pdf',bbox_inches='tight',pad_inches=.05)
fig.savefig('Transfer.png',bbox_inches='tight',pad_inches=.05,dpi=240)

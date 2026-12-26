"""Rebuild figures 3 and 4 from the aggregate Source_Data.zip."""
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt

D=Path(__file__).resolve().parent
path=next(p for p in (D/'Source_Data.zip',D.parent/'Proof'/'Source_Data.zip',Path('Source_Data.zip')) if p.is_file())
def read(name):
    with ZipFile(path) as z:
        with z.open(name+'.csv') as f:return pd.read_csv(f)
blue,orange,gray,violet='#254D8A','#B54E19','#555B65','#806299'
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':7.6,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#474D56','axes.linewidth':.6,'xtick.labelsize':7.1,'ytick.labelsize':7.1,'xtick.major.size':2,'ytick.major.size':2,'xtick.major.width':.55,'ytick.major.width':.55,'legend.fontsize':7.3,'legend.frameon':False,'legend.handlelength':1.7,'legend.handletextpad':.5,'legend.columnspacing':1.2,'lines.markersize':3.8,'lines.linewidth':1.3})
def axes(f,x,w,name,y=.244,h=.59):
    a=f.add_axes([x,y,w,h])
    a.set_title(name,fontsize=8.6,weight='bold',loc='left',pad=10,x=-.08)
    a.set_axisbelow(True)
    return a
def save(f,n):
    f.savefig(D/f'Fig{n}.pdf',metadata={'CreationDate':None})
    plt.close(f)
cur=read('results/curve')
m=read('paired_targets').groupby('model').mean(numeric_only=True).sort_values('diverse')
assert len(m)==4 and abs(m.loc['AdaDIP','gain']-.470)<.001
f=plt.figure(figsize=(7,2.94))
for j,(d,x,title) in enumerate([('All',.074,'a   All available cells'),('Fixed',.372,'b   Fixed sample size')]):
    a=axes(f,x,.237,title)
    a.grid(axis='y',color='#DEE2E7',lw=.55)
    for model,label,fmt,c in [('Static','Static','s--',gray),('Age','Age strata','^:',orange),('AdaDIP','AdaDIP','o-',blue)]:
        sub=cur[(cur.design==d)&(cur.model==model)]
        a.plot(sub.k,sub.MAE,fmt,c=c,label=label)
    a.set(xlim=(0,26),ylim=(2.79,3.89),xticks=[1,5,10,15,20,25],yticks=np.arange(2.8,3.81,.2),xlabel='Source countries')
    if j==0:
        a.set_ylabel('Mean absolute error (days)')
        f.legend(*a.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.338,.006),ncol=3)
a=axes(f,.743,.234,'c   Matched cells')
a.grid(axis='x',color='#DEE2E7',lw=.55)
for i,(_,t) in enumerate(m.iterrows()):
    a.plot([t.diverse,t.single],[i,i],color='#afb8c4',lw=1.4)
    for col,fmt,c,name in [('single','s',gray,'1 source'),('diverse','o',blue,'25 sources')]:
        a.plot(t[col],i,fmt,c=c,ms=4.6,label=name if i==0 else None)
a.set(yticks=range(4),yticklabels=['Age strata' if s=='Age' else s for s in m.index],ylim=(3.48,-.48),xlim=(3,4),xticks=[3,3.3,3.6,3.9],xlabel='MAE (days)')
a.tick_params(axis='y',length=0)
f.legend(*a.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.83,.006),ncol=2,title=None,handlelength=1)
save(f,3)
m=read('means').set_index('model')
z=read('transfer/paired').query("comparator=='Local AdaDIP'")
f=plt.figure(figsize=(7,3.20))
a=axes(f,.083,.39,'a   Forecasts for 2021',.268,.586)
a.grid(axis='y',color='#DEE2E7',lw=.55)
x=np.arange(6)
for key,label,c,fmt in [('AdaDIP','Transfer',blue,'o-'),('Local AdaDIP','Local fit',orange,'s--'),('Equal AdaDIP','Equal blend',gray,'x:'),('10 AdaDIP','Count blend',violet,'^-.')]:
    a.plot(x,m.loc[key],fmt,c=c,label=label)
a.set(xticks=x,xticklabels=m.columns,ylim=(1.75,3.87),yticks=np.arange(2,3.8,.5),xlabel='Local history available (%)',ylabel='Mean absolute error (days)')
f.legend(*a.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.278,.005),ncol=2)
a=axes(f,.595,.38,'b   Transfer minus local fit',.268,.586)
a.grid(axis='y',color='#DEE2E7',lw=.55)
a.axhline(0,c='#373D47',lw=.75)
for ds,name,c,fmt,k in [('future','Forecast (24 countries)',blue,'o',-.104),('blocked','Blocked (26 countries)',orange,'s',.104)]:
    t=z[z.design==ds].sort_values('pct')
    assert list(t.pct)==[1,5,10,25,50,100]
    a.errorbar(x+k,t.delta,yerr=[t.delta-t.lo,t.hi-t.delta],fmt=fmt,color=c,lw=1,ms=3.7,capsize=2,label=name)
a.set(xticks=x,xticklabels=m.columns,ylim=(-1.43,.49),yticks=[-1.25,-1,-.75,-.5,-.25,0,.25],xlabel='Local history available (%)',ylabel='Difference in MAE (days)')
f.legend(*a.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.78,.005))
save(f,4)

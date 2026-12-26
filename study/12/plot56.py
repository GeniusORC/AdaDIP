from pathlib import Path
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import os
D=Path(__file__).resolve().parent
def load(path):
    return pd.read_csv(Path(os.getenv('SOURCE_ROOT',D.parent))/path)
mpl.rcParams.update({'pdf.fonttype':42,'font.size':7.7,'axes.linewidth':.6,'axes.edgecolor':'#798492','xtick.major.size':2.5,'xtick.major.width':.5,'xtick.color':'#353b44','ytick.major.size':0,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False})
blue,orange,slate='#224D8A','#AF4B17','#505A66'
def titles(f,loc,names):
    for l,x,t in zip('abc',loc,names):
        f.text(x,.91,l,ha='left',va='baseline',fontsize=10,fontweight='bold')
        f.text(x+.033,.91,t,ha='left',va='baseline',fontsize=8.5,fontweight='bold')
def key(f,labels,markers,colors,x=.5):
    f.legend([Line2D([],[],color=c,marker=m,lw=0,ms=4.5) for c,m in zip(colors,markers)],labels,loc='lower center',bbox_to_anchor=(x,-.005),ncol=2,handletextpad=.12,columnspacing=1.7,frameon=False)
def setup(ax,n):
    ax.set_ylim(n-.45,-.55)
    ax.set_yticks([])
    ax.set_axisbelow(True)
    ax.grid(axis='x',lw=.45,color='#DDE2E8')
r=load('Final/replay/results/hospital.csv').query('design=="TimePrior"')
names=['Static','M2','Static + calibration','AdaDIP','XGBoost','LightGBM']
z=r[r.threshold==2].set_index('model').loc[names]
f=plt.figure(figsize=(7,2.95))
a,b,c=[f.add_axes([x,.255,w,.59]) for x,w in [(.196,.196),(.446,.214),(.717,.273)]]
titles(f,[.017,.418,.689],['Cost prediction','Underprediction rates','Gap by threshold'])
setup(a,6);setup(b,6)
ys=np.arange(6)
for ax in (a,b):
    ax.axhspan(2.52,3.48,color='#edf2fa',zorder=-1)
a.set_yticks(ys,['Static','Adaptive','Static + calibration','AdaDIP','XGBoost','LightGBM'])
a.get_yticklabels()[3].set_fontweight('bold')
a.set_xlim(14100,17900);a.set_xticks([14500,16000,17500],['14,500','16,000','17,500']);a.set_xlabel('MAE (USD)')
for i,p in enumerate(z.MAE):
    a.plot(p,i,'o',ms=4,color=blue if i==3 else slate);a.text(p+175,i,f'{p:,.0f}',va='center',fontsize=7.1)
b.hlines(ys,z.other,z.sn,color='#9AA2AE',lw=1)
b.scatter(z.other,ys,c=blue,s=15,marker='s',zorder=3)
b.scatter(z.sn,ys,c=orange,s=18,zorder=3)
b.set_xlim(8,31);b.set_xticks([10,15,20,25,30]);b.set_xlabel('Admissions (%)')
m=r.pivot(index='model',columns='threshold',values='gap').loc[names]
cm=LinearSegmentedColormap.from_list('gap',['#F4F6FA','#B2C6E3','#204880'])
for j,col in enumerate(m):
    for i,t in enumerate(m[col]):
        c.add_patch(Rectangle((j-.5,i-.5),1,1,fc=cm(t/24),edgecolor='white',lw=1))
        c.text(j,i,f'{t:.1f}',ha='center',va='center',fontsize=7.8,color='white' if t>17 else '#101820')
c.set(xlim=(-.5,3.5),ylim=(5.55,-.45),yticks=[],xticks=range(4),xticklabels=[f'{t:g}×' for t in m],xlabel='Multiple of predicted cost')
key(f,['Other hospitals','Safety-net hospitals'],['s','o'],[blue,orange])
f.savefig(D/'Fig5.pdf');plt.close(f)
x=load('Study/chain/cluster.csv')
y=load('Study/chain/case_cells.csv').pivot(index=['M1','M2','M3'],columns='M4',values='MAE')
f=plt.figure(figsize=(7,3.15))
a,b,c=[f.add_axes([x,.238,w,.60]) for x,w in [(.15,.238),(.444,.218),(.796,.18)]]
titles(f,[.015,.414,.69],['Module effect on MAE','Effect on rate gap','Effect of M4 on MAE'])
for ax,metric in zip((a,b),['MAE','gap']):
    setup(ax,4)
    ax.axvline(0,lw=.75,c=slate)
    for t,o,m,col in [('marginal',-.16,'o',blue),('conditional',.16,'D',orange)]:
        q=x[(x.type==t)&(x.metric==metric)]
        ax.errorbar(q.estimate,np.arange(4)+o,xerr=[q.estimate-q.low,q.high-q.estimate],fmt=m,color=col,ms=4,lw=1,capsize=2,mew=.7)
a.set_yticks(range(4),['M1  Recovery','M2  Grouping','M3  Calibration','M4  Updating'])
a.set_xlim(-1000,380);a.set_xticks([-900,-600,-300,0,300]);a.set_xlabel('Change in MAE (USD)')
b.set_xlim(-12.9,5);b.set_xticks([-12,-8,-4,0,4]);b.set_xlabel('Change (percentage points)')
setup(c,8);c.axvline(0,lw=.7,c=slate)
for i,(k,v) in enumerate((y[1]-y[0]).items()):
    for j,t in enumerate(k):
        c.plot(-445+106*j,i,'s',ms=4.5,mew=.65,mec=slate,mfc=slate if t else 'white',clip_on=False)
    c.barh(i,v,color=orange if v>0 else blue,height=.54)
    c.text(max(v,0)+20,i,f'{v:+.0f}'.replace('-','−'),ha='left',va='center',fontsize=7)
for j,t in enumerate(['M1','M2','M3']):
    c.text(-445+106*j,-.68,t,ha='center',fontsize=6.3)
c.set_xlim(-150,665);c.set_xticks([0,250,500]);c.set_xlabel('Change in MAE (USD)')
key(f,['Average over eight settings','Other modules enabled'],['o','D'],[blue,orange],.36)
f.savefig(D/'Fig6.pdf')

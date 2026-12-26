from pathlib import Path
import matplotlib.pyplot as plt,numpy as np,pandas as pd
root=Path(__file__).resolve().parent
d=pd.read_csv(root/'results.csv').query("pop=='seen2021' and metric=='MAE'")
x=d[d.comparator=='Frozen'].set_index('rule')
plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'axes.edgecolor':'#627586','xtick.major.size':2,'ytick.major.size':2})
f,(a,b)=plt.subplots(1,2,figsize=(7.1,2.85))
f.subplots_adjust(left=.083,right=.97,top=.81,bottom=.23,wspace=.62)
for ax,label in zip([a,b],['a   Gain over frozen weights','b   Joint rule minus comparator']):
 ax.set_title(label,loc='left',fontsize=9,fontweight='bold',pad=11)
 ax.set_axisbelow(True)
for name,col,mark in [('Volume','#a85a2a','^'),('MAE','#455e89','s'),('Joint','#007876','o')]:
 i=np.array([15,30,60,90,120,180])
 a.plot(i,-x.loc[[name+str(k) for k in i]].delta,marker=mark,color=col,lw=1.2,ms=3.5,label=name)
a.grid(axis='y',color='#dfe5e7',lw=.6)
a.set(xticks=[15,30,60,90,120,180],xlabel='Groups revised',ylabel='MAE reduction (USD)',ylim=(0,255))
a.legend(frameon=False,fontsize=7,loc='lower right')
z=d[d.rule=='Joint60'].set_index('comparator')
b.axvline(0,color='#81929a',lw=.7,ls='--')
for r,n in enumerate(['Shrink','Eligible','MAE60','Volume60','Drift60','Frozen']):
 t=z.loc[n]
 b.errorbar(t.delta,r,xerr=[[t.delta-t.lo],[t.hi-t.delta]],fmt='o',ms=4,capsize=2,color='#007876' if t.hi<0 else '#455e89',lw=1.1)
b.set(yticks=range(6),yticklabels=['All 929','Eligible 512','MAE 60','Volume 60','Drift 60','Frozen'],ylim=(-.55,5.55),xticks=[-200,-100,0,100,200],xlabel='Difference in MAE (USD)')
for ext in ['pdf','png']:f.savefig(root.parent/('Fig11.'+ext),dpi=145)

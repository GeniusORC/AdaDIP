"""Generate Fig. 7 from Software 10 / ny outputs. Pass the ny directory as argument."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
src=Path(sys.argv[1]) if len(sys.argv)>1 else p.parent/'Extension/ny'
years=[2022,2023,2024]
d=pd.concat([pd.read_csv(src/f'results{y}.csv') for y in years])
d=d.query("pop=='training' and rule=='Joint60' and metric=='MAE'")
s=pd.read_csv(src/'summary.csv').set_index(['testyear','rule'])
blue,orange,slate='#254D8A','#B54E19','#656D7B'
plt.rcParams.update({'font.size':7.8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.linewidth':.6,'axes.edgecolor':slate,'xtick.major.size':2.5,'ytick.major.size':0,'text.color':'#181818','axes.labelcolor':'#181818','xtick.color':'#303030','ytick.color':'#303030'})
fig,axs=plt.subplots(2,2,figsize=(7,4.23))
fig.subplots_adjust(left=.085,right=.958,top=.897,bottom=.175,wspace=.31,hspace=.95)
ys=np.arange(3)[::-1]
titles=['Joint 60 versus full shrinkage','Joint 60 versus volume 60','High-Medicaid hospitals','Other hospitals']
for i,ax in enumerate(axs.flat):
 ax.set(yticks=ys,yticklabels=years,ylim=(-.5,2.52))
 ax.set_axisbelow(True)
 ax.grid(axis='y',color='#e0e4ea',lw=.6)
 for offset,txt,size in [(-.19,'abcd'[i],10),(0,titles[i],8.6)]:
  ax.text(offset,1.10,txt,weight='bold',color='black',size=size,transform=ax.transAxes,va='baseline')
 if i<2:
  ax.set(xlim=(-285,218),xticks=[-200,-100,0,100,200],xlabel='Difference in MAE (US$ per admission)')
  ax.axvline(0,c=slate,ls=(0,(3,3)),lw=.65)
  for y,year in zip(ys,years):
   q=d[(d.testyear==year)&(d.comparator==['Shrink','Volume60'][i])].iloc[0]
   ax.errorbar(q.delta,y,xerr=[[q.delta-q.lo],[q.hi-q.delta]],fmt='o',ms=4.2,c=blue,lw=1.1,capsize=2)
   ax.text(q.delta,y+.17,f'{q.delta:+.0f}'.replace('-','−'),ha='center',color=blue,fontsize=7.3)
 else:
  ax.set(xlim=(6,21),xticks=[6,9,12,15,18,21],xlabel='Severe underprediction (%)')
  for name,label,c,marker,offset in [('Frozen','Frozen weights',slate,'s',.17),('Joint60','Joint selection (60)',blue,'o',0),('Shrink','Full shrinkage',orange,'^',-.17)]:
   vals=[s.loc[(year,name),['sn','other'][i-2]] for year in years]
   ax.plot(vals,ys+offset,marker,ms=4.4,c=c,mfc='white' if name=='Frozen' else c,mew=.9,label=label)
fig.legend(*axs[1,0].get_legend_handles_labels(),loc='lower center',frameon=False,ncol=3,fontsize=7.8,handletextpad=.1,columnspacing=2.2,bbox_to_anchor=(.5,.008))
fig.savefig(p/'Fig7.pdf')

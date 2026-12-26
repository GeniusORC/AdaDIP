import numpy as np
import pandas as pd, matplotlib.pyplot as plt
d=pd.read_csv('mechanism.csv')
s=pd.read_csv('sensitivity.csv').rename(columns={'target':'country','repeat':'rep'}).replace({'diverse':'mixed'})
m=d.merge(s,validate='one_to_one')
assert len(m)==520 and (m.mae-m.AdaDIP).abs().max()<1e-8
z=d.groupby(['country','design']).mean(numeric_only=True).unstack()
a=(z.mae.single-z.mae.mixed).sort_values()
b=(z.ensemble.single-z.ensemble.mixed)[a.index]
f,axs=plt.subplots(1,2,figsize=(7,5.2),sharey=True)
for ax,x,t,c in zip(axs,[a,b],['a   Individual fits','b   Averaged predictions'],['#006F78','#A04527']):
 ax.axvspan(0,max(x)*1.08,color='#edf6f4',zorder=-2);ax.axvline(0,color='#172F44',lw=.8)
 ax.hlines(range(26),0,x,color=np.where(x>0,'#007972','#ba4b23'),lw=1.2)
 ax.scatter(x,range(26),c=np.where(x>0,'#007972','#ba4b23'),s=19)
 ax.set_yticks(range(26),x.index,fontsize=8)
 ax.spines[:].set_visible(False)
 ax.tick_params(length=0,labelsize=8)
 ax.set_title(t.replace('   ','  '),loc='left',weight='bold',fontsize=11,color='#172F44')
 ax.set_xlabel('Single minus mixed error (days)',fontsize=9)
 ax.grid(axis='x',alpha=.18)
f.tight_layout()
f.savefig('FigS3.pdf')

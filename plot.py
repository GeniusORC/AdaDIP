import matplotlib.pyplot as plt,pandas as pd,numpy as np
from pathlib import Path
import sys
out=Path(sys.argv[1])
d=pd.read_csv(out/'ny/point.csv',index_col=[0,1,2]).sort_index().loc['LHO','cost'].loc[['static','M2','full','noSN','APR','APRsev']]
fig,ax=plt.subplots(figsize=(7,3.1),layout='constrained')
y=np.arange(6)
ax.hlines(y,d.other,d.sn,color='#a3afbb',lw=2)
for c,color,name in [('sn','#a94222','Safety-net hospitals'),('other','#116978','Other hospitals')]:
 ax.scatter(d[c],y,s=56,color=color,label=name,zorder=3)
ax.set_yticks(y,['Static grouping','Adaptive grouping','AdaDIP','AdaDIP without status','APR-DRG','APR-DRG with severity'])
ax.invert_yaxis();ax.set_xlim(0,25);ax.set_xlabel('Admissions with observed cost above twice the prediction (%)')
ax.legend(loc='lower center',bbox_to_anchor=(.48,1),ncol=2,frameon=False)
ax.spines[:].set_visible(False);ax.grid(axis='x',color='#e1e6ea');ax.tick_params(length=0,pad=6)
fig.savefig(out/'Fig1.png',dpi=350)
fig.savefig(out/'Fig1.pdf')

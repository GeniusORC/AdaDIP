import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'pdf.fonttype':42,'axes.edgecolor':'#a1aaae','axes.labelcolor':'#203546','text.color':'#203546','xtick.color':'#203546','ytick.color':'#203546'})
data=pd.read_csv('cluster.csv')
fig,axes=plt.subplots(1,2,figsize=(7.15,2.88))
fig.subplots_adjust(left=.205,right=.98,bottom=.285,top=.865,wspace=.16)
for i,(metric,ax) in enumerate(zip(['MAE','gap'],axes)):
 ax.set_title(['a   Prediction error','b   Severe underestimation gap'][i],loc='left',fontweight='bold',fontsize=9,pad=8)
 ax.set_xlabel(['Change in MAE (US$)','Change in gap (percentage points)'][i])
 ax.axvline(0,color='#495562',linewidth=.8,zorder=1)
 ax.set_axisbelow(True)
 ax.grid(axis='x',linewidth=.45,color='#dce0e4')
 ax.set_ylim(-.48,3.48)
 ax.set_yticks([3,2,1,0],['M1  Recovery','M2  Grouping','M3  Calibration','M4  Updating'] if i==0 else ['']*4)
 ax.tick_params(axis='both',length=0,pad=5)
 ax.set_xticks([[-900,-600,-300,0,300],[-12,-8,-4,0,4]][i])
 ax.set_xlim([(-1000,400),(-13,5.5)][i])
 for j,(kind,col,shape,label) in enumerate([('marginal','#007878','o','Average over eight settings'),('conditional','#ac512b','D','All other modules enabled')]):
  sub=data[(data.metric==metric)&(data.type==kind)]
  ax.errorbar(sub.estimate,np.arange(3,-1,-1)+(.12 if j==0 else -.12),xerr=[sub.estimate-sub.low,sub.high-sub.estimate],color=col,marker=shape,linestyle='none',markersize=4,capsize=2,lw=1.15,label=label)
fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,frameon=False,loc='lower center',bbox_to_anchor=(.55,0))
fig.savefig('Factorial.pdf')
fig.savefig('Factorial.png',dpi=190)

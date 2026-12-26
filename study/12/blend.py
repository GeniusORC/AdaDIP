import matplotlib.pyplot as plt
import pandas as pd,numpy as np
plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'axes.edgecolor':'#627586','xtick.major.size':2,'ytick.major.size':2})
m=pd.read_csv('means.csv',index_col=0)
fig,axs=plt.subplots(1,2,figsize=(7.1,3.1))
fig.subplots_adjust(left=.088,right=.978,top=.84,bottom=.30,wspace=.32)
for ax,base,letter in zip(axs,['AdaDIP','LightGBM'],'ab'):
 ax.set_axisbelow(True);ax.grid(axis='y',color='#dce4e7',lw=.6)
 for prefix,label,c,sty in [('','Corrected transfer','#385b85','s--'),('Local ','Local fit','#ae4c17','^:'),('Equal ','Equal weights','#887990','x-.'),('10 ','Diagnosis-weighted','#00796b','o-')]:
  ax.plot(range(6),m.loc[prefix+base],sty,label=label,color=c,lw=1.25,ms=3.7,markeredgewidth=.8)
 ax.set_xticks(range(6),m.columns)
 ax.set_xlabel('Local history available (%)')
 ax.set_ylim(1.75,4.45)
 ax.text(-.145,1.085,letter,transform=ax.transAxes,fontweight='bold',fontsize=10)
 ax.text(.0,1.085,base,transform=ax.transAxes,fontweight='bold',fontsize=9)
axs[0].set_ylabel('Mean absolute error (days)')
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,fontsize=7.5,columnspacing=1.4)
fig.savefig('FigS4.pdf');fig.savefig('FigS4.png',dpi=170)

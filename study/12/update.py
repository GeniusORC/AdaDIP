import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter
from pathlib import Path
import pandas as pd,os
os.chdir(Path(__file__).resolve().parent)
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.edgecolor':'#94a3af','axes.linewidth':.55,'pdf.fonttype':42})
df=pd.read_csv('masked_hospital.csv').query("reference=='Frozen'").set_index(['rule','metric'])
fig,axes=plt.subplots(1,4,figsize=(7.15,2.8))
fig.subplots_adjust(left=.205,right=.975,top=.805,bottom=.19,wspace=.28)
labels=['Joint60','Joint30','Joint15','MAE60','MAE30','MAE15','Guarded','Shrink']
names=['Joint, 60','Joint, 30','Joint, 15','MAE only, 60','MAE only, 30','MAE only, 15','Guarded','All groups']
for j,(ax,var,title) in enumerate(zip(axes,['MAE','gap','sn','other'],['MAE','Rate gap','Safety-net','Other'])):
 ax.axvline(0,color='#586673',ls=(0,(3,2)),lw=.85)
 ax.set_yticks(range(8),names if j==0 else ['']*8)
 ax.tick_params(length=0,pad=4)
 ax.set_ylim(-.6,7.55)
 for i,rule in enumerate(labels):
  row=df.loc[(rule,var)]
  c='#06756e' if i<3 else '#ac551b' if i<6 else '#47596b'
  ax.plot([row.low,row.high],[i]*2,color=c,lw=1.2)
  ax.scatter(row.pooled_delta,i,s=23,color=c,marker='o' if i<3 else 's' if i<6 else '^',ec='white',linewidth=.45,zorder=3)
 for y in [2.5,5.5]:
  ax.axhline(y,color='#ccd2d8',lw=.55)
 ax.set_title('abcd'[j]+'   '+title,loc='left',weight='bold',fontsize=9,pad=9)
 ax.set_xlabel('Change (USD)' if j==0 else 'Change (pp)',fontsize=8)
 ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'.replace('-','−')))
 ax.set_xlim(*[(-305,40),(-1.6,2.7),(-3.7,.7),(-4.5,.75)][j])
 ax.set_xticks([[-300,-200,-100,0],[-1,0,1,2],[-3,-2,-1,0],[-4,-3,-2,-1,0]][j])
print(df.groupby(level=1).agg({'low':'min','high':'max'}))
for ext in ['pdf','png']:fig.savefig('update.'+ext,dpi=210,bbox_inches='tight',pad_inches=.065)

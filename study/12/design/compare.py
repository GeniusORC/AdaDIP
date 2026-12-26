import pandas as pd, numpy as np
import matplotlib.pyplot as plt
b=pd.read_csv('balanced.csv')
assert len(b)==5200 and not b.isna().any().any()
g=b.groupby(['target','model','design']).MAE
assert g.size().eq(25).all()
x=g.mean().unstack();x['gain']=x.single-x.diverse
x.to_csv('paired_targets.csv')
z=x.groupby(level='model').mean()
y=x.gain.unstack()
print(z,y.gt(0).sum(),y.median(),(y.AdaDIP-y.Static).describe())
plt.rcParams.update({'font.family':'Arial','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#9caeb4','ytick.major.size':0,'axes.axisbelow':True})
f=plt.figure(figsize=(7.1,4.65));G='#516E86';T='#00766F';O='#BD522B'
a=f.add_axes([.19,.64,.75,.267])
a.text(.98,1.13,'●  Mixed      ■  Single',ha='right',transform=a.transAxes,fontsize=8,color=G)
for j,m in enumerate(['Static','Age','AdaDIP','LightGBM']):
 u,v=z.loc[m,['single','diverse']]
 a.plot([u,v],[j,j],color='#B2C3CD',lw=2)
 for value,c,k,offset,ha in [(u,G,'s',.025,'left'),(v,T,'o',-.025,'right')]:
  a.scatter(value,j,s=28,color=c,marker=k,zorder=3);a.text(value+offset,j,f'{value:.3f}',color=c,va='center',ha=ha)
a.set_yticks(range(4),['Static','Age grouping','AdaDIP','LightGBM']);a.invert_yaxis();a.set_xlim(z.diverse.min()-.15,z.single.max()+.15);a.set_xlabel('Mean absolute error (days)');a.grid(axis='x',lw=.55,color='#dae4eb')
a.set_title('a   Prediction error by training design',fontsize=10,loc='left',weight='bold',pad=9)
a=f.add_axes([.11,.14,.85,.31]);data=y.sort_values('AdaDIP')
a.vlines(range(26),0,data.AdaDIP,color=T,lw=1.3);a.scatter(range(26),data.AdaDIP,color=T,s=22);a.axhline(data.AdaDIP.mean(),ls='--',c=G,lw=.8);a.text(0,data.AdaDIP.mean()+.03,'Country mean',fontsize=8,color=G);a.axhline(0,color=G,lw=.8);a.grid(axis='y',lw=.55,color='#dae4eb');a.set_xticks(range(26),data.index,fontsize=7.4);a.set_xlim(-.7,25.7);a.set_ylabel('Reduction in MAE (days)');a.set_xlabel('Held-out country')
a.set_title('b   Reduction in AdaDIP error by country',loc='left',fontsize=10,weight='bold',pad=10)
for ext in ['pdf','png']:f.savefig('Fig3.'+ext,dpi=450)
f.savefig('sample.png',dpi=100)

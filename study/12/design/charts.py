import pandas as pd,numpy as np, matplotlib.pyplot as plt
from pathlib import Path
C='#00766F';G='#556E87';O='#BE5029';N='#172F44';P='#8554A2'
plt.rcParams.update({'font.family':'Arial','font.size':9,'text.color':N,'axes.edgecolor':'#A6B6C2','axes.labelcolor':N,'axes.titlecolor':N,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.axisbelow':True,'ytick.major.size':0,'xtick.major.size':2,'pdf.fonttype':42})
def read(n):return pd.read_csv('results/'+n+'.csv')
def save(i):
 for ext in ['png','pdf']:f.savefig(f'paper/Fig{i}.'+ext,dpi=450)
 f.savefig(f'view{i}.png',dpi=95);plt.close(f)
def title(a,s):
 a.set_title(s,loc='left',fontweight='bold',pad=10,fontsize=10);a.grid(axis='y',color='#DBE5EB',lw=.6)
f=plt.figure(figsize=(7.1,5.25))
v=read('curve')
for j,(d,s) in enumerate([('All','a   All available cells'),('Fixed','b   Fixed at 3,000 cells')]):
 a=f.add_axes([.09+j*.49,.59,.395,.28]);title(a,s)
 for name,c,m in [('Static',G,'s'),('Age',O,'^'),('AdaDIP',C,'o')]:
  u=v[(v.design==d)&(v.model==name)]
  a.fill_between(u.k,u.MAE,2.78,color=C,alpha=.07) if name=='AdaDIP' else None
  a.plot(u.k,u.MAE,color=c,marker=m,ms=4,lw=1.6,label=name if name!='Age' else 'Age grouping')
 a.set_xticks(u.k);a.set_ylim(2.78,3.88);a.set_xlabel('Training countries')
 if j==0:a.set_ylabel('MAE (days)');f.legend(loc='upper center',ncol=3,frameon=False)
a=f.add_axes([.09,.115,.89,.31]);title(a,'c   AdaDIP error with 25 sources minus error with one source')
d=read('paired').sort_values('AdaDIP');a.vlines(np.arange(26),0,d.AdaDIP,color=np.where(d.AdaDIP>0,O,C),lw=1.55);a.scatter(np.arange(26),d.AdaDIP,c=np.where(d.AdaDIP>0,O,C),s=21);a.set_xlim(-.6,25.6);a.set_xticks(range(26),d.country,fontsize=7.6);a.set_ylabel('Change in MAE (days)');a.set_xlabel('Held-out country');a.axhline(0,c=N,lw=.7)
save(5)
h=read('hospital')
f=plt.figure(figsize=(7.1,5.35))
data=h.query('design=="TrainCap" and threshold==2').set_index('model').sort_values('MAE')
for j,(key,s) in enumerate([('MAE','a   Cost error (US$)'),('gap','b   Rate gap (points)')]):
 a=f.add_axes([.259+.39*j,.43,.325,.49]);title(a,s);a.grid(False);a.grid(axis='x',color='#DBE5EB',lw=.6)
 for i,(name,r) in enumerate(data.iterrows()):
  col=C if name=='AdaDIP' else O if name=='Static' else G
  a.axhspan(i-.48,i+.48,color='#e0f1ee' if name=='AdaDIP' else '#f3f6f8',zorder=-3) if i%2==0 or name=='AdaDIP' else None
  a.scatter(r[key],i,color=col,s=23,marker='D' if name=='AdaDIP' else 'o');a.text(r[key]+[65,.55][j],i,[f'{r[key]:,.0f}',f'{r[key]:.2f}'][j],va='center',color=col,fontsize=8)
 a.set_yticks(range(13),[k.replace('Calibration only status','Status in calibration') for k in data.index] if not j else ['']*13,fontsize=8);a.invert_yaxis();a.set_xlim([(13700,16300),(0,19)][j])
a=f.add_axes([.106,.108,.844,.19]);title(a,'c   Sensitivity to the outlier threshold')
for name,col,m in [('Static',O,'s'),('AdaDIP',C,'o'),('LightGBM',G,'^')]:
 u=h[(h.design=='TrainCap')&(h.model==name)];a.plot(u.threshold,u.gap,c=col,marker=m,label=name,ms=4)
a.set_xticks([1.5,2,2.5,3]);a.set_ylabel('Gap (points)');a.set_xlabel('Actual cost / predicted cost threshold');a.legend(ncol=3,loc='upper right',frameon=False,fontsize=8)
save(6)

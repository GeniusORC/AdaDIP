import pandas as pd,matplotlib.pyplot as plt,numpy as np
z=pd.read_csv('contrasts.csv')
plt.rcParams.update({'font.family':'Arial','pdf.fonttype':42})
f,(a,b)=plt.subplots(2,1,figsize=(7,5.6),layout='constrained')
f.set_constrained_layout_pads(h_pad=.13,hspace=.08);ink='#173449';teal='#006f78';ochre='#a44a25'
for ax in [a,b]:
 ax.spines[:].set_visible(False);ax.tick_params(length=0,labelsize=9);ax.set_axisbelow(True)
a.set_title('a   Change in error after removing one module',loc='left',fontsize=11,color=ink,weight='bold')
for j,r in pd.concat([z.iloc[1:4],z.iloc[6:7]]).reset_index(drop=True).iterrows():
 a.axhspan(j-.42,j+.42,color='#f2f6f8',zorder=-2);a.plot([r['min'],r['max']],[j]*2,color=teal,lw=2)
 a.scatter([r['min'],r['max']],[j,j],marker='|',color=teal);a.scatter(r.delta,j,color=ink,zorder=3);a.text(r['max']+12,j,f'+{r.delta:.0f}',va='center',fontsize=9)
a.set_yticks(range(4),['M1   Recovery','M2   Refinement','M3   Calibration','M4   Update']);a.set(xlim=(0,710),ylim=(3.5,-.6),xlabel='Change in mean absolute error (US dollars per admission)');a.grid(axis='x',alpha=.25)
b.set_title('b   Prediction error and hospital gaps by update policy',loc='left',fontsize=11,color=ink,weight='bold')
for (_,r),label,offset in zip(z.iloc[4:].iterrows(),['Replace all','Threshold','Frozen','Shrink all','Guarded'],[(-80,7),(-72,-12),(9,-2),(10,-5),(12,0)]):
 b.scatter(r.MAE,r.gap,marker='D' if label=='Guarded' else 'o',s=49,c=ochre if label=='Guarded' else teal)
 b.annotate(label,(r.MAE,r.gap),xytext=offset,textcoords='offset points',fontsize=9)
b.set(xlim=(15650,16970),ylim=(6,7.75),xlabel='Mean absolute error (US dollars per admission)',ylabel='Outlier gap (points)');b.grid(alpha=.2)
f.savefig('../Fig7.pdf')

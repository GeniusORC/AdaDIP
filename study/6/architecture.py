import matplotlib.pyplot as plt,numpy as np
from matplotlib.patches import FancyArrowPatch,Rectangle,Ellipse
plt.rcParams.update({'font.family':'Arial','pdf.fonttype':42,'svg.fonttype':'none'})
f=plt.figure(figsize=(7.1,4.85));a=f.add_axes([0,0,1,1]);a.set(xlim=(0,710),ylim=(485,0));a.axis('off')
ink='#142f45';teal='#007970';gold='#b34a1b';grey='#516779';light='#b4c8cf'
def t(x,y,s,c=ink,b=False,h='center',size=8.3):
 a.text(x,y,s,fontsize=size,color=c,ha=h,va='center',weight='bold' if b else 'normal')
def line(x,y,u,v,c=light,lw=1,ls='-'):a.plot([x,u],[y,v],color=c,lw=lw,ls=ls,zorder=0)
def arrow(x,y,u,v,c=teal,rad=0):
 a.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',color=c,mutation_scale=10,lw=1.2,connectionstyle='arc3,rad='+str(rad)))
def dot(x,y,c,r=5):a.add_patch(plt.Circle((x,y),r,fc=c,ec='white',lw=.6))
def head(x,y,s):t(x,y,s,ink,True,'left',10)
head(6,15,'M1   Recover a code');head(247,15,'M2   Refine a group');head(485,15,'M3   Calibrate costs')
t(100,48,'Partial diagnosis label',grey)
for i in range(3):
 x=40+i*43
 a.add_patch(Rectangle((x,65),36,23,fc='#e2f2ee' if i<2 else 'white',ec=teal if i<2 else gold,ls='-' if i<2 else '--'))
 t(x+18,77,['Acute','kidney','…'][i],teal if i<2 else gold,True)
arrow(100,90,100,111);t(100,122,'Lookup score',ink,True)
for x,c,s,q in [(50,teal,'≥ 0.70','Recovered'),(157,gold,'< 0.70','Unknown')]:
 arrow(100,132,x,169,c);t(x,148,s,c,True);t(x,184,q,c,True)
t(105,211,'Keep uncoded cases',grey)
arrow(198,122,240,122)
t(340,48,'Diagnosis × procedure',grey)
for i in range(4):
 for j in range([3,2,4,3][i]):dot(266+42*i+11*j,72,grey)
 arrow(280+42*i,82,328+8*i,110,light)
t(342,122,'Pool sparse groups',ink,True)
for x,c in [(293,teal),(393,gold)]:
 arrow(342,133,x,164,c)
 for i in range(6):dot(x-12+i%3*12,173+12*(i//3),c,5.4)
t(342,211,'Split by clinical features',grey)
arrow(437,122,477,122)
t(589,48,'Adjust for case mix',grey)
for i,dx in enumerate([-35,-19,11,31,49]):
 y=81+i*23;line(513,y,672,y,'#e2eaef',.6);dot(585,y,grey,4.6);arrow(585,y,585+dx,y,teal if dx<0 else gold);dot(585+dx,y,teal if dx<0 else gold)
line(585,63,585,188,grey,.8,'--');t(585,211,'Group estimate',grey)
t(512,190,'Lower',teal);t(667,190,'Higher',gold)
line(6,235,700,235)
head(6,260,'M4   Decide which groups to update')
t(6,290,'Compare observed and predicted costs',grey,False,'left')
t(6,310,'in a separate update sample.',grey,False,'left')
t(6,349,'At least 30 admissions',ink,True,'left');t(6,370,'and drift above 15% in magnitude?',ink,True,'left')
arrow(108,388,55,428,grey);arrow(108,388,212,428,teal)
t(55,404,'No',grey,True);t(208,404,'Yes',teal,True)
t(55,448,'Keep weights',grey,True);t(215,448,'Limit and shrink',teal,True)
t(521,260,'Correction with 100 update admissions',ink,True)
ax=f.add_axes([.55,.108,.42,.30])
for lo,hi,c in [(-50,-15,teal),(-15,15,grey),(15,50,teal)]:
 x=np.linspace(lo,hi,120);ax.plot(x,np.clip(x,-30,30)*.5 if c==teal else x*0,color=c,lw=2.2)
ax.axvspan(-15,15,color='#e9eff2',zorder=-2);ax.set(xticks=[-45,-30,-15,0,15,30,45],yticks=[-15,0,15],ylim=(-20,20),xlim=(-50,50))
ax.text(0,9,'No change',ha='center',fontsize=7,color=grey)
ax.set_xlabel('Observed cost drift (%)',fontsize=8.3,color=ink);ax.set_ylabel('Correction (%)',fontsize=8.3,color=ink)
ax.spines[:].set_visible(False);ax.tick_params(length=0,labelsize=7.6,colors=grey);ax.grid(axis='y',color='#cfdce0',lw=.55);ax.set_axisbelow(True)
for ext in ['pdf','svg','png']:f.savefig('Fig1.'+ext,dpi=140)

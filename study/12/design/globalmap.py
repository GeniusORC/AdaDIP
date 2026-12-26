import matplotlib.pyplot as plt,numpy as np,pandas as pd,json
from matplotlib.collections import PolyCollection
from matplotlib.path import Path
from matplotlib.patches import PathPatch
plt.rcParams.update({'font.family':'Arial','pdf.fonttype':42,'svg.fonttype':'none'})
d=pd.read_csv('countries.csv').query('状态=="纳入"')
eu=set(d[d.纳入单元>0].ISO3);oc=set(d[d.OECD行>0].ISO3)
assert (len(d),len(eu),len(oc),len(eu&oc))==(44,26,40,23)
ink='#142f48';teal='#007874';blue='#526da4';orange='#c45320';gray='#506579';pale='#dfe6e9'
f=plt.figure(figsize=(7.1,6.6));a=f.add_axes([0,0,1,1]);a.set(xlim=(0,710),ylim=(660,0));a.axis('off')
def t(x,y,s,c=ink,b=False,h='left',z=8.3):a.text(x,y,s,color=c,weight='bold' if b else 'normal',ha=h,va='center',fontsize=z)
def axis(x,y,w,h):return f.add_axes([x/710,1-(y+h)/660,w/710,h/660])
def title(x,y,s):t(x,y,s,ink,True,z=9.8)
def dot(x,y,c,r=4):a.add_patch(plt.Circle((x,y),r,fc=c,ec='white',lw=.7))
def path(x,y,u,v,c=gray,lw=1):a.add_patch(PathPatch(Path([(x,y),((x+u)/2,y),((x+u)/2,v),(u,v)],[1,4,4,4]),fc='none',ec=c,lw=lw))
title(4,13,'a   Six data sources across 44 countries')
t(699,13,'Five continents  /  2010–2024 OECD observations',gray,h='right',z=7.6)
features=json.load(open('map.json'))['features']
for inset in [False,True]:
 ax=axis(490,43,214,198) if inset else axis(0,31,475,216)
 ax.axis('off');ax.set_xlim((-12,37) if inset else (-170,185));ax.set_ylim((33,72) if inset else (-60,86))
 def proj(x,y):
  return (x,y) if inset else (x*(1-.27*(np.asarray(y)/90)**2),y)
 poly=[];colors=[];seen=set()
 for q in features:
  k=q['properties']['ADM0_A3'];g=q['geometry']
  if k=='ATA':continue
  col=teal if k in eu else blue if k in oc else '#f1ceae' if k=='CHN' else pale
  seen.add(k)
  for ring in (g['coordinates'] if g['type']=='MultiPolygon' else [g['coordinates']]):
   x,y=np.array(ring[0]).T
   if np.ptp(x)<.15 and np.ptp(y)<.15:continue
   poly.append(np.c_[*proj(x,y)]);colors.append(col)
 ax.add_collection(PolyCollection(poly,fc=colors,ec='white',lw=.36 if inset else .19))
 assert set(d.ISO3)<=seen
 if inset:
  for x,y,k in [(6.1,49.8,'LU'),(14.4,35.9,'MT'),(33.2,35.1,'CY')]:
   ax.scatter(x,y,s=16,fc=blue if k=='LU' else teal,ec='white',lw=.5)
   if k=='LU':
    ax.annotate(k,(x,y),xytext=(-7,48),ha='center',va='center',fontsize=6.5,color=ink,weight='bold',bbox=dict(fc='white',ec='none',pad=.6),arrowprops=dict(arrowstyle='-',lw=.55,color=ink,shrinkB=2.8),zorder=9)
    continue
   ax.text(x-1.2,y,k,ha='right',fontsize=6.5,color=ink,weight='bold',bbox=dict(facecolor='white',edgecolor='none',pad=.15))
  for x,y,k in [(2,46,'FR'),(10.5,51,'DE'),(-4,40,'ES'),(19,52,'PL'),(24,46,'RO'),(15,62,'SE'),(-2,54,'GB')]:
   if k=='GB':
    ax.annotate(k,(-2,54),xytext=(-9,58),ha='center',va='center',fontsize=6.5,color=ink,weight='bold',bbox=dict(fc='white',ec='none',pad=.6),arrowprops=dict(arrowstyle='-',lw=.55,color=ink),zorder=9)
    continue
   ax.text(x,y,k,ha='center',fontsize=6,color='white',weight='bold')
 else:
  for x,y,k,tx,ty in [(-75,43,'New York',-58,15),(104.8,29.3,'Zigong',81,0)]:
   u=proj(x,y);ax.scatter(*u,s=23,color=orange,edgecolor='white',lw=.75,zorder=4)
   ax.annotate(k,u,(tx,ty),ha='center',color=ink,weight='bold',fontsize=7.5,arrowprops=dict(arrowstyle='-',color=ink,lw=.6))
t(492,33,'Europe  /  detail',gray,True,z=7.5)
for x,col,s in [(8,teal,'Eurostat (26)'),(151,blue,'OECD outside Eurostat set (17)'),(413,'#f1ceae','China (1)'),(521,orange,'Local study settings')]:
 dot(x,262,col,5.6);t(x+10,262,s,z=7.8)
path(4,282,705,282,pale)
title(4,303,'b   From a discharge record to an updated cost estimate')
for x,s in [(5,'M1   Recover codes'),(183,'M2   Refine groups'),(362,'M3   Calibrate costs'),(544,'M4   Update weights')]:t(x,335,s,teal,True)
for i in range(6):
 y=360+i*11
 for j in range(2):path(8+j*21,y,24+j*21,y,pale,3.5)
 path(53,y,121,y,teal if i<5 else gray);dot(121,y,teal if i<5 else gray)
 path(125,y,207,376 if i<4 else 410,gray)
 path(207,376 if i<4 else 410,291,366+22*(i//2),gray)
 path(291,366+22*(i//2),370,y,gray)
 path(370,y,510,y,pale)
 a.annotate('',(451+[-22,35,22,-35,43,-15][i],y),(451,y),arrowprops=dict(arrowstyle='-|>',lw=1,color=orange if i in (1,2,4) else teal))
path(451,352,451,420,gray,.7)
for y in [376,410]:dot(207,y,ink,6)
for y in [366,388,410]:dot(291,y,teal,5)
a.annotate('',(540,387),(510,387),arrowprops=dict(arrowstyle='->',color=gray))
ax=axis(555,350,130,75)
ax.axvspan(-15,15,color='#eaf1f4')
for lo,hi in [(-50,-15),(-15,15),(15,50)]:
 x=np.linspace(lo,hi);ax.plot(x,0*x if lo==-15 else np.clip(x,-30,30)/2,lw=1.7,color=ink if lo==-15 else teal)
ax.scatter([-15,15],[0,0],s=9,color=ink);ax.scatter([-15,15],[-7.5,7.5],s=10,fc='white',ec=teal,zorder=4);ax.axis('off')
for x,s in [(5,'Abstain below 0.70'),(198,'Pool, then split'),(357,'Adjust for case mix'),(540,'Shrink large shifts')]:t(x,443,s,gray,z=7.3)
path(4,465,705,465,pale)
title(4,486,'c   Cross-country prediction and local cost calibration')
eu_mae=pd.read_csv('results/euro_benchmark.csv').query("country=='Pooled'").set_index('model').MAE
oc_mae=pd.read_csv('later.csv')[['baseline','mae']].mean()
ny_mae=pd.read_csv('case_cells.csv').set_index(['M1','M2','M3','M4']).MAE
for x,h,sub,metric,detail in [(5,'26 countries','Eurostat  /  country holdouts',f"{eu_mae.Static:.2f} → {eu_mae.AdaDIP:.2f} days",'Static groups → AdaDIP'),(243,'23 sources → 14 targets','OECD  /  later years',f"{oc_mae.baseline:.2f} → {oc_mae.mae:.2f} days",'Constant → diagnosis mean'),(502,'66 hospitals','New York  /  linked modules',f"{ny_mae.loc[0,0,0,0]:,.0f} → {ny_mae.loc[1,1,1,1]:,.0f} USD",'Static → guarded update')]:
 t(x,523,h,ink,True,z=9);t(x,546,sub,gray,z=7.7);path(x,564,x+193,564,pale);t(x,592,metric,teal,True,z=11);t(x,616,detail,gray,z=7.6)
t(5,645,'Mean absolute errors are specific to each test. Countries overlap across sources.',gray,z=7.6)
for ext in ['png','pdf','svg']:f.savefig('Fig1.'+ext,dpi=150)

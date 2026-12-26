from pathlib import Path
import matplotlib.pyplot as plt,runpy,os,sys
os.chdir(Path(__file__).parent)
sys.argv=['generate.py']
runpy.run_path('globalmap.py')
Path('paper').mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Arial','pdf.fonttype':42,'svg.fonttype':'none'})
for script,numbers in [('figures',[2,5,'S1','S2']),('charts',[3,6]),('compare',[4]),('figure',[7]),('ensemble',['S3'])]:
 old=plt.Figure.savefig
 def save(self,name,*args,**kwargs):
  if str(name).endswith('.pdf'):
   dest='../Fig'+str(numbers.pop(0))
   for e in ['svg','pdf','png']:old(self,dest+'.'+e,dpi=155)
 plt.Figure.savefig=save
 runpy.run_path(script+'.py')
 assert not numbers
 plt.close('all');plt.Figure.savefig=old

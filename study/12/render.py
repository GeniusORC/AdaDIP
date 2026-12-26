from pathlib import Path
from shutil import copyfile as cp,copytree
import subprocess as sp,sys,os,zipfile,tempfile
p=Path(__file__).resolve().parent
z=zipfile.ZipFile(sys.argv[1])
out=Path(sys.argv[2]).resolve()
out.mkdir(exist_ok=False)
def run(name,wd,*args):
 sp.run([sys.executable,str(name),*args],cwd=wd,check=True)
def data(src,dst):
 dst.parent.mkdir(exist_ok=True,parents=True)
 dst.write_bytes(z.read(src))
with tempfile.TemporaryDirectory() as tmp:
 t=Path(tmp);e=t/'Extension';r=t/'Print';r.mkdir()
 d=e/'design';copytree(p/'design',d)
 for n in z.namelist():
  if not n.endswith('.csv'):continue
  if n.startswith('rerun/'):data(n,d/n.replace('rerun/','inputs/'))
  if n.startswith('results/'):data(n,d/n)
  if n.startswith('ny/'):data(n,t/n)
 for n in ['Europe26','balanced','sensitivity','mechanism','chain/all','chain/contrasts','coverage']:
  data(n+'.csv',d/('countries.csv' if n=='coverage' else Path(n+'.csv').name))
 for key in ['OECD/later','chain/case_cells']:data(key+'.csv',d/(Path(key).name+'.csv'))
 run(d/'generate.py',d)
 cp(d/'Fig1.pdf',e/'Fig1.pdf')
 for a in [5,6,7]:cp(e/f'Fig{a}.pdf',e/f'Fig{a}{a}.pdf')
 for script,dat,f,n in [('transfer','transfer/draws','Transfer','5'),('factorial','chain/cluster','Factorial','7'),('update','update/masked_hospital','update','8'),('blend','means','FigS4','S4')]:
  data(dat+'.csv',e/Path(dat+'.csv').name)
  cp(p/(script+'.py'),e/(script+'.py'));run(e/(script+'.py'),e)
  if n!='S4':cp(e/(f+'.pdf'),e/f'Fig{n}.pdf')
 data('budget/results.csv',e/'budget/results.csv');cp(p/'budget.py',e/'budget/plot.py');run(e/'budget/plot.py',e/'budget')
 run(p/'palette.py',r)
 for i in [1,2,'S1','S2','S3','S4']:cp(r/f'Fig{i}.pdf',out/f'Fig{i}.pdf')
 for i,n in enumerate([3,4,5,55,66,77,7,8,11],5):cp(r/f'Fig{n}.pdf',out/f'FigS{i}.pdf')
 cp(z.filename,t/'Source_Data.zip')
 data('results/hospital.csv',t/'Final/replay/results/hospital.csv')
 for a in ['case_cells','cluster']:data('chain/'+a+'.csv',t/'Study/chain'/(a+'.csv'))
 os.environ['SOURCE_ROOT']=str(t)
 for f in ['plot34.py','plot56.py','plot7.py']:
  cp(p/f,t/f);run(t/f,t,*(['ny'] if f=='plot7.py' else []))
 for i in range(3,8):cp(t/f'Fig{i}.pdf',out/f'Fig{i}.pdf')
assert len(list(out.glob('*.pdf')))==20

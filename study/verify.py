"""Compare the 20 rendered figures to the revision PDFs."""
from pathlib import Path
import sys, subprocess,hashlib
ref,out=map(Path,sys.argv[1:])
def digest(cmd,f):
 return hashlib.sha256(subprocess.check_output([*cmd,str(f),'-'] if cmd[0]=='pdftotext' else [*cmd,str(f)])).digest()
for line in Path(__file__).with_name('inputs.sha256').read_text().splitlines():
 sha,name=line.split()
 f=ref/name
 if hashlib.sha256(f.read_bytes()).hexdigest()!=sha:raise ValueError('Reference mismatch: '+name)
 if name.endswith('.pdf'):
  for cmd in [['pdftotext','-layout'],['pdftoppm','-singlefile','-r','180']]:
   if digest(cmd,f)!=digest(cmd,out/name):raise ValueError(name+' differs: '+cmd[0])
  print(name,'text + 180 dpi OK')

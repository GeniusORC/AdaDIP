import re,zlib,subprocess
from pathlib import Path
def color(m):
 r,g,b=map(float,m[1].split())
 if max(r,g,b)-min(r,g,b)<.015:return m[0]
 if max(r,g,b)<.33:rgb='191B1E'
 elif g>r and b>r and g>=b*.82:
  rgb='254D8A' if r<.2 else ('EDF0F5' if r>.88 else ('D6DBE3' if r>.7 else ('99ACCA' if r>.5 else '545B66')))
 elif b>g>r:rgb='77798A' if r<.43 else 'A8B2C0'
 elif r>.6 and r>g*1.6:rgb='B54E19'
 else:return m[0]
 return (' '.join('%.5f'%(c/255) for c in bytes.fromhex(rgb))+' ').encode()+m[2]
for f in Path('../Extension').glob('Fig*.pdf'):
 b=f.read_bytes(); x=int(b.rsplit(b'startxref',1)[1].split()[0])
 offsets={int(m[1]):m.start() for m in re.finditer(rb'(?m)^(\d+) 0 obj\n',b)}
 assert len(offsets)==max(offsets)
 obj={i:b[v:b.index(b'endobj',v)+6]+b'\n' for i,v in offsets.items()}
 i=int(re.search(rb'/Contents (\d+) 0 R',b)[1]);j=int(re.search(rb'/Length (\d+) 0 R',obj[i])[1])
 h,d=obj[i].split(b'stream\n',1)
 d=zlib.compress(re.sub(rb'((?:[\d.]+\s+){3})([rR][gG])\b',color,zlib.decompress(d)))
 obj[i]=h+b'stream\n'+d+b'\nendstream\nendobj\n'
 obj[j]=f'{j} 0 obj\n{len(d)}\nendobj\n'.encode()
 out=b[:min(offsets.values())]; xr=f'xref\n0 {len(obj)+1}\n0000000000 65535 f \n'
 for k in sorted(obj):
  xr+=f'{len(out):010} 00000 n \n';out+=obj[k]
 out+=xr.encode()+b'trailer'+b[x:].split(b'trailer')[1].split(b'startxref')[0]+f'startxref\n{len(out)}\n%%EOF\n'.encode()
 Path(f.name).write_bytes(out)
 def txt(p):return subprocess.check_output(['pdftotext',str(p),'-'])
 assert txt(f)==txt(f.name)

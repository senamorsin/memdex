"""Small public benchmark artifacts only."""
import subprocess as sp,sys,concurrent.futures as cf
from pathlib import Path
base=Path(__file__).parent
def get(line):
 n,url=line.strip().split(maxsplit=1)
 p=base/n
 if not p.exists() or p.stat().st_size==0:
  r=sp.run(['curl','-LsSf','--max-time','90','--retry','2',url,'-o',str(p)+'.tmp'])
  if r.returncode:return print(n,'error',flush=True)
  Path(str(p)+'.tmp').replace(p)
 print(n,p.stat().st_size,flush=True)
if __name__=='__main__':
 with cf.ThreadPoolExecutor(4) as pool:list(pool.map(get,[l for l in sys.stdin if l.strip()]))

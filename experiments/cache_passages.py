"""Resume encoding by exact passage text, including across ID order changes."""
from pathlib import Path
import numpy as np
import json,time,ast,hashlib
from src.search_encoder import Encoder,ROOT

def text(x):
    return ' '.join((' '.join(x[1]),x[3].strip(),x[9].strip())).strip()

def digest(t):
    return hashlib.sha256(t.encode()).hexdigest()

if __name__=='__main__':
    import pandas as pd
    known={}
    old=json.loads(Path('run/final/index.json').read_bytes())['items']
    vectors=np.load(ROOT/'passages.npy')
    for i,x in enumerate(old):
        known[digest(text(x))]=vectors[i]
    meta=pd.read_parquet('../All_memes/metadata.parquet')
    links=ast.literal_eval(next(l for l in Path('experiments/build_sirius2.py').read_text(encoding='utf8').splitlines() if l.startswith('links=')).split('=',1)[1])
    def words(x):
        return x if isinstance(x,str) else ' '.join(map(str,x)) if isinstance(x,(list,np.ndarray)) else ''
    pending={}
    for r in meta[meta.allowed & meta.truth.eq('SAFE')].itertuples():
        tags=list(r.topics) if isinstance(r.topics,(list,np.ndarray)) else []
        tags=list(dict.fromkeys([links.get(t,t) for t in tags]+tags))
        desc=' '.join(words(getattr(r,f)) for f in ['caption','meaning','tags','use_cases'])[:600]
        t=' '.join((' '.join(tags),desc.strip(),words(r.ocr_raw)[:800].strip())).strip()
        if t and digest(t) not in known: pending[digest(t)]=t
    order=sorted(pending,key=lambda k:len(pending[k]))
    model=Encoder()
    start=time.time()
    for i in range(0,len(order),32):
        batch=order[i:i+32]
        known.update(zip(batch,model.batch(['passage: '+pending[k] for k in batch])))
        if i%1024==0:print(i,len(order),time.time()-start,flush=True)
    np.savez(ROOT/'passage_cache.npz',keys=list(known),vectors=np.stack(list(known.values())))
    print('Ready',len(known))

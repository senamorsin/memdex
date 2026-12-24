"""Prepare immutable Giga channels and BM25 postings for the active snapshot."""
import json, hashlib, csv, re, collections
from pathlib import Path
import numpy as np
from src.normalize import normalize,lemma

from src.snapshot import CATALOG, SEARCH as root
root.mkdir(exist_ok=True,parents=True)
raw=(CATALOG/'index.json').read_bytes()
items=json.loads(raw)['items']
manifest=json.loads((CATALOG/'manifest.json').read_bytes())
where={r[0]:i for i,r in enumerate(items)}
folder=Path('../giga embeddings')
files=sorted(folder.glob('*-text-*.npz'))
cross={}
with next(folder.glob('*.csv')).open(encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        cross[r['ID Memdex']]=(r['Файл Giga NF4'],int(r['Индекс текста']))
seen=set()
desc=np.load(CATALOG/'desc.npy',mmap_mode='r')
giga=np.zeros_like(desc)
has=np.zeros(len(items),dtype=bool)
for file in files:
    with np.load(file,allow_pickle=False) as a:
        pairs=[(i,where[k]) for i,k in enumerate(a['id'].astype(str)) if k in where]
        src,dest=map(np.array,zip(*pairs))
        hashes=a['sha256'].astype(str)
        for i,j in pairs:
            k=items[j][0]
            assert manifest[k][0]==hashes[i] and k not in seen
            if k in cross: assert cross[k]==(file.name,i)
            seen.add(k)
        def unit(field):
            v=a[field][src].astype('f')
            return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)
        assert np.allclose(unit('desc'),desc[dest],atol=1e-5)
        valid=(a['ocr_source'][src]==b'ocr')&a['has_ocr_vector'][src]
        has[dest]=valid
        context=.8*desc[dest]+.2*unit('caption')
        giga[dest]=np.where(valid[:,None],.6*context+.4*unit('ocr'),context)
assert len(seen)==len(items) and np.isfinite(giga).all()
giga/=np.linalg.norm(giga,axis=1,keepdims=True)
np.save(root/'giga.npy',giga)
print('Giga, OCR, CSV matches',len(seen),has.sum(),len(set(cross)&seen),flush=True)

def build(texts):
    index=collections.defaultdict(list)
    lengths=[]
    for i,text in enumerate(texts):
        words=[normalize(lemma(w)) for w in re.findall(r'\w+',normalize(text))]
        lengths.append(len(words))
        for w,count in collections.Counter(words).items():
            index[w].append([i,count])
    avg=sum(lengths)/len(lengths)
    for w,post in index.items():
        idf=np.log(1+(len(items)-len(post)+.5)/(len(post)+.5))
        for pair in post:
            j,f=pair
            pair[1]=round(float(idf*f*2.5/(f+1.5*(.25+.75*lengths[j]/avg))),5)
    return index
for name,texts in [('ocr',[x[9] for x in items]),('desc',[' '.join(x[1])+ ' '+x[3] for x in items])]:
    idx=build(texts)
    print(name,len(idx),flush=True)
    (root/(name+'.json')).write_text(json.dumps(idx,ensure_ascii=False,separators=(',',':')),encoding='utf8')
(root/'giga.version').write_text(hashlib.sha256(raw).hexdigest()[:16])

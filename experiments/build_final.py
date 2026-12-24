"""Build the labelled-only local release. Stop the service before rebuilding."""
import hashlib, io, json, zipfile, ast, os
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from experiments.check_final_inputs import ROOT, TRAITS

out=Path(os.getenv('MEMDEX_BUILD_DIR','run/final'))
out.mkdir(exist_ok=True,parents=True)
media=Path('run/final')
for sub in ['full','thumb']:
    (media/sub).mkdir(parents=True,exist_ok=True)
d=pd.read_parquet(ROOT/'All_memes/metadata.parquet')
d=d[d.allowed & d.truth.eq('SAFE')]
h=pd.read_csv(ROOT/'HumorFull/combined.csv')
h=h[h.allowed & h.truth.eq('SAFE')].copy()
missing=h.colloquial.isna()
if missing.any():
    assert h.loc[missing,'sha256'].tolist()==['97cf1ec458c066e8001826688d1e4001c11addbbb4c7e3b9a9f57de1a93117dc']
    h.loc[missing,'colloquial']=h.colloquial.median()
    (out/'estimated.json').write_text(json.dumps({h.loc[missing,'id'].iloc[0]:'colloquial'}))
h=h[h[TRAITS].ge(0).all(axis=1)&h[TRAITS].le(1).all(axis=1)]
pop=pd.read_csv(ROOT/'Telegram-Popularity/safe_initial.csv')
keys=['id','sha256']
d=d.merge(h[keys+TRAITS],on=keys,validate='1:1').merge(pop[keys+['popularity_initial']],on=keys,how='left',validate='1:1')
wanted=set(zip(d.id,d.sha256))
vectors={}
for path in sorted((ROOT/'giga embeddings').glob('*.npz')):
    with np.load(path) as a:
        for key,v in zip(zip(a['id'].astype(str),a['sha256'].astype(str)),a['desc'].astype('f')):
            if key in wanted and np.isfinite(v).all() and np.linalg.norm(v)>0:
                assert key not in vectors
                vectors[key]=v/np.linalg.norm(v)
d=d.loc[[k in vectors for k in zip(d.id,d.sha256)]].reset_index(drop=True)
print('Selected',len(d),flush=True)
files={}
for outer in (Path.home()/'Downloads').glob('images-20261223T145408Z-1-*.zip'):
    with zipfile.ZipFile(outer) as z:
        for name in z.namelist():
            files[Path(name).name]=(outer,name)
cv2.setNumThreads(1)
visual=np.zeros((len(d),256),dtype='f')
previous={}
if (media/'manifest.json').exists() and (media/'visual.npy').exists():
    old=np.load(media/'visual.npy',mmap_mode='r')
    previous={v[0]:i for i,v in enumerate(json.loads((media/'manifest.json').read_bytes()).values())}
for archive,rows in d.groupby('archive'):
    cached=rows.sha256.isin(previous)
    if cached.any():
        visual[rows.index[cached]]=old[rows.loc[cached,'sha256'].map(previous).tolist()]
        rows=rows.loc[~cached]
    if not len(rows):continue
    outer,name=files[archive]
    with zipfile.ZipFile(outer) as z, zipfile.ZipFile(io.BytesIO(z.read(name))) as a:
        for i,r in rows.iterrows():
            raw=a.read(r.image_path)
            assert hashlib.sha256(raw).hexdigest()==r.sha256
            file=media/'full'/r.sha256
            if not file.exists(): file.write_bytes(raw)
            im=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
            scale=min(1,430/max(im.shape[:2]))
            if scale<1: im=cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            assert cv2.imwrite(str(media/'thumb'/(r.sha256+'.jpg')),im,[1,83])
            visual[i]=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(16,16),interpolation=cv2.INTER_AREA).flatten()
    print(archive,flush=True)
ref=pd.read_csv(ROOT/'Humor2048/research/map.csv')
centers=ref.groupby('cluster')[TRAITS].mean().values
projection=np.linalg.lstsq(np.c_[ref[TRAITS],np.ones(len(ref))],ref[['pc1','pc2']],rcond=None)[0]
known=dict(zip(ref.id,ref.cluster))
traits=json.loads(Path('../Humor2048/humor2048_memdex.json').read_text(encoding='utf8'))['traits']
config={}
for line in Path('experiments/build_sirius2.py').read_text(encoding='utf8').splitlines():
    if line.startswith(('topics=','links=')):
        k,val=line.split('=',1)
        config[k]=ast.literal_eval(val)
idx=dict(topics={t:t for t in config['topics']},traits=traits,items=[],rows={})
manifest={}
def words(x):
    return x if isinstance(x,str) else ' '.join(map(str,x)) if isinstance(x,(list,np.ndarray)) else ''
seen=set()
for i,r in d.iterrows():
    v=r[TRAITS].values.astype(float)
    tags= list(r.topics) if isinstance(r.topics,(list,np.ndarray)) else []
    tags=list(dict.fromkeys([config['links'].get(t,t) for t in tags]+tags))
    k=int(known.get(r.id,np.argmin(((centers-v)**2).sum(1))))
    xy=np.r_[v,1]@projection
    text=' '.join(words(r.get(f)) for f in ['caption','meaning','tags','use_cases'])[:600]
    sig=visual[i].tobytes()
    idx['items'].append([r.id,tags,k,text,round(float(r.popularity_initial),5) if pd.notna(r.popularity_initial) else .4,*xy.round(3),[int(r.width),int(r.height)],sig in seen,words(r.ocr_raw)[:800],words(r.emotion)])
    seen.add(sig)
    idx['rows'][r.id]=v.tolist()
    manifest[r.id]=[r.sha256,r.mime_type]
np.save(out/'desc.npy',np.stack([vectors[k] for k in zip(d.id,d.sha256)]))
np.save(out/'visual.npy',visual)
for name,obj in [('manifest',manifest),('index',idx)]:
    (out/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf8')
print('Ready',len(d))

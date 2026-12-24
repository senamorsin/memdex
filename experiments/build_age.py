"""Build both age scopes without modifying the original SAFE snapshot."""
from pathlib import Path
import os,json,zipfile,hashlib,io,shutil
from experiments.topic_choices import choices,LEGACY
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='2'
import cv2,numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from experiments.check_final_inputs import ROOT,TRAITS
old=Path('run/complete')
out=Path('run/expanded')
safe=Path('run/family')
for p in (out,safe): (p/'search').mkdir(exist_ok=True,parents=True)
with zipfile.ZipFile(ROOT/'output/Memdex-AllRatings-44775.zip') as archive:
    ratings=pd.read_csv(archive.open('AllRatings/all_ratings.csv'))
meta=pd.read_parquet(ROOT/'All_memes/metadata.parquet')
d=meta.merge(ratings[['id','sha256','truth',*TRAITS,'popularity_initial']],on=['id','sha256','truth'],validate='1:1')
assert len(d)==44775
data=json.loads((old/'index.json').read_bytes())
manifest=json.loads((old/'manifest.json').read_bytes())
n=len(manifest)
assert set(d[d.truth.eq('SAFE') & d.allowed].id)==set(manifest) and n==31996
d=d.set_index('id').loc[list(manifest)+list(d[d.truth.eq('ADULT')].id)].reset_index()
assert len(d)==36706
estimated={r.id:[k for k in TRAITS if pd.isna(getattr(r,k))] for r in d[d[TRAITS].isna().any(axis=1)].itertuples()}
X=d[TRAITS].fillna(d[TRAITS].median()).to_numpy(float)
assert np.isfinite(X).all() and X.min()>=0 and X.max()<=1
orig=np.array([x[2] for x in data['items']])
centers=np.stack([X[:n][orig==k].mean(axis=0) for k in range(6)])
model=KMeans(n_clusters=6,init=centers,n_init=1,random_state=42,max_iter=300,tol=1e-7).fit(X)
dist=((model.cluster_centers_[:,None]-centers)**2).sum(axis=2)
labels=linear_sum_assignment(dist)[1][model.labels_]
# Align refitted principal components to existing map axes.
Y=X-X.mean(axis=0)
Z=Y@np.linalg.eigh(Y.T@Y)[1][:,-2:]
target=np.array([x[5:7] for x in data['items']])
u,_,v=np.linalg.svd(Z[:n].T@target)
xy=Z@u@v
xy*=target.std()/xy[:n].std()
visual=np.empty((len(d),256),dtype='f')
visual[:n]=np.load(old/'visual.npy')
seen={v.tobytes() for v in visual[:n]}
media=out/'media'
for k in ('full','thumb'):(media/k).mkdir(exist_ok=True,parents=True)
archives={}
for f in (Path.home()/'Downloads').glob('images-20261223T145408Z-1-*.zip'):
    with zipfile.ZipFile(f) as z:
        for name in z.namelist():archives[Path(name).name]=(f,name)
cv2.setNumThreads(1)
print('Mapped',len(d),'estimated',len(estimated),'clusters',np.bincount(labels),flush=True)
for name,rows in d.iloc[n:].groupby('archive'):
    f,nested=archives[name]
    with zipfile.ZipFile(f) as z,zipfile.ZipFile(io.BytesIO(z.read(nested))) as a:
        for i,r in rows.iterrows():
            file=media/'full'/r.sha256
            raw=file.read_bytes() if file.exists() else a.read(r.image_path)
            assert hashlib.sha256(raw).hexdigest()==r.sha256
            if not file.exists():file.write_bytes(raw)
            im=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
            scale=min(1,430/max(im.shape[:2]))
            if scale<1:im=cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            assert cv2.imwrite(str(media/'thumb'/(r.sha256+'.jpg')),im,[1,83])
            visual[i]=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(16,16),interpolation=cv2.INTER_AREA).flatten()
    print(name,len(rows),flush=True)
desc=np.empty((len(d),2048),dtype='f')
desc[:n]=np.load(old/'desc.npy',mmap_mode='r')
pending={k:i for i,k in enumerate(d.id) if i>=n}
for f in sorted((ROOT/'giga embeddings').glob('*.npz')):
    with np.load(f) as a:
        vec=a['desc'].astype('f')
        for j,k in enumerate(a['id'].astype(str)):
            if k in pending:
                i=pending.pop(k)
                assert a['sha256'][j].astype(str)==d.sha256[i]
                desc[i]=vec[j]/np.linalg.norm(vec[j])
assert not pending and np.isfinite(desc).all()
def words(x):
    return x if isinstance(x,str) else ' '.join(map(str,x)) if isinstance(x,(list,np.ndarray)) else ''
links={'Птицы':'Животные','Математика':'Наука','Космос':'Наука','Покупки':'Деньги','Погода':'Природа'}
for i,r in enumerate(d.itertuples()):
    if i<n:
        item=data['items'][i]
        assert item[0]==r.id and manifest[r.id][0]==r.sha256
        item[2]=int(labels[i])
        item[5:7]=xy[i].round(3).tolist()
    else:
        tags=list(r.topics) if isinstance(r.topics,(list,np.ndarray)) else []
        tags=list(dict.fromkeys([links.get(t,t) for t in tags]+tags))
        text=' '.join(words(getattr(r,f)) for f in ['caption','meaning','tags','use_cases'])[:600]
        sig=visual[i].tobytes()
        data['items'].append([r.id,tags,int(labels[i]),text,round(r.popularity_initial,5),*xy[i].round(3),[int(r.width),int(r.height)],sig in seen,words(r.ocr_raw)[:800],words(r.emotion)])
        seen.add(sig)
        manifest[r.id]=[r.sha256,r.mime_type]
    data['rows'][r.id]=X[i].tolist()
original=list(data['topics'])
for folder,end in [(out,len(d)),(safe,n)]:
    items=data['items'][:end]
    topics=choices(original)
    payload=dict(items=items,traits=data['traits'],topics=topics,legacyTopics=LEGACY,rows={x[0]:data['rows'][x[0]] for x in items},adult=end>n)
    for name,obj in [('manifest',{x[0]:manifest[x[0]] for x in items}),('index',payload),('estimated',{k:v for k,v in estimated.items() if k in payload['rows']})]:
        (folder/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf8')
    version=hashlib.sha256((folder/'index.json').read_bytes()).hexdigest()[:16]
    print(folder,version,len(topics),np.bincount(labels[:end]),sum(x[8] for x in items),flush=True)
    np.save(folder/'desc.npy',desc[:end])
    np.save(folder/'visual.npy',visual[:end])
    if folder==safe:
        assert all(x[1]==y[1] and x[3]==y[3] and x[9]==y[9] for x,y in zip(items,json.loads((old/'index.json').read_bytes())['items']))
        for file in ('giga.npy','passages.npy','desc.json','ocr.json'):
            shutil.copyfile(old/'search'/file,safe/'search'/file)
        for t in ('giga','passages'):(safe/'search'/(t+'.version')).write_text(version)

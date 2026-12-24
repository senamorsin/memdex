"""Audit the assembled release before switching the live services."""
from pathlib import Path
import hashlib,json,sqlite3
from contextlib import closing
import numpy as np
import pandas as pd
from src.snapshot import CATALOG, MEDIA, SEARCH
from experiments.check_final_inputs import TRAITS

raw=(CATALOG/'index.json').read_bytes()
version=hashlib.sha256(raw).hexdigest()[:16]
d=json.loads(raw)
manifest=json.loads((CATALOG/'manifest.json').read_bytes())
ids=list(manifest)
ref=pd.read_parquet('../All_memes/metadata.parquet')
safe=ref[ref.allowed & ref.truth.eq('SAFE')].set_index('id')
assert len(ids)==len(safe)==len(set(ids)) and set(safe.index)==set(ids)
assert ids==[x[0] for x in d['items']]==list(d['rows'])
assert set(json.loads((MEDIA/'manifest.json').read_bytes()))<=set(ids)
h=pd.read_csv('../HumorFull/combined.csv').set_index('id').loc[ids]
assert h.allowed.all() and h.truth.eq('SAFE').all()
assert h.sha256.tolist()==safe.loc[ids].sha256.tolist()==[v[0] for v in manifest.values()]
scores=h[TRAITS].copy()
assert int(scores.isna().sum().sum())==1
scores['colloquial']=scores.colloquial.fillna(scores.colloquial.median())
np.testing.assert_equal(scores.to_numpy(),np.asarray(list(d['rows'].values())))
pop=pd.read_csv('../Telegram-Popularity/safe_initial.csv').set_index('id').loc[ids]
prior=np.asarray([x[4] for x in d['items']])
np.testing.assert_allclose(pop.popularity_initial,prior,atol=.00000501)
assert set(x[2] for x in d['items'])==set(range(6))
assert np.isfinite(np.array([x[5:7] for x in d['items']])).all()
for folder,name,width in [(CATALOG,'desc',2048),(CATALOG,'visual',256),(SEARCH,'giga',2048),(SEARCH,'passages',384)]:
    mat=np.load(folder/(name+'.npy'),mmap_mode='r')
    assert mat.shape==(len(ids),width)
    for i in range(0,len(ids),512):assert np.isfinite(mat[i:i+512]).all()
    if name in ('giga','passages'):
        assert (SEARCH/(name+'.version')).read_text()==version
    if name=='passages':
        assert all(bool(np.any(v))==bool(x[1] or x[3].strip() or x[9].strip()) for v,x in zip(mat,d['items']))
for kind in ['full','thumb']:
    sizes={p.stem:p.stat().st_size for p in (MEDIA/kind).iterdir() if p.is_file()}
    assert all(sizes[s]>0 for s in h.sha256)
    if kind=='full':assert all(sizes[s]==n for s,n in zip(safe.sha256,safe.size_bytes))
print('Checked',version,len(ids),'duplicate previews',sum(x[8] for x in d['items']))
for filename in ('accounts.sqlite3','sirius-final.sqlite3'):
    with closing(sqlite3.connect('file:data/private/'+filename+'?mode=ro',uri=True)) as db:
        assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
        assert not db.execute('pragma foreign_key_check').fetchall()
        counts={}
        for table in ('users','portraits','favorites','reactions'):
            counts[table]=db.execute('select count(*) from '+table).fetchone()[0]
        for body, in db.execute('select body from portraits'):
            s=json.loads(body)
            assert all(i in manifest for i in list(s['acts'])+s.get('history',[]))
            assert all(a in manifest and b in manifest for a,b,_ in s['answers'])
        assert all(k in manifest for k, in db.execute("select meme from favorites where scope='final'"))
        updated=dict(zip(ids,prior))
        for k,n,total in db.execute('select meme,count(*),sum(max(score,saved)) from reactions group by meme'):
            updated[k]=(updated[k]+total)/(n+1)
        assert all(0<=v<=1 for v in updated.values())
        print(filename,counts,'popularity',len(updated))
print('PASS')

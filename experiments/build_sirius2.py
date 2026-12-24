"""Build the pilot from the verified local experiment, never from unfiltered archives."""
from pathlib import Path
import json, numpy as np, pandas as pd
from PIL import Image
src=Path('../Humor2048')
out=Path('run/sirius2')
(out/'images').mkdir(parents=True,exist_ok=True)
d=pd.read_parquet(src/'sample.parquet')
a=pd.read_csv(src/'research/map.csv')
traits=json.loads((src/'humor2048_memdex.json').read_text(encoding='utf8'))['traits']
assert d.id.equals(a.id) and d.sha256.equals(a.sha256) and d.allowed.all() and d.truth.eq('SAFE').all()
topics=['Коты','Собаки','Животные','Учёба','Семья','Еда','Видеоигры','Друзья','Спорт','Сон','Кино и сериалы','Аниме','Программирование','Технологии','Влюблённость','Природа','Транспорт','Музыка','Наука','Переписка','Книги','Мультфильмы','Деньги','Интернет']
links={'Птицы':'Животные','Математика':'Наука','Космос':'Наука','Покупки':'Деньги','Погода':'Природа'}
idx={'topics':{k:k for k in topics},'traits':traits,'items':[],'rows':{}}
omit=set(pd.read_csv(src/'similar_candidates.csv').index_b)
z=np.load(src/'research/matched.npz')
ids=z['index']; matching=pd.read_csv(src/'research/matching.csv').dropna(subset=['file'])
assert np.array_equal(ids,matching['index']) and np.array_equal(matching.id,d.id.values[ids])
assert np.array_equal(z['humor'],a.iloc[ids,6:18].values)
for i,r in d.loc[ids].iterrows():
 key='x'+str(i)
 tags=list(r.topics) if isinstance(r.topics,(list,np.ndarray)) else []
 tags=list(dict.fromkeys([links.get(t,t) for t in tags]+tags))
 text=' '.join([str(s) for s in [r.caption,r.ocr_raw] if isinstance(s,str)])[:800]
 with Image.open(src/f'img/{i}.jpg') as im:
  wh=im.size
  thumb=out/'images'/f'{i}.jpg'
  if not thumb.exists():
   im.thumbnail((430,430))
   im.save(thumb,quality=82)
 idx['rows'][key]=a.iloc[i,6:18].tolist()
 idx['items'].append([key,tags,int(a.cluster[i]),text,None if pd.isna(r.tg_popularity) else round(r.tg_popularity,6),round(a.pc1[i],3),round(a.pc2[i],3),wh,i in omit])
assert len(idx['items'])==len(ids)==1601
vec=z['desc'];sim=vec@vec.T
assert np.isfinite(sim).all()
# Quantized cosine percentile, 0 reserved for missing pairs.
m=1+np.rint(sim.argsort(axis=1).argsort(axis=1)*254/(len(ids)-1)).astype('uint8')
m.tofile(out/'sim.bin')
(out/'index.json').write_text(json.dumps(idx,ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf8')
print(len(idx['items']),len(ids),m.nbytes)

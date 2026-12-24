"""Change only onboarding choices. Search documents and vector order stay intact."""
from pathlib import Path
import hashlib,json

LEGACY=['Праздники','Птицы','Математика','Живопись','История','Космос','Медицина',
        'Покупки','Погода','Комиксы','Вывески','Диаграммы','Одежда']

def choices(original):
    names=[t for t in original if t not in LEGACY]
    if names!=list(json.loads(Path('run/complete/index.json').read_bytes())['topics']) or len(names)!=24:
        raise ValueError('Unexpected base topic list')
    return dict(zip(names,names))

if __name__=='__main__':
    for folder in (Path('run/family'),Path('run/expanded')):
        path=folder/'index.json'
        raw=path.read_bytes()
        old=hashlib.sha256(raw).hexdigest()[:16]
        data=json.loads(raw)
        data['topics']=choices(data['topics'])
        data['legacyTopics']=LEGACY
        updated=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
        new=hashlib.sha256(updated).hexdigest()[:16]
        stamps=[folder/'search'/(n+'.version') for n in ('giga','passages')]
        if not all(p.read_text().strip() in (old,new) for p in stamps):
            raise RuntimeError('Unexpected vector version')
        if raw!=updated:
            (folder/('index-'+old+'.json')).write_bytes(raw)
            path.with_suffix('.tmp').write_bytes(updated)
            path.with_suffix('.tmp').replace(path)
            for p in stamps:p.write_text(new)
        print(folder,old,new,len(data['topics']))

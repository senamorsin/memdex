"""Exercise both catalogues with a disposable account, including switching back."""
import os,tempfile,json,zipfile,csv,io
from pathlib import Path
from fastapi.testclient import TestClient

def run():
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(MEMDEX_SNAPSHOT='family',MEMDEX_AGE_GATE='1',MEMDEX_ACCOUNTS_DB=str(Path(tmp)/'test.sqlite3'))
        from src.final_app import app
        with zipfile.ZipFile('../output/Memdex-AllRatings-44775.zip') as archive:
            rows=list(csv.DictReader(io.TextIOWrapper(archive.open('AllRatings/all_ratings.csv'),encoding='utf-8-sig')))
        safe={r['id'] for r in rows if r['truth']=='SAFE'}
        extra={r['id'] for r in rows if r['truth']=='ADULT'}
        assert len(safe)==31996 and len(extra)==4710
        with TestClient(app) as c:
            h={'X-Memdex':'1'}
            def select(value):
                return c.post('/api/age',json={'adult':value},headers=h)
            def check(adult):
                r=c.get('/api/index?compact=true')
                d=r.json()
                expected=safe|extra if adult else safe
                assert d['adult']==adult and set(d['rows'])==expected
                assert len(d['items'])==len(expected) and len(d['topics'])==24
                assert list(d['topics'])==list(json.loads(Path('run/complete/index.json').read_bytes())['topics'])
                assert 'Праздники' in d['legacyTopics'] and len(d['legacyTopics'])==13
                assert not set(d['legacyTopics']).intersection(d['topics'])
                assert {x[2] for x in d['items']}==set(range(6))
                assert all(len(v)==12 and min(v)>=0 and max(v)<=1 for v in d['rows'].values())
                assert c.get('/api/profile').json()['snapshot']==r.headers['X-Snapshot']
                for mode in ['auto','semantic','desc','ocr','bm25','rrf']:
                    res=c.get('/api/search',params=dict(q='кот',mode=mode,k=500)).json()
                    assert set(res['ids'])<=expected and res['version']==r.headers['X-Snapshot']
                return r.headers['X-Snapshot']
            k=sorted(extra)[0]
            assert select('false').status_code==422
            assert c.post('/api/age',json={'adult':True}).status_code==403
            v=check(False)
            assert c.get('/image/'+k).status_code==404
            u=c.post('/api/account/register',headers=h,json=dict(username='age_test',password='test-pass-only')).json()['user']
            h['X-Memdex-User']=str(u['id'])
            def views(keys):
                return c.post('/api/recent-views',headers=h,json={'ids':keys})
            batch=sorted(safe)[:301]
            assert views(batch[:300]).is_success
            assert views([batch[0],batch[300]]).is_success
            expected=batch[2:300]+[batch[0],batch[300]]
            assert c.get('/api/profile').json()['seen']==expected
            assert views([k]).status_code==422
            assert c.get('/api/profile').json()['rev']==0
            assert select(True).is_success
            w=check(True)
            assert c.get('/api/profile').json()['seen']==[]
            assert views([k]).is_success
            assert v!=w
            assert c.get('/thumbnail/'+k).headers['cache-control']=='private, no-store'
            assert len(c.post('/api/rows?snapshot='+w,json=[k],headers=h).content)==36706
            st=dict(topics=["Птицы","Праздники"],acts={k:['save']},answers=[])
            assert c.put('/api/profile',headers=h,json=dict(rev=0,state=st)).is_success
            assert c.get('/api/account').json()['favorites']==[k]
            assert c.post('/api/search?q=cat',headers=h).json()['personal']
            assert c.post('/api/event',headers=h,json=dict(visitor='a'*32,action='save',item=k)).is_success
            assert select(False).is_success
            assert c.get('/api/profile').json()['seen']==expected
            assert views([]).is_success and not c.get('/api/profile').json()['seen']
            assert c.get('/api/profile',headers={'X-Memdex-Adult':'1'}).status_code==409
            assert c.get('/api/profile').json()['state'] is None
            assert c.get('/api/account').json()['favorites']==[]
            assert k not in c.get('/api/popularity').json()
            assert c.get('/thumbnail/'+k).status_code==404
            assert c.post('/api/rows?snapshot='+v,json=[k],headers=h).status_code==409
            assert c.put('/api/profile',headers=h,json=dict(rev=0,state=st)).status_code==422
            assert select(True).is_success and c.get('/api/profile').json()['state']==st
            assert c.post('/api/account/logout',headers=h).is_success
            assert c.get('/image/'+k).status_code==404
            print('PASS age scopes',v,w)
if __name__=='__main__':run()

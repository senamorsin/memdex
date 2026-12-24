"""Run with python -m experiments.test_final after building the catalogue."""
import os
import tempfile
from pathlib import Path
from fastapi.testclient import TestClient

def run():
    with tempfile.TemporaryDirectory() as tmp:
        os.environ['MEMDEX_ACCOUNTS_DB']=str(Path(tmp)/'private/test.sqlite3')
        from src.final_app import app, ids, version, catalog
        with TestClient(app) as c:
            headers={'X-Memdex':'1'}
            login=dict(username='test_profile',password='local-tests-only')
            result=c.post('/api/account/register',headers=headers,json=login)
            assert result.status_code==200,result.text
            headers['X-Memdex-User']=str(result.json()['user']['id'])
            k=ids[0]
            assert c.get('/image/unknown').status_code==404
            assert c.get('/thumbnail/'+k).status_code==200
            assert c.post('/api/search/image',headers=headers,content=c.get('/image/'+k).content).status_code==200
            assert len(c.post('/api/rows?snapshot='+version,headers=headers,json=ids[:3]).content)==3*len(ids)
            state=dict(answers=[[ids[1],ids[2],'both']],topics=list(catalog['topics'])[:3],acts={k:['open','save']},history=[k])
            body=dict(rev=0,state=state)
            for bad in [dict(acts=[]),dict(answers=state['answers']*2),dict(pair=[k,k]),
                        dict(history={}),dict(consent='false'),dict(topics={})]:
                assert c.put('/api/profile',headers=headers,json=dict(rev=0,state=state|bad)).status_code==422
            for item in [[], 'unknown']:
                assert c.post('/api/event',headers=headers,json=dict(visitor='a'*32,item=item,action='open')).status_code==422
            assert c.put('/api/profile',headers=headers,json=body).json()=={'rev':1}
            assert c.put('/api/profile',headers=headers,json=body).status_code==409
            assert c.get('/api/account').json()['favorites']==[k]
            for action,score in [('view',0),('open',.2),('save',1),('save',1),('remove',.2)]:
                assert c.post('/api/event',headers=headers,json=dict(visitor='a'*32,item=k,action=action)).is_success
                assert c.get('/api/popularity').json()[k]==[1,score]
            assert c.post('/api/account/logout',headers=headers).is_success
            assert c.get('/api/profile').json()['state'] is None
            assert c.post('/api/account/login',headers={'X-Memdex':'1'},json=login).is_success
            assert c.get('/api/profile').json()['state']==state
            print('OK',len(ids))
if __name__=='__main__':
    run()

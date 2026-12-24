"""Exercise the actual snapshot, with a temporary account store."""
import os,tempfile,time
from pathlib import Path
from fastapi.testclient import TestClient

def run():
    with tempfile.TemporaryDirectory() as tmp:
        os.environ['MEMDEX_ACCOUNTS_DB']=str(Path(tmp)/'private/test.sqlite3')
        from src.final_app import app,catalog,ids
        docs={x[0]:x for x in catalog['items']}
        with TestClient(app) as c:
            headers={'X-Memdex':'1'}
            user=c.post('/api/account/register',headers=headers,json={'username':'search_test','password':'test-account-only'}).json()['user']
            headers['X-Memdex-User']=str(user['id'])
            def find(q,personal=False,mode='auto',**kwargs):
                url='/api/search'
                r=c.request('POST' if personal else 'GET',url,headers=headers,params={'q':q,'mode':mode,**kwargs})
                assert r.is_success,r.text[:200]
                return r.json()['ids']
            def save(state,rev):
                r=c.put('/api/profile',headers=headers,json={'state':state,'rev':rev})
                assert r.is_success,r.text[:200]
            q='коты'
            base=find(q)
            assert len(base)>30 and base==find(q,True)
            def views(keys):
                assert c.post('/api/recent-views',headers=headers,json={'ids':keys}).is_success
            views([base[0]])
            adjusted=find(q,True)
            assert adjusted.index(base[0])>0 and adjusted[30:]==base[30:]
            assert set(adjusted[:30])==set(base[:30]) and find(q)==base
            assert find(q,True,'bm25')==find(q,False,'bm25')
            views([])
            assert find(q,True)==base
            state={'answers':[],'topics':['Программирование','Учёба','Сон'],'acts':{base[17]:['save'],base[26]:['download']}}
            save(state,0)
            custom=find(q,True)
            assert custom!=base and set(base[:30])==set(custom[:30]) and base[30:]==custom[30:]
            views(custom[:5])
            assert find(q,True)==find(q,True)
            views([])
            assert find(q,True)==custom
            assert not find('абвгдцщлдфыж')
            assert custom[:4]==find(q,True,k=4)
            assert custom[18:38]==find(q,True,offset=18,k=20)
            assert [ids[i] for i in c.post('/api/search',params={'q':q,'compact':True},headers=headers).json()['indices'][:100]]==custom
            print('Changed positions',sum(x!=y for x,y in zip(base,custom)))
            for mode in ('ocr','bm25','rrf'):
                assert find('кот',False,mode)==find('кот',True,mode)
            phrase=find('«когда»')
            assert phrase and phrase==find('«когда»',True)
            assert all('когда' in docs[i][9].lower() for i in phrase)
            for mode in ('desc','semantic','auto','ocr','bm25','rrf'):
                results=find('кот',True,mode,emotion='Смех')
                assert all(docs[i][10]=='Смех' and not docs[i][8] for i in results)
                print(mode,len(results))
            for q in ['Кот за компьютером','когда преподаватель перенёс дедлайн','Хочу спать','Программист','собака','кошка','когда завтра экзамен','не хочу идти на работу','абвгдцщлдфыж']:
                start=time.monotonic()
                results=find(q)
                print(q,len(results),round((time.monotonic()-start)*1000),'ms',flush=True)
                for k in results[:3]:print(' ',docs[k][1],docs[k][3][:74],docs[k][9][:30].replace('\n',' '))
            state['acts']={base[3]:['save']}
            save(state,1)
            assert find('коты',True)!=custom
            assert c.get('/api/search',params={'q':'  '}).status_code==422
            print('PASS')
if __name__=='__main__':run()

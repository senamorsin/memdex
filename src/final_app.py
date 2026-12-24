"""Local Memdex, serving the verified labelled snapshot only."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import gzip, json, hashlib
from src.similarity_rows import build_rows
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from fastapi import FastAPI, Request, Response, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from src import accounts

from src.snapshot import CATALOG as root, MEDIA, SEARCH

def build_app(root,search_root,*,adult=False,safe_ids=(),age_enabled=False):
    table='portraits_adult' if adult else 'portraits'
    scope_name='final_adult' if adult else 'final'
    manifest=json.loads((root/'manifest.json').read_bytes())
    ids=list(manifest)
    positions={key:i for i,key in enumerate(ids)}
    raw=(root/'index.json').read_bytes()
    version=hashlib.sha256(raw).hexdigest()[:16]
    index=gzip.compress(raw,compresslevel=2)
    catalog=json.loads(raw)
    if bool(catalog.get('adult')) != adult:
        raise RuntimeError('Age scope mismatch')
    valid_topics=set(catalog['topics'])|set(catalog.get('legacyTopics',[]))
    extras=set(manifest)-set(safe_ids) if adult else set()
    if adult and (not extras or not set(safe_ids).issubset(manifest)):
        raise RuntimeError('Invalid extended catalogue')
    assert ids==[x[0] for x in catalog['items']]
    del raw
    def client_index():
        # Text retrieval now runs on the server. Keep array positions stable.
        slim=[[*x[:3],'',*x[4:9],'',x[10]] for x in catalog['items']]
        estimates=root/'estimated.json'
        payload={**catalog,'items':slim,'estimated':json.loads(estimates.read_bytes()) if estimates.exists() else {}}
        return gzip.compress(json.dumps(payload,ensure_ascii=False,separators=(',',':')).encode(),compresslevel=3)
    compact_index=client_index()
    desc=np.load(root/'desc.npy',mmap_mode='r')
    visual=np.load(root/'visual.npy')
    assert len(ids)==len(desc)==len(visual)
    app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
    app.add_middleware(TrustedHostMiddleware,allowed_hosts=(
        ['10.82.208.147'] if os.getenv('MEMDEX_SIRIUS_FINAL')=='1'
        else ['localhost','127.0.0.1','testserver']))
    app.state.search=SimpleNamespace(meta={'scope':scope_name},catalogue=SimpleNamespace(items=manifest))
    store=app.state.accounts=accounts.Accounts()
    with store.connection() as db:
        db.executescript(f"""
        CREATE TABLE IF NOT EXISTS {table}(owner INTEGER PRIMARY KEY, rev INTEGER, body TEXT);
        CREATE TABLE IF NOT EXISTS recent_views(owner INTEGER, scope TEXT, body TEXT,
            PRIMARY KEY(owner,scope));
        CREATE TABLE IF NOT EXISTS reactions(owner TEXT, meme TEXT, score REAL, saved INTEGER,
            PRIMARY KEY(owner,meme));
        """)
    app.include_router(accounts.router)
    from src.final_search import routes
    app.mount('/assets',StaticFiles(directory='web/final'))

    app.mount('/ui',StaticFiles(directory='web/ui'))
    # Share the main search page, with the snapshot-specific account and ranking adapter.
    @app.get('/')
    def home():
        page=Path('web/index.html').read_text(encoding='utf8')
        return HTMLResponse(page.replace('<html lang="ru">','<html lang="ru" data-sirius>'),
                            headers={'Cache-Control':'no-store'})

    @app.get('/api/meme/{key}')
    def detail(key:str,response:Response):
        if key not in positions:
            raise HTTPException(404)
        response.headers.update(accounts.PRIVATE)
        item=catalog['items'][positions[key]]
        return dict(id=key,image='/image/'+key,thumbnail='/thumbnail/'+key,
                    width=item[7][0],height=item[7][1],caption=item[3],ocr_raw=item[9],
                    facets=dict(topics=item[1],emotion=item[10].split(),adult=key in extras))

    @app.get('/api/index')
    def catalogue(compact:bool=False):
        return Response(compact_index if compact else index,media_type='application/json',headers={'Content-Encoding':'gzip','X-Snapshot':version,'Cache-Control':'no-cache'})

    @app.get('/thumbnail/{key}')
    @app.get('/image/{key}')
    def image(key:str,request:Request):
        if key not in manifest:
            raise HTTPException(404)
        sha,mime=manifest[key]
        thumb=request.url.path.startswith('/thumbnail/')
        media=root/'media' if key in extras else MEDIA
        return FileResponse(media/'thumb'/(sha+'.jpg') if thumb else media/'full'/sha,
                            media_type='image/jpeg' if thumb else mime,
                            headers={'X-Content-Type-Options':'nosniff','Cache-Control':'no-store' if adult else 'private, max-age=86400'})

    row=build_rows(desc)
    app.include_router(routes(catalog,version,row,store,search_root,table))

    @app.post('/api/rows')
    def rows(request:Request,keys:list[str],snapshot:str):
        accounts.check_write(request)
        if snapshot!=version or len(keys)>130 or not all(k in manifest for k in keys):
            raise HTTPException(409)
        return Response(b''.join(row(positions[k]) for k in keys),media_type='application/octet-stream')

    @app.post('/api/search/image')
    async def similar_image(request:Request):
        accounts.check_write(request)
        raw=bytearray()
        async for chunk in request.stream():
            raw.extend(chunk)
            if len(raw)>10000000: raise HTTPException(413)
        from PIL import Image
        from io import BytesIO
        try:
            with Image.open(BytesIO(raw)) as im:
                if im.width*im.height>20000000: raise ValueError()
                query=cv2.resize(np.asarray(im.convert('L')),(16,16),interpolation=cv2.INTER_AREA).flatten()
        except Exception:
            raise HTTPException(422,'Выбери изображение до 20 мегапикселей')
        distances=((visual-query)**2).mean(axis=1)
        return [ids[i] for i in distances.argsort()[:60]]

    @app.get('/api/profile')
    def profile(request:Request,response:Response):
        owner=accounts.current_user(request)
        response.headers.update(accounts.PRIVATE)
        with store.connection() as db:
            item=db.execute(f'SELECT rev,body FROM {table} WHERE owner=?',(owner,)).fetchone()
            views=db.execute('SELECT body FROM recent_views WHERE owner=? AND scope=?',(owner,scope_name)).fetchone()
        return dict(owner=owner,rev=item[0] if item else 0,state=json.loads(item[1]) if item else None,snapshot=version,adult=adult,age_enabled=age_enabled,
                    seen=json.loads(views[0]) if views else [])

    @app.post('/api/recent-views')
    async def record_views(request:Request):
        owner=accounts.require_user(request)
        payload=await accounts._body(request,65536)
        keys=payload.get('ids')
        if not isinstance(keys,list) or len(keys)>300 or not all(isinstance(k,str) and k in manifest for k in keys):
            raise HTTPException(422)
        with store.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            args=(owner,scope_name)
            if not keys:
                db.execute('DELETE FROM recent_views WHERE owner=? AND scope=?',args)
            else:
                old=db.execute('SELECT body FROM recent_views WHERE owner=? AND scope=?',args).fetchone()
                recent=dict.fromkeys(json.loads(old[0]) if old else [])
                for k in keys:
                    recent.pop(k,None)
                    recent[k]=None
                db.execute('INSERT OR REPLACE INTO recent_views VALUES(?,?,?)',(*args,json.dumps(list(recent)[-300:])))
        return {'ok':True}

    actions={'view':0,'open':.2,'similar':.4,'copy':.7,'download':.8,'share':.95,'save':1,'remove':0}
    @app.put('/api/profile')
    async def update(request:Request):
        owner=accounts.require_user(request)
        payload=await accounts._body(request,8_000_000)
        s=payload.get('state')
        if not isinstance(s,dict): raise HTTPException(422)
        def valid(k):
            return isinstance(k,str) and k in manifest
        topics,answers,acts=s.get('topics'),s.get('answers'),s.get('acts')
        history,pair=s.get('history',[]),s.get('pair')
        if not (isinstance(topics,list) and all(isinstance(t,str) and t in valid_topics for t in topics)
                and isinstance(answers,list) and len(answers)<=10
                and isinstance(acts,dict) and all(valid(k) and isinstance(v,list)
                    and all(isinstance(t,str) and t in actions for t in v) for k,v in acts.items())
                and isinstance(history,list) and all(map(valid,history))
                and all(type(s.get(k,False)) is bool for k in ('consent','ready','playing'))):
            raise HTTPException(422)
        used=set()
        for answer in answers:
            if not (isinstance(answer,list) and len(answer)==3 and answer[2] in ('left','right','both','neither')
                    and all(map(valid,answer[:2]))):
                raise HTTPException(422)
            used.update(answer[:2])
        if len(used)!=2*len(answers) or (pair is not None and not (
                isinstance(pair,list) and len(pair)==2 and all(map(valid,pair))
                and len(set(pair)-used)==2 and len(answers)<10)):
            raise HTTPException(422)
        with store.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            old=db.execute(f'SELECT rev FROM {table} WHERE owner=?',(owner,)).fetchone()
            rev=old[0] if old else 0
            if payload.get('rev')!=rev: raise HTTPException(409,'Профиль обновлён на другом устройстве')
            db.execute(f'INSERT OR REPLACE INTO {table} VALUES(?,?,?)',(owner,rev+1,json.dumps(s,ensure_ascii=False)))
            current={r[0] for r in db.execute("SELECT meme FROM favorites WHERE user_id=? AND scope=?",(owner,scope_name))}
            saved={k for k,v in s['acts'].items() if 'save' in v}
            db.executemany("DELETE FROM favorites WHERE user_id=? AND scope=? AND meme=?",[(owner,k,scope_name) for k in current-saved])
            db.executemany("INSERT INTO favorites(user_id,scope,meme) VALUES(?,?,?)",[(owner,scope_name,k) for k in saved-current])
        return {'rev':rev+1}

    @app.post('/api/event')
    async def event(request:Request):
        accounts.check_write(request)
        user=accounts.current_user(request)
        accounts._check_tab(request,user)
        event=await accounts._body(request,4096)
        guest=event.get('visitor','')
        if not isinstance(guest,str) or len(guest)!=32: raise HTTPException(422)
        owner='u'+str(user) if user else 'g'+guest
        k,action=event.get('item'),event.get('action')
        with store.connection() as db:
            if action=='erase':
                db.execute('DELETE FROM reactions WHERE owner=?',(owner,))
            elif isinstance(k,str) and k in manifest and isinstance(action,str) and action in actions:
                db.execute("""INSERT INTO reactions VALUES(?,?,?,?)
                    ON CONFLICT(owner,meme) DO UPDATE SET score=max(score,excluded.score),
                    saved=CASE WHEN ? IN ('save','remove') THEN excluded.saved ELSE saved END""",
                    (owner,k,0 if action=='save' else actions[action],int(action=='save'),action))
            else:
                raise HTTPException(422)
        return {'ok':True}

    @app.get('/api/popularity')
    def popularity(response:Response):
        response.headers.update(accounts.PRIVATE)
        with store.connection() as db:
            return {k:[n,s] for k,n,s in db.execute('SELECT meme,count(*),sum(max(score,saved)) FROM reactions GROUP BY meme') if k in manifest}


    return app,ids,version,catalog,row,manifest,store

age_enabled=os.getenv('MEMDEX_AGE_GATE')=='1'
app,ids,version,catalog,row,manifest,store=build_app(root,SEARCH,age_enabled=age_enabled)
if age_enabled:
    from src.age_gate import install
    expanded=Path('run/expanded')
    extended=build_app(expanded,expanded/'search',adult=True,safe_ids=ids,age_enabled=True)[0]
    install(app,extended)

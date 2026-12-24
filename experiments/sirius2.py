"""Isolated, opt-in Sirius trial on the campus interface only."""
import os,ipaddress
from pathlib import Path
from fastapi import FastAPI,HTTPException,Request
from fastapi.responses import FileResponse,Response
from fastapi.staticfiles import StaticFiles
os.environ['MEMDEX_PILOT_V2']='1'
from experiments import pilot
assert pilot.V2 and len(pilot.IDS)==1601
pilot.init()
app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
app.include_router(pilot.router)
app.mount('/assets',StaticFiles(directory='web/sirius2'))
network=ipaddress.ip_network('10.82.0.0/16')
@app.middleware('http')
async def restrict(req:Request,call_next):
    if req.headers.get('host')!='10.82.208.147:8767' or ipaddress.ip_address(req.client.host) not in network:
        return Response(status_code=403)
    res=await call_next(req)
    res.headers['Content-Security-Policy']="default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'"
    res.headers['X-Content-Type-Options']='nosniff'
    if req.url.path.startswith('/assets/'):res.headers['Cache-Control']='no-cache'
    return res
@app.get('/')
def home():
    return pilot.play()
@app.get('/matrix')
def matrix():
    return FileResponse(pilot.ROOT/'sim.bin')
@app.get('/full/{key}')
def full(key:str):
    if key not in pilot.IDS:raise HTTPException(404)
    return FileResponse(Path('../Humor2048/img')/(key[1:]+'.jpg'),media_type='image/jpeg',headers={'Cache-Control':'public, max-age=86400'})

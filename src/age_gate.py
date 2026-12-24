"""Explicit 18+ opt-in for one browser session. SAFE remains the default."""
import secrets
from time import monotonic
from fastapi import Request, Response, HTTPException
from src import accounts

COOKIE='memdex_adult'
TTL=8*3600

def install(app,extended):
    grants={}
    def active(request):
        return grants.get(request.cookies.get(COOKIE),0)>monotonic()

    @app.post('/api/age')
    async def choose(request:Request,response:Response):
        accounts.check_write(request)
        accounts._check_tab(request,accounts.current_user(request))
        choice=(await accounts._body(request,128)).get('adult')
        if type(choice) is not bool:
            raise HTTPException(422)
        now=monotonic()
        for key in [k for k,end in grants.items() if end<=now]:
            grants.pop(key,None)
        grants.pop(request.cookies.get(COOKIE),None)
        if choice:
            token=secrets.token_urlsafe(32)
            grants[token]=now+TTL
            response.set_cookie(COOKIE,token,httponly=True,samesite='strict',secure=request.url.scheme=='https')
        else:
            response.delete_cookie(COOKIE)
        response.headers.update(accounts.PRIVATE)
        return {'adult':choice}

    class SelectCatalogue:
        def __init__(self,app):
            self.safe=app
        async def __call__(self,scope,receive,send):
            if scope['type']!='http':
                return await self.safe(scope,receive,send)
            request=Request(scope)
            path=scope['path']
            adult=active(request)
            if path=='/api/age':
                return await self.safe(scope,receive,send)
            if path.startswith('/api/') and request.headers.get('x-memdex-adult') not in (None,str(int(adult))):
                return await Response(status_code=409)(scope,receive,send)
            async def reply(msg):
                if msg['type']=='http.response.start' and adult:
                    from starlette.datastructures import MutableHeaders
                    headers=MutableHeaders(scope=msg)
                    headers['cache-control']='private, no-store'
                    if path=='/api/account/logout' and msg['status']<300:
                        grants.pop(request.cookies.get(COOKIE),None)
                await send(msg)
            await (extended if adult else self.safe)(scope,receive,reply)
    app.add_middleware(SelectCatalogue)

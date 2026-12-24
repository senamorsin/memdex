"""Sirius Wi-Fi only. Keep campus accounts separate from local profiles."""
import os
from ipaddress import ip_address, ip_network
from fastapi import Response

os.environ['MEMDEX_SIRIUS_FINAL']='1'
os.environ['MEMDEX_SNAPSHOT']='family'
os.environ['MEMDEX_AGE_GATE']='1'
os.environ['MEMDEX_ACCOUNTS_DB']='data/private/sirius-final.sqlite3'
from src.final_app import app

network=ip_network('10.82.0.0/16')

@app.middleware('http')
async def campus(request,call_next):
    if (request.headers.get('host')!='10.82.208.147:8773' or
            not request.client or ip_address(request.client.host) not in network):
        return Response(status_code=403)
    if int(request.headers.get('content-length','0'))>10_000_000:
        return Response(status_code=413)
    response=await call_next(request)
    response.headers['Content-Security-Policy']="default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'"
    response.headers['X-Content-Type-Options']='nosniff'
    response.headers['Referrer-Policy']='no-referrer'
    return response

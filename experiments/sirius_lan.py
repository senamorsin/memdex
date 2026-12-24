"""Sirius LAN catalogue. Public access requires an explicit launch flag."""
import base64
import ipaddress
import os
import secrets

from experiments.stand import app as stand
from experiments import pilot

pilot.init()
stand.include_router(pilot.router)

network = ipaddress.ip_network("10.82.0.0/16")
expected = None
if os.environ.get("MEMDEX_SIRIUS_PUBLIC") != "1":
    password = os.environ.pop("MEMDEX_SIRIUS_PASSWORD")
    if len(password) < 16:
        raise RuntimeError("Missing temporary credentials")
    expected = b"Basic " + base64.b64encode(("memdex:" + password).encode())


async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        return await stand(scope, receive, send)
    if scope["type"] != "http":
        return await send({"type": "websocket.close", "code": 1008})
    headers = dict(scope["headers"])
    if (ipaddress.ip_address(scope["client"][0]) not in network
            or headers.get(b"host") != b"10.82.208.147:8766"):
        status, extra = 403, []
    elif expected is not None and not secrets.compare_digest(headers.get(b"authorization", b""), expected):
        status, extra = 401, [(b"www-authenticate", b'Basic realm="Memdex Sirius"')]
    else:
        return await stand(scope, receive, send)
    await send({"type": "http.response.start", "status": status, "headers": extra})
    await send({"type": "http.response.body", "body": b""})

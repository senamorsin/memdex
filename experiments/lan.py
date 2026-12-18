"""Run one Memdex instance on loopback and on the selected private LAN address."""

import argparse
import json
import os
import socket
import subprocess
from contextlib import ExitStack
from ipaddress import IPv4Address, IPv4Interface, IPv4Network
from pathlib import Path

import uvicorn
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import PlainTextResponse

PRIVATE = tuple(
    IPv4Network(s) for s in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)
LOOPBACK = "127.0.0.1"


def ip_json(*args):
    return json.loads(subprocess.check_output(["ip", "-j", "-4", *args]))


def lan_interface():
    routes = ip_json("route", "show", "default")
    for route in sorted(routes, key=lambda r: r.get("metric", 0)):
        device = route.get("dev")
        if not device or not (Path("/sys/class/net") / device / "device").exists():
            continue  # Exclude tunnels and software bridges.
        for link in ip_json("address", "show", "dev", device):
            for addr in link["addr_info"]:
                if route.get("prefsrc", addr["local"]) != addr["local"]:
                    continue
                interface = IPv4Interface(f"{addr['local']}/{addr['prefixlen']}")
                if any(interface.network.subnet_of(net) for net in PRIVATE):
                    return interface
    raise SystemExit("Нет частного IPv4-адреса на основном сетевом интерфейсе.")


class LocalOnly:
    def __init__(self, app, interface):
        self.interface = interface
        self.app = TrustedHostMiddleware(
            app,
            allowed_hosts=["localhost", LOOPBACK, str(interface.ip)],
            www_redirect=False,
        )

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            peer = IPv4Address(scope["client"][0])
            dest = IPv4Address(scope["server"][0])
            if not (
                (dest.is_loopback and peer.is_loopback)
                or (dest == self.interface.ip and peer in self.interface.network)
            ):
                return await PlainTextResponse("Forbidden", status_code=403)(
                    scope, receive, send
                )
        return await self.app(scope, receive, send)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--address", action="store_true")
    args = parser.parse_args()
    interface = lan_interface()
    if args.address:
        print(interface)
        return
    if str(interface) != os.environ.get("MEMDEX_LAN"):
        raise SystemExit("Сетевой адрес изменился. Повторите запуск сайта.")

    from src.api import app

    serve_lan(app, interface, int(os.environ.get("PORT", "8731")))


def serve_lan(app, interface, port):
    """Share the same Wi-Fi and loopback restrictions across local apps."""
    config = uvicorn.Config(
        LocalOnly(app, interface),
        access_log=False,
        proxy_headers=False,
        server_header=False,
        ws="none",
    )
    with ExitStack() as stack:
        sockets = []
        for address in (LOOPBACK, str(interface.ip)):
            listener = stack.enter_context(
                socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            )
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((address, port))
            sockets.append(listener)
        uvicorn.Server(config).run(sockets=sockets)


if __name__ == "__main__":
    main()

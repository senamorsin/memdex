"""Generate private, self-contained LAN access cards for the meeting."""

import argparse
import html
import ipaddress
import json
import os
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

import qrcode
import qrcode.image.svg

PRIVATE = Path("data/private")
OUTPUT = PRIVATE / "humor50.html"


def default_host():
    # Keep this command usable in uv's isolated environment without uvicorn.
    try:
        from experiments.lan import lan_interface

        return str(lan_interface().ip)
    except ImportError:
        routes = json.loads(
            subprocess.check_output(["ip", "-j", "-4", "route", "show", "default"])
        )
        for route in sorted(routes, key=lambda x: x.get("metric", 0)):
            address = route.get("prefsrc")
            device = route.get("dev", "")
            if address and (Path("/sys/class/net") / device / "device").exists():
                ip = ipaddress.IPv4Address(address)
                if any(
                    ip in ipaddress.IPv4Network(net)
                    for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
                ):
                    return str(ip)
        raise ValueError("Не найден частный IPv4-адрес. Укажите --host.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", help="Private IPv4 address of the Memdex server")
    args = parser.parse_args()
    host = ipaddress.IPv4Address(args.host or default_host())
    if not any(
        host in ipaddress.IPv4Network(net)
        for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
    ):
        parser.error("--host должен быть частным IPv4-адресом")
    raw = json.loads((PRIVATE / "humor50.json").read_text(encoding="utf-8"))
    cards = []
    for i in range(1, 6):
        code = raw[str(i)]
        if (
            not isinstance(code, str)
            or len(code) != 6
            or not code.isascii()
            or not code.isdecimal()
        ):
            raise ValueError("Ожидается шестизначный код каждого участника")
        url = f"http://{host}:8732/#{i}-{code}"
        parsed = urlsplit(url)
        assert parsed.netloc == f"{host}:8732" and parsed.fragment == f"{i}-{code}"
        qr = qrcode.QRCode(
            error_correction=qrcode.constants.ERROR_CORRECT_M, border=4, box_size=8
        )
        qr.add_data(url)
        qr.make(fit=True)
        svg = qr.make_image(image_factory=qrcode.image.svg.SvgPathImage).to_string(
            encoding="unicode"
        )
        cards.append(f'''<article>
          <h2>Участник {i}</h2>
          <a href="{html.escape(url, quote=True)}" aria-label="Открыть доступ участника {i}">{svg}</a>
          <p>Код <strong>{code}</strong></p>
          <a class="address" href="{html.escape(url, quote=True)}">{html.escape(url)}</a>
        </article>''')
    page = (
        """<!doctype html><html lang="ru"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <meta name="referrer" content="no-referrer"><title>Доступ для участников</title>
    <style>
    *{box-sizing:border-box}body{margin:0;background:#f6f7fb;color:#171c29;font:16px system-ui,sans-serif}
    main{max-width:1450px;margin:auto;padding:28px}h1{font-size:clamp(22px,3vw,32px);margin:0 0 8px}
    .intro{color:#4b5565;margin:0 0 24px}section{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:14px}
    article{background:#fff;border:1px solid #e1e4eb;border-radius:16px;padding:16px;text-align:center;min-width:0}
    h2{font-size:18px;margin:0 0 8px}svg{display:block;width:min(100%,210px);height:auto;margin:auto}
    p{margin:8px 0;font-size:17px}strong{font-variant-numeric:tabular-nums;letter-spacing:.1em}
    .address{font-size:12px;overflow-wrap:anywhere;color:#315baf}
    @media(max-width:850px){section{grid-template-columns:repeat(2,minmax(0,1fr))}}
    @media(max-width:420px){main{padding:16px}section{grid-template-columns:1fr}}
    @media(max-height:700px) and (min-width:851px){main{padding:12px}svg{max-height:42vh}.intro{margin-bottom:8px}}
    </style></head><body><main><h1>Доступ к исследованию</h1>
    <p class="intro">Каждый участник открывает свою ссылку или сканирует свой QR-код.</p>
    <section>"""
        + "".join(cards)
        + "</section></main></body></html>"
    )
    PRIVATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(prefix=".humor50-", suffix=".tmp", dir=PRIVATE)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(page)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(filename, OUTPUT)
    finally:
        if os.path.exists(filename):
            os.unlink(filename)
    print(f"Созданы 5 карточек: {OUTPUT}")


if __name__ == "__main__":
    main()

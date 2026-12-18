"""Offline Memdex web smoke test with four validation images and a mock API."""
import base64
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import time
from urllib.parse import parse_qs, urlsplit
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("/tmp/memdex-four")
OUT.mkdir(exist_ok=True)
EXAMPLES = ["y35", "f350", "y40", "y58", "y31", "f305", "f444", "y95"]
IDS = ["y7", "y140", "y6", "y58"]
MODES = {"meaning": "По смыслу", "image": "По картинке", "text": "По тексту"}
RECORDS = {}
for path, fields in [
    ("ocr/v5_mobile_cyr_small_original_512_cpu", ["ocr_raw"]),
    ("vlm/qwen3vl4_q4_balanced_cyr_small", ["caption", "meaning"]),
]:
    tbl = pq.read_table(ROOT / f"results/{path}.parquet",
                        columns=["id", *fields], filters=[("id", "in", EXAMPLES + IDS)])
    for row in tbl.to_pylist():
        RECORDS.setdefault(row["id"], {"image": "/image/" + row["id"]}).update(row)


class Mock(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        path = urlsplit(self.path)
        route, query = path.path, parse_qs(path.query)
        key = route.split("/")[-1]
        mime = "application/json"
        if route == "/api/info":
            gpu = self.server.gpu
            data = dict(scope="validation", count=100, model="nf4" if gpu else "bge",
                        device="cuda" if gpu else "cpu", examples=[RECORDS[i] for i in EXAMPLES],
                        quality=gpu, vision=gpu, mistral=gpu, rerank=gpu, fusion=gpu)
        elif route == "/api/progress":
            data = {"stage": "validation"}
        elif route == "/api/search":
            assert query["k"] == ["4"]
            self.server.history.append(query)
            size = {"none": 0, "one": 1, "two": 2, "three": 3}.get(query["q"][0], 4)
            data = dict(ms=32.4, items=[RECORDS[k] for k in IDS[:size]])
        elif route.startswith("/api/meme/") and key in RECORDS:
            data = RECORDS[key]
        elif route.startswith("/image/") and key in RECORDS:
            mime, data = "image/jpeg", (ROOT / f"data/images/{key}.jpg").read_bytes()
        elif route == "/" or (route.startswith("/ui/") and ".." not in route):
            f = ROOT / "web" / (route.lstrip("/") or "index.html")
            mime = {".html": "text/html", ".css": "text/css", ".js": "text/javascript",
                    ".svg": "image/svg+xml", ".woff2": "font/woff2"}[f.suffix]
            data = f.read_bytes()
        else:
            return self.send_error(404)
        if isinstance(data, dict):
            data = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def verify(sock, server):
    stream = sock.makefile("rb")

    def read():
        size = b""
        while not size.endswith(b":"):
            ch = stream.read(1)
            if not ch:
                raise RuntimeError("Firefox disconnected")
            size += ch
        return json.loads(stream.read(int(size[:-1])))

    assert read()["applicationType"] == "gecko"

    def call(command, **params):
        payload = json.dumps([0, 1, "WebDriver:" + command, params]).encode()
        sock.sendall(str(len(payload)).encode() + b":" + payload)
        reply = read()
        if reply[2]:
            raise RuntimeError(reply[2])
        return reply[3]

    def js(code):
        return call("ExecuteScript", args=[], newSandbox=True,
                    script="const $=s=>document.querySelector(s); " + code)["value"]

    def wait(expr):
        start = time.monotonic()
        while not js("return " + expr):
            if time.monotonic() - start > 6:
                raise AssertionError((expr, js("return document.body.innerText")))
            time.sleep(.07)

    def visit(path):
        call("Navigate", url=f"http://127.0.0.1:{server.server_port}" + path)

    def click(selector):
        js(f"$('{selector}').click()")

    def snap(name, **options):
        time.sleep(.3)
        png = call("TakeScreenshot", full=False, **options)["value"]
        (OUT / f"{name}.png").write_bytes(base64.b64decode(png))

    def loaded(count):
        wait(f"document.querySelectorAll('.card').length==={count} && $('section').getAttribute('aria-busy')==='false' && [...document.querySelectorAll('.card img')].every(i=>i.naturalWidth)")

    def controls(selected):
        labels = js("""return [...document.querySelectorAll('input[type=radio][name=mode]')]
            .map(r=>[r.value,r.labels[0].innerText.trim(),r.checked])""")
        assert labels == [[key, label, key == selected] for key, label in MODES.items()], labels
        assert js("""return !document.querySelector('select') &&
            !!$('footer a[href="/experiments"]') &&
            [...document.querySelectorAll('a[href^="/experiments"]')].every(a=>a.closest('footer'))""")
        visible = js("return document.body.innerText.split($('footer').innerText)[0]")
        assert not re.search(r"\b(?:Edge|Giga|RRF|BM25|Mistral|Qwen|OCR|BGE|NF4)\b|\d\s*(?:мс|ms)\b",
                             visible, re.IGNORECASE), visible

    def check_search(mode, api_mode):
        loaded(4)
        controls(mode)
        assert js("return $('#query').value") == "уставший кот"
        params = parse_qs(urlsplit(js("return location.href")).query)
        assert params["q"] == ["уставший кот"]
        assert params.get("mode", ["meaning"]) == [mode]
        request = server.history[-1]
        assert request["mode"] == [api_mode] and request["q"] == params["q"], request

    def change_mode(mode, api_mode):
        before = len(server.history)
        js(f"""$('input[name=mode][value={mode}]').labels[0].click()""")
        deadline = time.monotonic() + 6
        while len(server.history) == before and time.monotonic() < deadline:
            time.sleep(.05)
        assert len(server.history) > before, f"Missing search after switching to {mode}"
        check_search(mode, api_mode)

    call("NewSession", capabilities={})
    call("SetWindowRect", width=1420, height=1030)
    visit("/")
    loaded(8)
    controls("meaning")
    assert not server.history
    snap("home")
    visit("/?q=уставший+кот")
    check_search("meaning", "auto")
    assert js("return [...document.querySelectorAll('.card img')].map(i=>i.getAttribute('src'))") == ["/image/"+k for k in IDS]
    assert js("return $('.lead .get').href === $('.lead .card img').src")
    snap("search")
    call("SetWindowRect", width=1366, height=854)
    snap("laptop")
    call("SetWindowRect", width=1420, height=1030)
    click(".lead .mark")
    wait("$('.lead .mark').getAttribute('aria-pressed')==='true'")
    click(".alternatives .card")
    wait("$('dialog').open && $('#position').innerText==='2 / 4'")
    click("#prev")
    assert js("return $('#position').innerText==='1 / 4' && $('#like').getAttribute('aria-pressed')==='true'")
    snap("detail")
    click("#close")
    click("#favorites")
    loaded(1)
    click("#back")
    loaded(4)
    click(".lead .mark")
    for mode, api_mode in (("image", "mistral"), ("text", "rrf"), ("meaning", "auto")):
        change_mode(mode, api_mode)
        snap("mode-" + mode)
    for mode, api_mode in (("image", "mistral"), ("text", "rrf")):
        visit("/?mode=" + mode + "&q=уставший+кот")
        check_search(mode, api_mode)
    for i, query in enumerate(("none", "one", "two", "three")):
        visit("/?q=" + query)
        loaded(i)
        assert js("return $('#empty').hidden") == bool(i)
    visit("/?q=уставший+кот")
    loaded(4)
    call("SetWindowRect", width=950, height=1000)
    snap("tablet")
    js("""const f=document.createElement('iframe')
        f.style='display:block;width:390px;height:844px;border:none'
        f.src='/?q=уставший+кот'; document.body.replaceChildren(f)""")
    wait("$('iframe').contentDocument.querySelectorAll('.card').length===4")
    frame = next(iter(js("return $('iframe')").values()))
    snap("mobile", id=frame)
    for width in [320, 360, 375, 390, 430, 560, 680, 720, 800, 801, 820, 920]:
        js(f"$('iframe').style.width='{width}px'")
        assert js("""let d=$('iframe').contentDocument
            const btn=d.querySelector('.lead .mark')
            const labels=[...d.querySelectorAll('input[name=mode]')].map(r=>r.labels[0])
            return d.documentElement.scrollWidth<=d.documentElement.clientWidth &&
                   labels.length===3 && labels.every(l=>l.getBoundingClientRect().width>0 &&
                      l.getBoundingClientRect().right<=d.documentElement.clientWidth) &&
                   btn.scrollWidth<=btn.clientWidth && btn.scrollHeight<=btn.clientHeight &&
                   btn.getBoundingClientRect().height>=44"""), width
        if width == 320:
            snap("compact", id=frame)
    js("$('iframe').style.width='390px';$('iframe').contentDocument.querySelector('.card').click()")
    snap("mobile-detail", id=frame)
    server.gpu = False
    visit("/?q=уставший+кот")
    check_search("meaning", "auto")
    change_mode("image", "desc")
    change_mode("text", "rrf")
    change_mode("meaning", "auto")
    click("#clear")
    loaded(8)
    call("DeleteSession")
    print(f"Four results, three modes, deep links, favourites, short lists, mobile and CPU fallback OK. Screenshots: {OUT}")


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 0), Mock) as server:
        server.history, server.gpu = [], True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        snap = Path.home() / "snap/firefox/common"
        with tempfile.TemporaryDirectory(dir=snap if snap.is_dir() else None) as profile:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            (Path(profile) / "user.js").write_text(f'user_pref("marionette.port", {port});')
            firefox = subprocess.Popen(
                ["firefox", "--headless", "--marionette", "--no-remote", "--profile", profile],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                for _ in range(90):
                    try:
                        connection = socket.create_connection(("127.0.0.1", port), timeout=30)
                        break
                    except OSError:
                        time.sleep(.3)
                else:
                    raise RuntimeError("Firefox failed to start")
                with connection:
                    verify(connection, server)
            finally:
                firefox.terminate()
                firefox.wait(15)
                server.shutdown()

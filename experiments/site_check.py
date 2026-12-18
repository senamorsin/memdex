"""Run an offline Firefox UI smoke test against the existing local Memdex service."""

import base64
import csv
import json
import socket
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = "http://127.0.0.1:8731"
OUT = Path("results/site")
OUT.mkdir(parents=True, exist_ok=True)
SNAP = Path.home() / "snap/firefox/common"


def loopback_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def verify(conn):
    buf = conn.makefile("rb")

    def read():
        size = b""
        while not size.endswith(b":"):
            char = buf.read(1)
            if not char:
                raise RuntimeError("Firefox disconnected")
            size += char
        return json.loads(buf.read(int(size[:-1])))

    assert read()["applicationType"] == "gecko"

    def call(command, **kw):
        blob = json.dumps([0, 1, "WebDriver:" + command, kw]).encode()
        conn.sendall(str(len(blob)).encode() + b":" + blob)
        response = read()
        if response[2]:
            raise RuntimeError(response[2])
        return response[3]

    def js(code):
        return call(
            "ExecuteScript",
            script="const $=s=>document.querySelector(s); " + code,
            args=[],
            newSandbox=True,
        )["value"]

    def wait(expr, seconds=30):
        start = time.monotonic()
        while not js("return " + expr):
            if time.monotonic() - start > seconds:
                raise AssertionError(expr)
            time.sleep(0.15)

    def visit(path):
        call("Navigate", url=ROOT + path)

    def click(selector):
        js("$(" + json.dumps(selector) + ").click()")

    def snap(name, **kw):
        time.sleep(0.45)
        data = call("TakeScreenshot", full=False, **kw)["value"]
        (OUT / f"{name}.png").write_bytes(base64.b64decode(data))

    def loaded(count):
        wait(
            f"document.querySelectorAll('.card').length==={count} && $('section').getAttribute('aria-busy')==='false'"
        )
        wait(
            "Array.from(document.querySelectorAll('.card img')).slice(0,8).every(i=>i.naturalWidth>0)"
        )

    call("NewSession", capabilities={})
    call("SetWindowRect", width=1440, height=1000)
    visit("/")
    loaded(8)
    print(js("return $('#status').textContent"))
    snap("home")
    click(".card")
    wait("$('dialog').open && $('.image img').naturalWidth>0")
    snap("detail")
    link = js("return $('#download').href")
    click("#next")
    assert js("return $('#download').href") != link
    click("#prev")
    assert js("return $('#download').href") == link
    click("#like")
    click("#close")
    click("#favorites")
    loaded(1)
    call("Refresh")
    loaded(1)
    assert js("return $('.card img').src") == link
    snap("saved")
    click(".mark")
    wait("!$('#empty').hidden && $('.saved') && !$('.card')")
    click("#back")
    loaded(8)
    # Capture the response already used by the page. No benchmark or extra search.
    js("""const script=document.createElement('script')
        script.textContent=`const oldFetch=window.fetch;
        window.fetch=async (...args)=>{
          const response=await oldFetch(...args);
          if(String(args[0]).includes('/api/search?')) {
            const d=await response.clone().json()
            document.body.dataset.apiIds=d.items.map(i=>i.image).join(',')
          }
          return response
        }`
        document.body.appendChild(script)""")
    click("nav button")
    loaded(4)
    assert js("return location.search.includes('q=')")
    assert js(
        "return $('.lead .card') && document.querySelectorAll('.alternatives .card').length===3"
    )
    paths = js(
        "return Array.from(document.querySelectorAll('.matches .card img'),i=>i.getAttribute('src'))"
    )
    assert len(set(paths)) == 4 and paths == js(
        "return document.body.dataset.apiIds.split(',')"
    )
    assert js("return $('#more').hidden")
    snap("search")
    for mode in ("image", "text"):
        js(f"""$('input[name=mode][value={mode}]').labels[0].click()""")
        loaded(4)
        assert js("return location.search.includes('mode=" + mode + "')")
        assert js("return !$('.title small').innerText")
        assert js("""return [...document.querySelectorAll('.matches .card img')]
            .map(i=>i.getAttribute('src')).join(',')===document.body.dataset.apiIds""")
    print("All three search methods matched the API")
    click("#clear")
    loaded(8)
    print("Saved IDs, modal, main meme and 3 other API results, clear OK")
    call("SetWindowRect", width=860, height=960)
    snap("tablet")
    js("""const f=document.createElement('iframe')
        f.style='display:block;width:390px;height:840px;border:none'
        f.src='/';document.body.replaceChildren(f)""")
    wait("$('iframe').contentDocument.querySelectorAll('.card').length===8")
    frame = next(iter(js("return $('iframe')").values()))
    snap("mobile", id=frame)
    for width in [320, 360, 375, 390, 430, 560, 680, 720, 820]:
        js(f"$('iframe').style.width='{width}px'")
        assert js("""let d=$('iframe').contentDocument
            return d.documentElement.scrollWidth<=d.documentElement.clientWidth"""), (
            width
        )
    js(
        "$('iframe').style.width='390px';$('iframe').contentDocument.querySelector('.card').click()"
    )
    snap("mobile-detail", id=frame)
    print("Responsive search layout 320–820 px OK")
    call("SetWindowRect", width=1440, height=1000)
    visit("/experiments")
    wait("document.querySelectorAll('tbody tr').length===3")
    snap("leaders")
    click("#top")
    wait("document.querySelectorAll('tbody tr').length===10")
    snap("top10")
    with open("results/dev/all_procedures.csv") as inp:
        ranking = sorted(csv.DictReader(inp), key=lambda r: -float(r["quality"]))
    expected = [r["method"] for r in ranking[:10]]
    methods = (
        "return [...document.querySelectorAll('tbody td:first-child')].map(t=>t.title)"
    )
    assert js(methods) == expected
    js("$('#split').value='test';$('#split').dispatchEvent(new Event('change'))")
    wait("document.querySelectorAll('tbody tr').length===10")
    assert sorted(js(methods)) == sorted(expected)
    click("#clear")
    wait("document.querySelectorAll('tbody tr').length===1457")
    click("#limits")
    wait("document.querySelectorAll('tbody tr').length===899")
    visit("/experiments?top=10&split=test")
    wait("document.querySelectorAll('tbody tr').length===10")
    assert sorted(js(methods)) == sorted(expected)
    print("Dev rank, locked test view and budget filters OK")
    call("DeleteSession")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=SNAP if SNAP.is_dir() else None) as folder:
        port = loopback_port()
        (Path(folder) / "user.js").write_text(f'user_pref("marionette.port", {port});')
        proc = subprocess.Popen(
            [
                "firefox",
                "--headless",
                "--marionette",
                "--no-remote",
                "--profile",
                folder,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            for _ in range(90):
                try:
                    sock = socket.create_connection(("127.0.0.1", port), timeout=30)
                    break
                except OSError:
                    time.sleep(0.3)
            else:
                raise RuntimeError("Firefox failed to start")
            with sock:
                verify(sock)
        finally:
            proc.terminate()
            proc.wait(15)

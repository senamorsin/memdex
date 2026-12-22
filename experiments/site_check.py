"""Run an offline Firefox UI smoke test against the existing local Memdex service."""

import argparse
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


def verify(conn, *, search_only=False):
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
        # Images below the fold may not have been requested yet.
        if count:
            wait("$('.card img').naturalWidth>0")

    def current_ids():
        return js(
            "return Array.from(document.querySelectorAll('.tile .mark'),b=>b.dataset.id)"
        )

    def opened(key):
        wait(
            "$('#viewer').open && !$('#copy').disabled && !$('#share').disabled && "
            "$('#download').pathname==='/image/'+new URL(location.href).searchParams.get('meme') && "
            "$('.image img').src===$('#download').href && $('.image img').complete && "
            "$('.image img').naturalWidth>0 && $('#like').dataset.id==="
            + json.dumps(key)
        )

    def inject(code):
        # Page-world test doubles, isolated in a temporary browser profile.
        js(
            "const s=document.createElement('script');s.textContent="
            + json.dumps(code)
            + ";document.body.appendChild(s);s.remove()"
        )

    call("NewSession", capabilities={})
    call("SetWindowRect", width=1440, height=1000)
    example = ".intro nav button[data-example]"
    visit("/")
    loaded(0)
    assert js("return !document.querySelector('dialog[open]') && $('#empty').hidden")
    assert js(r"""return !performance.getEntriesByType('resource').some(({name}) =>
        /^\/(thumbnail|image|api\/search)\b/.test(new URL(name).pathname))""")
    read_examples = (
        f"""return [...document.querySelectorAll('{example}')].map(b=>b.textContent)"""
    )
    examples = js(read_examples)
    assert len(set(examples)) == len(examples) == 4 and all(examples)
    read_pair = "return [...document.querySelectorAll('.hero img')].map(img=>img.alt)"
    assert js(read_pair) == ["Спящий кот с тремя мандаринами на голове", "Мем «Воздуханы»"]
    wait("[...document.querySelectorAll('.hero img')].every(img=>img.naturalWidth)")
    click("#shuffle")
    assert set(examples).isdisjoint(js(read_examples))
    assert js("return !location.search && !$('.card') && !$('#query').value")
    print(js("return $('#status').textContent"))
    snap("home")

    background = "return getComputedStyle(document.body).backgroundColor"
    initial = js(background)
    click("#theme")
    changed = js(background)
    assert changed != initial
    call("Refresh")
    loaded(0)
    assert js(background) == changed
    snap("theme")
    click("#theme")
    click(example)
    loaded(12)
    first, second = current_ids()[:2]
    assert js("return $('.card img').getAttribute('src')") == "/thumbnail/" + first
    click(".card")
    opened(first)
    snap("detail")

    # Never invoke a native share sheet, clipboard or download during this test.
    inject("""
        const state = document.body.dataset
        Object.defineProperties(navigator, {
          canShare:{value:({files})=>!state.unsupported && files.length===1 && files[0] instanceof File},
          share:{value:async ({files})=>{state.shared = files[0].type}},
          clipboard:{value:{write:async ([item])=>{
            state.copied = (await item.getType('image/png')).type
          }}}
        })
        state.mocked = 'yes'
    """)
    wait("document.body.dataset.mocked==='yes'")
    click("#share")
    wait("document.body.dataset.shared?.startsWith('image/')")
    click("#copy")
    wait("document.body.dataset.copied==='image/png'")
    js("document.body.dataset.unsupported = 'yes'")
    click("#share")
    wait("!$('#file-help').hidden")
    assert js(
        "return $('#save-file').href===$('#download').href && $('#open-file').href===$('#download').href"
    )
    click("#next")
    opened(second)
    assert js("return $('#file-help').hidden")
    click("#prev")
    opened(first)
    click("#like")
    click("#close")
    wait("!$('#viewer').open && !location.search.includes('meme=')")
    click("#favorites")
    loaded(1)
    call("Refresh")
    loaded(1)
    assert current_ids() == [first]
    assert js("return $('#favorites').innerText.trim() === 'Избранное'")
    snap("saved")
    click(".mark")
    wait("!$('#empty').hidden && $('.saved') && !$('.card') && !$('#toast').hidden")
    click("#toast button")
    loaded(1)
    assert current_ids() == [first]
    click("#back")
    loaded(12)
    click("#recent")
    loaded(2)
    assert current_ids() == [first, second]
    click("#clear-recent")
    loaded(0)
    assert js("return !$('#empty').hidden && !$('.toolbar small').textContent")
    click("#empty button")
    loaded(12)
    click("#clear")
    loaded(0)
    print("Theme, viewer, file actions, favourites, undo and recent views OK")

    # Cross the boundary of a *server-paged* tag gallery too.
    tag = js("""return [...document.querySelectorAll('#facet-filter option')].find(
      o=>parseInt(o.textContent.split(' · ').pop(),10)>=24)?.value || ''""")
    if tag:
        js(
            f"$('#facet-filter').value={json.dumps(tag)};"
            "$('#facet-filter').dispatchEvent(new Event('change'))"
        )
        loaded(12)
        click(".tile:last-child .card")
        opened(current_ids()[-1])
        js("$('#next').click(); $('#next').click()")
        wait("$('#position').textContent.startsWith('14 / ')")
        js("$('#prev').click(); $('#prev').click()")
        wait("$('#position').textContent.startsWith('12 / ')")
        click("#next")
        wait("$('#position').textContent.startsWith('13 / ')")
        click("#close")
        wait("!$('#viewer').open && location.search.includes('page=2')")
        js(
            "$('#facet-filter').value='';$('#facet-filter').dispatchEvent(new Event('change'))"
        )
        loaded(0)
        print("Tag gallery 12 to 13 and rapid 12 to 14 to 12 OK")

    # Capture only the result IDs already requested by the interface.
    inject("""
        const oldFetch = window.fetch
        window.fetch = async (...args) => {
          const response = await oldFetch(...args)
          const path = new URL(args[0], location.href).pathname
          if (['/api/search','/api/search/image','/api/similar'].includes(path)) {
            const data = await response.clone().json()
            document.body.dataset.apiIds = JSON.stringify(data.items.map(item => item.id))
          }
          return response
        }
    """)

    def check_results():
        wait(
            "document.body.dataset.apiIds && $('section').getAttribute('aria-busy')==='false'"
        )
        ids = js("return JSON.parse(document.body.dataset.apiIds)")
        assert ids and len(ids) == len(set(ids)) <= 100
        loaded(min(12, len(ids)))
        assert current_ids() == ids[:12]
        assert js("return $('#pagination').hidden") == (len(ids) <= 12)
        js("delete document.body.dataset.apiIds")
        return ids

    click(example)
    first = check_results()[0]
    if js("return !!$('.tile-similar')"):
        click(".tile-similar")
        assert first not in check_results()
        assert js("return new URL(location.href).searchParams.get('similar')") == first
        click("#back")
        first = check_results()[0]

    if js("return !$('#photo-pick').hidden"):
        # Re-encode an already public example as if selected in the file picker.
        inject("""
            const picker = document.querySelector('#photo-file')
            const card = document.querySelector('.card img')
            const canvas = document.createElement('canvas')
            canvas.width = card.naturalWidth
            canvas.height = card.naturalHeight
            canvas.getContext('2d').drawImage(card, 0, 0, canvas.width, canvas.height)
            canvas.toBlob(blob => {
              const dt = new DataTransfer()
              dt.items.add(new File([blob], 'local.png', {type: 'image/png'}))
              picker.files = dt.files
              picker.dispatchEvent(new Event('change'))
            })
        """)
        found = check_results()
        assert first in found[:5], "Uploaded example not found"
        assert js(
            "return !$('#photo-clear').hidden && !location.href.includes('local.png')"
        )
        click("#photo-clear")
        print("Photo search, preview and clear OK")
    else:
        click("#clear")
    loaded(0)

    if js("return !$('#emotions').hidden"):
        js(
            """const e=$('#emotion-filter');e.selectedIndex=1;e.dispatchEvent(new Event('change'))"""
        )
        wait("$('.card') && $('section').getAttribute('aria-busy')==='false'")
        assert js(
            "return new URL(location.href).searchParams.get('emotion')===$('#emotion-filter').value"
        )
        call("Back")
        wait("!location.search")
        loaded(0)
    click(example)
    ids = check_results()
    assert js("return location.search.includes('q=')")
    snap("search")
    if len(ids) >= 36:
        for page in [2, 3]:
            click("#page-next")
            loaded(12)
            assert current_ids() == ids[(page - 1) * 12 : page * 12]
        click("#favorites")
        loaded(1)
        click("#back")
        loaded(12)
        assert current_ids() == ids[24:36]
        for _ in range(2):
            click("#page-prev")
            loaded(12)
        assert current_ids() == ids[:12]
        print("Restored page 3 after visiting favourites")
    if len(ids) > 12:
        click("#page-next")
        loaded(len(ids[12:24]))
        assert current_ids() == ids[12:24]
        click(".card")
        opened(ids[12])
        js("$('#prev').click(); $('#prev').click()")
        opened(ids[10])
        click("#next")
        opened(ids[11])
        if len(ids) >= 14:
            js("$('#next').click(); $('#next').click()")
            opened(ids[13])
            js("$('#prev').click(); $('#prev').click()")
            opened(ids[11])
        click("#close")
        wait("!$('#viewer').open && !location.search.includes('page=')")
        assert current_ids() == ids[:12]
    for mode in ("image", "text"):
        js(f"""$('input[name=mode][value={mode}]').labels[0].click()""")
        check_results()
        assert js("return location.search.includes('mode=" + mode + "')")
    print("All three search methods matched the API")
    click("#clear")
    loaded(0)
    call("SetWindowRect", width=860, height=960)
    snap("tablet")
    js("""const f=document.createElement('iframe')
        f.style='display:block;width:390px;height:840px;border:none'
        f.src='/';document.body.replaceChildren(f)""")
    wait("$('iframe').contentDocument.querySelector('section[aria-busy=false]')")
    assert js("return !$('iframe').contentDocument.querySelector('.card')")
    frame = next(iter(js("return $('iframe')").values()))
    snap("mobile", id=frame)
    widths = [320, 360, 375, 390, 430, 560, 680, 720, 820]
    for width in widths:
        js(f"$('iframe').style.width='{width}px'")
        assert js("""let d=$('iframe').contentDocument
            return d.documentElement.scrollWidth<=d.documentElement.clientWidth &&
                [...d.querySelectorAll('header .links a:not([hidden])')].every(a =>
                    a.innerText.trim() && a.scrollWidth <= a.clientWidth + 1)"""), width
    js(f"$('iframe').contentDocument.querySelector('{example}').click()")
    wait("$('iframe').contentDocument.querySelectorAll('.card').length>=2")
    second = js(
        "return $('iframe').contentDocument.querySelectorAll('.tile .mark')[1].dataset.id"
    )
    for width in widths:
        js(f"$('iframe').style.width='{width}px'")
        assert js("""let d=$('iframe').contentDocument
            return d.documentElement.scrollWidth<=d.documentElement.clientWidth &&
                d.querySelector('.mark').getBoundingClientRect().width>=40"""), width
    js("""$('iframe').style.width='390px'
        $('iframe').contentDocument.querySelector('.card').click()""")
    wait("$('iframe').contentDocument.querySelector('#viewer').open")
    snap("mobile-detail", id=frame)
    js("""const frame=$('iframe').contentDocument.querySelector('.image')
        for (const [type,x] of [['touchstart',215],['touchend',15]]) {
          const event=new Event(type), t={clientX:x,clientY:75}
          Object.defineProperty(event,'touches',{value:type==='touchstart'?[t]:[]})
          Object.defineProperty(event,'changedTouches',{value:[t]})
          frame.dispatchEvent(event)
        }""")
    wait(
        "$('iframe').contentDocument.querySelector('#like').dataset.id==="
        + json.dumps(second)
    )
    print("Responsive search layout 320–820 px and swiping OK")
    if search_only:
        call("DeleteSession")
        return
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--search-only", action="store_true", help="Skip benchmark pages"
    )
    args = parser.parse_args()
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
                verify(sock, search_only=args.search_only)
        finally:
            proc.terminate()
            proc.wait(15)

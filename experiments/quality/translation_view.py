"""Read-only local comparison of FLUX output from Russian and English scenes.

Run from the repository with python -m experiments.quality.translation_view.
"""

import json
import secrets
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

RESULTS = Path(__file__).resolve().parents[2] / "results"
STUDY = RESULTS / "generation_study_3"
PAIRS = RESULTS / "scene_translation"
FIRST = ("06", "09", "11")
ORDER = FIRST + tuple(f"{n:02}" for n in range(1, 21) if f"{n:02}" not in FIRST)
SUFFIXES = ("ru-bg.png", "en-bg.png", "ru.png", "en.png")
ALLOWED = frozenset(f"{key}-{suffix}" for key in ORDER for suffix in SUFFIXES)
HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Referrer-Policy": "no-referrer",
}
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
)


def complete_png(path):
    """Exclude partial writes without decoding or loading all 80 images."""
    try:
        if path.is_symlink() or not path.is_file():
            return False
        with path.open("rb") as stream:
            if stream.read(8) != b"\x89PNG\r\n\x1a\n":
                return False
            stream.seek(-12, 2)
            return stream.read() == b"\0\0\0\0IEND\xaeB`\x82"
    except OSError:
        return False


def fields(path, *keys):
    if path.is_symlink() or not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and all(isinstance(data.get(k), str) for k in keys):
        return tuple(data[k] for k in keys)
    return None


def ready_pairs():
    pairs = []
    for key in ORDER:
        if not all(complete_png(PAIRS / f"{key}-{s}") for s in SUFFIXES):
            continue
        try:
            original = fields(STUDY / f"{key}.json", "topic", "prompt", "caption")
            scene = fields(PAIRS / f"{key}.json", "prompt", "translation")
        except (OSError, ValueError):
            continue
        if not original or not scene:
            continue
        topic, draft, caption = original
        prompt, translation = scene
        if (
            not topic.strip()
            or not translation.strip()
            or not prompt.strip()
            or prompt != draft
        ):
            continue
        pairs.append(
            {
                "id": key,
                "topic": topic,
                "ru": prompt,
                "en": translation,
                "caption": caption,
            }
        )
    return pairs


@app.get("/images/{filename}")
def image(filename: str):
    if filename not in ALLOWED or not complete_png(PAIRS / filename):
        raise HTTPException(404)
    return FileResponse(PAIRS / filename, media_type="image/png", headers=HEADERS)


@app.get("/")
def index():
    # Keep JSON in a script data block. User-provided text cannot close that block.
    data = json.dumps(ready_pairs(), ensure_ascii=False).replace("<", "\\u003c")
    nonce = secrets.token_urlsafe(18)
    policy = (
        f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; "
        "img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
    )
    return HTMLResponse(
        PAGE.replace("@nonce@", nonce).replace("@pairs@", data),
        headers={**HEADERS, "Content-Security-Policy": policy},
    )


PAGE = """<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Memdex · Сцены FLUX</title>
<link rel="icon" href="data:,">
<style nonce="@nonce@">
:root{--ink:#191a1c;--paper:#f7f7f3;--edge:#dedfda;--sub:#5f625e;--lime:#d2fa48;--violet:#593dc1}
*{box-sizing:border-box}
[hidden]{display:none!important}
body{margin:0 auto;width:min(94%,1120px);padding-bottom:32px;background:var(--paper);color:var(--ink);font:16px/1.45 Inter,"Segoe UI",Arial,sans-serif;letter-spacing:-.018em}
button,select{cursor:pointer;min-height:44px;background:white;border:1px solid var(--edge);border-radius:14px;color:inherit;font:inherit;font-weight:600;letter-spacing:inherit;padding:0 15px}
button:disabled,select:disabled{opacity:.55;cursor:default}
button:hover:enabled,select:hover:enabled{border-color:var(--ink)}
:focus-visible{outline:3px solid var(--violet);outline-offset:3px}
h1,p,figure{margin:0}
header,.brand,.controls,nav,.switch,.heading,.info,figcaption,.caption{display:flex;align-items:center;gap:12px}
header{height:76px;border-bottom:1px solid var(--edge);font-size:14px}
.brand{font-weight:850;font-size:28px;gap:6px;letter-spacing:-.07em}
.brand svg{height:34px;transform:rotate(-12deg)}
#status{margin-left:auto;color:var(--sub);font-variant-numeric:tabular-nums}
#refresh{font-size:14px;background:none;border-color:transparent;padding-inline:8px}
#refresh:hover{text-decoration:underline}
#empty{margin-top:60px;text-align:center}
.heading{justify-content:space-between;margin:24px 0 6px}
h1{font-size:clamp(28px,3.8vw,46px);font-weight:780;line-height:1.08;letter-spacing:-.055em;overflow-wrap:anywhere}
nav{flex:none;gap:6px;min-width:0}
nav button{font-size:21px;width:46px;padding:0}
#next{background:var(--lime);border-color:transparent}
#next:hover:enabled{border-color:var(--ink)}
select{width:clamp(180px,23vw,300px);min-width:0;text-overflow:ellipsis;font-size:15px}
.info{justify-content:space-between;margin-bottom:16px}
.info p,#empty p{color:var(--sub);font-size:15px;margin-top:6px}
.switch{background:#eaeae5;padding:4px;gap:2px;border-radius:16px;flex:none}
.switch button{border:0;background:transparent;color:var(--sub);font-size:14px;min-height:36px;border-radius:12px}
.switch [aria-pressed=true]{color:white;background:var(--ink)}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
figure{background:white;border:1px solid var(--edge);border-radius:22px;padding:10px;overflow-wrap:anywhere}
.picture{position:relative;display:grid;place-items:center;cursor:zoom-in;border:none;background:#efefeb;width:100%;padding:0;height:clamp(315px,calc(100svh - 409px),532px);overflow:hidden}
.picture:after{content:"↗";position:absolute;right:9px;top:9px;width:28px;line-height:28px;background:#ffffffec;border-radius:50%;font-size:16px}
.picture:hover:enabled:after{background:var(--lime)}
img{display:block;width:100%;height:100%;object-fit:contain;min-height:0;min-width:0}
figcaption{padding:14px 8px 7px;gap:8px;font-size:14px;font-weight:670}
figcaption span{font-size:12px;line-height:1;background:var(--lime);padding:5px 7px;border-radius:7px;letter-spacing:.02em}
#english span{background:#ece7fb;color:var(--violet)}
figure p{padding:0 8px 8px;white-space:pre-line}
.caption{margin:16px 0 0;padding:14px 18px;font-size:15px;border:1px solid var(--edge);border-radius:16px;align-items:baseline}
.caption strong{white-space:nowrap;color:var(--sub);font-size:14px}
#caption{white-space:pre-line;overflow-wrap:anywhere}
.help{font-size:13px;text-align:center;color:var(--sub);margin-top:12px}
dialog{background:transparent;border:0;padding:0;max-height:96dvh;max-width:96vw;overflow:hidden}
dialog::backdrop{background:#121314e8}
dialog img{max-height:94dvh;max-width:94vw;width:auto;height:auto}
dialog button{position:absolute;right:8px;top:8px;width:44px;border-radius:50%;font-size:25px;padding:0}
@media(max-width:850px){
 header{height:62px}
 .heading{flex-direction:column;align-items:stretch;gap:12px;margin-top:16px}
 nav select{flex:1}
 .pair{gap:10px}
 figure{padding:7px;border-radius:18px}
 .picture{aspect-ratio:1;height:auto}
 .info p{font-size:14px}
 figcaption{padding-inline:3px}
 figure p{font-size:15px;padding-inline:3px}
}
@media(max-width:610px){
 header{gap:6px;font-size:12px}
 .brand{font-size:22px;gap:4px}
 .brand svg{height:27px}
 #refresh{font-size:12px;padding:0 3px}
 .heading{margin-top:14px}
 .info{flex-direction:column;align-items:stretch;gap:10px;margin-bottom:10px}
 .switch button{flex:1;min-height:38px;padding:0 5px}
 .pair{gap:6px}
 figure{padding:4px;border-radius:14px}
 .picture{border-radius:10px}
 .picture:after{right:4px;top:4px;width:22px;line-height:22px;font-size:14px}
 figcaption{font-size:13px;padding:9px 4px 5px;flex-wrap:wrap;gap:5px}
 figcaption span{font-size:11px;padding:4px}
 figure p{font-size:14px;line-height:1.38;padding:0 4px 7px}
 .caption{display:block;padding:10px 12px;margin-top:10px;font-size:14px}
 .help{display:none}
}
</style>
</head>
<body>
<header>
 <div class="brand">
  <svg aria-hidden="true" viewBox="0 0 36 36"><circle cx="18" cy="18" r="18" fill="#d2fa48"/><path d="M13 11v4m10-4v4M9 21q9 14 18 0" fill="none" stroke="#191a1c" stroke-width="3" stroke-linecap="round"/></svg>memdex
 </div>
 <span id="status" role="status"></span>
 <button type="button" id="refresh">Обновить ↻</button>
</header>
<main>
 <div id="empty" hidden><h1>Пары ещё готовятся</h1><p>Обновите страницу через минуту.</p></div>
 <div id="comparison" hidden>
  <div class="heading">
   <h1 id="topic" aria-live="polite"></h1>
   <nav aria-label="Темы">
    <button id="prev" aria-label="Предыдущая тема" title="Предыдущая тема (←)">←</button>
    <select id="jump" aria-label="Выбрать тему"></select>
    <button id="next" aria-label="Следующая тема" title="Следующая тема (→)">→</button>
   </nav>
  </div>
  <div class="info">
   <p>Меняли только язык описания сцены. Стиль, подпись и начальный шум FLUX одинаковы.</p>
   <div class="switch" role="group" aria-label="Вид изображений">
    <button id="background" aria-pressed="true">Только фон</button>
    <button id="meme" aria-pressed="false">С подписью</button>
   </div>
  </div>
  <div class="pair">
   <figure>
    <button class="picture" id="ruImage" aria-label="Увеличить изображение по русскому описанию" aria-haspopup="dialog"></button>
    <figcaption><span>RU</span>Русский</figcaption>
    <p id="ru"></p>
   </figure>
   <figure>
    <button class="picture" id="enImage" aria-label="Увеличить изображение по английскому описанию" aria-haspopup="dialog"></button>
    <figcaption id="english"><span>EN</span>Английский</figcaption>
    <p id="en" lang="en"></p>
   </figure>
  </div>
  <div class="caption"><strong>Общая подпись</strong><p id="caption"></p></div>
  <p class="help">Листайте темы клавишами ← и →. Нажмите на картинку, чтобы увеличить.</p>
 </div>
 <noscript>Для просмотра включите JavaScript в браузере.</noscript>
</main>
<dialog id="zoom" aria-label="Увеличенное изображение"><img alt=""><button aria-label="Закрыть" autofocus>×</button></dialog>
<script type="application/json" id="pairs" nonce="@nonce@">@pairs@</script>
<script nonce="@nonce@">
'use strict'
const pairs = JSON.parse(document.getElementById('pairs').textContent)
const by = id => document.getElementById(id)
const jump = by('jump'), zoom = by('zoom')
let index = Math.max(0, pairs.findIndex(pair => pair.id === location.hash.slice(1)))
let background = true

function show() {
 const pair = pairs[index]
 by('topic').textContent = pair.topic
 by('caption').textContent = pair.caption || 'Без подписи'
 jump.value = pair.id
 by('background').setAttribute('aria-pressed', String(background))
 by('meme').setAttribute('aria-pressed', String(!background))
 for (const language of ['ru','en']) {
  by(language).textContent = pair[language]
  const button = by(language + 'Image')
  const image = new Image()
  image.alt = (language === 'ru' ? 'RU · ' : 'EN · ') + pair.topic
  button.disabled = true
  image.onload = () => { if (image.parentElement === button) button.disabled = false }
  image.onerror = () => { if (image.parentElement === button) button.textContent = 'Обновите страницу' }
  image.src = '/images/' + pair.id + '-' + language + (background ? '-bg' : '') + '.png'
  button.replaceChildren(image)
  button.onclick = () => {
   const larger = zoom.querySelector('img')
   larger.alt = image.alt
   larger.src = image.src
   zoom.showModal()
  }
 }
 history.replaceState(null,'','#' + pair.id)
}
function move(step) {
 index = (index + step + pairs.length) % pairs.length
 show()
}
by('status').textContent = 'Готово ' + pairs.length + ' из 20'
by('refresh').onclick = () => location.reload()
by('empty').hidden = pairs.length > 0
by('comparison').hidden = !pairs.length
if (pairs.length) {
 for (const pair of pairs) jump.add(new Option(pair.id + ' · ' + pair.topic,pair.id))
 by('prev').disabled = by('next').disabled = jump.disabled = pairs.length < 2
 jump.onchange = () => { index = jump.selectedIndex; show() }
 by('prev').onclick = () => move(-1)
 by('next').onclick = () => move(1)
 by('background').onclick = () => { background = true; show() }
 by('meme').onclick = () => { background = false; show() }
 zoom.onclick = () => zoom.close()
 zoom.onclose = () => zoom.querySelector('img').removeAttribute('src')
 document.addEventListener('keydown', event => {
  if (zoom.open || event.target === jump || event.ctrlKey || event.metaKey || event.altKey || pairs.length < 2) return
  if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
   event.preventDefault()
   move(event.key === 'ArrowLeft' ? -1 : 1)
  }
 })
 show()
}
</script>
</body>
</html>
"""


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8745, access_log=False)

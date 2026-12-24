// No screenshot, encoded search, or second search request. The application owns
// the grid for the entire trip, including the last frames and the skip path.
const link = document.createElement('link')
link.rel = 'stylesheet'
link.href = new URL('./preview.css', import.meta.url).href
document.head.append(link)
const seenKey = 'memdex:express:seen'
const repeat = document.createElement('div')
repeat.id = 'mdx-replay'
repeat.innerHTML = `<label><input type="checkbox" autocomplete="off">
  <span>Повторить анимацию при следующем поиске</span></label>
  <button type="button" hidden>Смотреть сейчас</button>`
const checkbox = repeat.querySelector('input')
const replay = repeat.querySelector('button')
let seen = false
try {
  seen = sessionStorage.getItem(seenKey) === '1'
} catch {}
let scenes,
  muted = false
function preload() {
  scenes ||= import('./film.js').catch(() => null)
  return scenes
}
if (!seen) preload()
export function enableReplay(current) {
  function sync() {
    replay.hidden = !checkbox.checked || !current()
  }
  checkbox.onchange = () => {
    if (checkbox.checked) preload()
    sync()
  }
  window.addEventListener('memdex:exposure', sync)
  window.addEventListener('memdex:results-change', () => {
    replay.hidden = true
  })
  replay.onclick = () => {
    const result = current()
    if (!result || document.getElementById('mdx-trip')) return
    const { info, detail, rows } = result
    start(
      detail.query,
      info,
      () => {},
      () => rows,
      detail
    )
  }
}

const narrow = matchMedia('(max-width: 680px)')
function placeCheckbox() {
  if (!seen) return
  // Keep the control in view when the phone scrolls to the delivered cards.
  if (narrow.matches && document.body.classList.contains('results')) {
    document.querySelector('main section').before(repeat)
  } else {
    document.querySelector('.search-box form').after(repeat)
  }
  if (!history.state?.expressPreview) {
    history.replaceState({ ...history.state, expressPreview: true }, '')
  }
}
function viewed() {
  if (seen) return
  seen = true
  try {
    sessionStorage.setItem(seenKey, '1')
  } catch {}
  placeCheckbox()
}
window.addEventListener('memdex:results-change', () => queueMicrotask(placeCheckbox))
narrow.addEventListener('change', placeCheckbox)
placeCheckbox()
export function wantsPlayback() {
  return seen ? checkbox.checked : document.body.classList.contains('home')
}
const END = 22.45
const smooth = (n, a, b) => {
  const t = Math.max(0, Math.min(1, (n - a) / (b - a)))
  return t * t * (3 - 2 * t)
}

function controls(layer, audio, stop) {
  layer.innerHTML = `<canvas aria-hidden="true"></canvas>
 <div class="waiting" role="status"></div>
 <div class="controls">
 <button type="button" aria-label="Выключить звук">
  <svg viewBox="0 0 24 24" aria-hidden="true">
   <path d="M3 9h4l5-4v14l-5-4H3Z"/>
   <path class="volume" d="M16 9q3 3 0 6m3-9q6 6 0 12"/>
   <path class="silent" d="M16 9l6 6m0-6-6 6"/>
  </svg>
 </button>
 <button type="button">Пропустить <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 5l11 7L5 19ZM19 5v14"/></svg></button>
 </div>`
  const [sound, skip] = layer.querySelectorAll('button')
  const sync = () => {
    sound.classList.toggle('muted', audio.muted)
    sound.setAttribute('aria-label', audio.muted ? 'Включить звук' : 'Выключить звук')
  }
  sound.onclick = () => {
    muted = audio.muted = !audio.muted
    sync()
  }
  audio.muted = muted
  sync()
  skip.onclick = stop
  audio.volume = 0.48
  audio.play().catch(() => {
    sound.hidden = true
  })
  return layer.querySelector('canvas')
}

// These are the exact nodes built by renderPage(), including the current
// responsive image variant, actions, badges, and the site's real event handlers.
function delivery(grid, tiles, portrait) {
  if (innerWidth <= 1080) {
    // Move only as far as needed for the next row, behind the closed parcel.
    const nav = document.querySelector('header .links')
    const lowerEdge =
      nav && getComputedStyle(nav).position === 'fixed' ? nav.getBoundingClientRect().top : innerHeight
    const bottom = Math.max(...tiles.slice(0, 4).map((tile) => tile.getBoundingClientRect().bottom))
    const heading = document.querySelector('main .toolbar').getBoundingClientRect().top
    const photos = Math.max(
      ...tiles.slice(0, 4).map((tile) => tile.querySelector('.card').getBoundingClientRect().bottom)
    )
    const maxShift = Math.max(
      heading - 14,
      Math.min(repeat.getBoundingClientRect().top - 6, photos - lowerEdge + 8)
    )
    const shift = Math.max(0, Math.min(maxShift, bottom - lowerEdge + 16))
    if (shift) window.scrollBy({ top: Math.ceil(shift), behavior: 'instant' })
  }
  const cards = tiles.slice(0, 4).map((tile) => {
    const box = tile.getBoundingClientRect()
    tile.classList.add('mdx-flight')
    const extra = box.height - tile.querySelector('.card').getBoundingClientRect().height
    return { tile, x: box.x + box.width / 2, y: box.y + box.height / 2, w: box.width, h: box.height, extra }
  })
  return (t) => {
    const vw = innerWidth,
      vh = innerHeight,
      unit = Math.min(vw / 1920, vh / 1080)
    grid.style.setProperty('--other', smooth(t, 21.87, 22.36))
    cards.forEach(({ tile, x, y, w, h, extra }, i) => {
      const age = (t - 20.82 - i * 0.076) / (0.98 + i * 0.052)
      const p = Math.min(1, Math.max(0, age))
      const spread = 1 - (1 - Math.min(1, p / 0.64)) ** 3
      const settle = smooth(p, 0.42, 1)
      const shoulder = Math.sin(p * Math.PI)
      const side = i % 2 ? 1 : -1
      const fan = (i - 1.5) * 54 * unit
      const dx = portrait
        ? (vw / 2 - x) * (1 - settle) + side * vw * 0.212 * spread * (1 - settle)
        : (vw / 2 - x) * (1 - spread) + fan * shoulder
      const lift = Math.min(204 * unit, Math.max(0, vh / 2 - h * 0.48 - 60 * unit))
      const reveal = smooth(p, 0.61, 0.96)
      const mouth = vh * 0.58 - (vw * 204) / 1080
      const dy = portrait
        ? (mouth - y - vh * (i < 2 ? 0.225 : -0.012) * spread) * (1 - settle) - vh * 0.018 * shoulder
        : (vh / 2 - 62 * unit - y) * (1 - settle) - lift * shoulder
      const tilt =
        (portrait ? side * 0.135 : (i - 1.5) * 0.19) * (1 - settle) - 0.1 * Math.sin(p * Math.PI * 2) * (1 - p)
      const fit = portrait
        ? Math.min(1, (vw * 0.358) / w, (vh * 0.198) / (h - extra))
        : Math.min(1.05, (vw * 0.235) / w, (vh * 0.63) / h)
      const scale = (0.06 + spread * (fit - 0.06)) * (1 - settle) + settle + 0.035 * Math.sin(p * 3 * Math.PI)
      const offset = (1 - reveal) * extra * (portrait ? scale / 2 : 0.45)
      tile.style.opacity = smooth(p, 0, 0.12)
      tile.style.transform =
        p === 1 ? 'none' : `translate3d(${dx}px,${dy + offset}px,0) rotate(${tilt}rad) scale(${scale})`
      tile.style.setProperty('--extra', reveal)
      tile.style.clipPath = reveal === 1 ? '' : `inset(-7px -7px ${(1 - reveal) * extra - 7}px -7px round 21px)`
      tile.style.boxShadow =
        p < 0.97
          ? `0 0 0 ${7 * (1 - settle)}px ${i % 2 ? '#d1ff42' : '#b9a0ff'},0 18px 42px rgba(0,0,0,${0.42 * (1 - settle)})`
          : ''
    })
  }
}

// Prefer the same decoded DOM pictures. Only rows outside the current page
// need separate thumbnails, using URLs supplied by the same search response.
async function pictures(rows, tiles) {
  const pending = rows.slice(0, 20).map(async (row, i) => {
    let image = tiles[i]?.querySelector('.card img')
    if (!image) {
      image = new Image()
      image.src = row.thumbnail || row.image
    } else {
      image.loading = 'eager'
    }
    try {
      await image.decode()
    } catch {
      return null
    }
    return image.naturalWidth > 0 ? image : null
  })
  const images = await Promise.all(pending)
  const firstMissing = images.indexOf(null)
  return firstMissing === -1 ? images : images.slice(0, firstMissing)
}

export function start(query, info, navigate, getRows, currentResults = null) {
  const root = document.documentElement
  const form = document.querySelector('form[role=search]')
  const grid = document.querySelector('main section')
  if (
    !link.sheet ||
    !form ||
    !grid ||
    !window.WebGL2RenderingContext ||
    matchMedia('(prefers-reduced-motion: reduce)').matches
  )
    return navigate()

  const box = (currentResults ? repeat : form).getBoundingClientRect()
  checkbox.checked = false
  replay.hidden = true
  const layer = document.createElement('div')
  layer.id = 'mdx-trip'
  layer.setAttribute('role', 'region')
  layer.setAttribute('aria-label', 'Как Memdex ищет мемы')
  const session = new AbortController()
  const { signal } = session
  const audio = new Audio(new URL('./express.m4a', import.meta.url))
  const canvas = controls(layer, audio, skip)
  let renderWidth = innerWidth
  function sizeCanvas() {
    renderWidth = innerWidth
    const portrait = innerWidth <= innerHeight
    layer.classList.toggle('portrait', portrait)
    if (portrait) {
      // Budget approximately one megapixel even on high-density devices.
      const factor = Math.min(
        1560 / innerHeight,
        Math.sqrt(1100000 / (innerWidth * innerHeight)),
        Math.max(600 / innerWidth, devicePixelRatio)
      )
      canvas.width = Math.round(innerWidth * factor)
      canvas.height = Math.round(innerHeight * factor)
    } else {
      canvas.width = Math.max(640, Math.min(1440, Math.ceil((innerWidth * devicePixelRatio) / 16) * 16))
      canvas.height = (canvas.width * 9) / 16
    }
  }
  sizeCanvas()
  const label = layer.querySelector('.waiting')
  const oldInert = Array.from(document.querySelectorAll('body > main,body > header')).filter((node) => !node.inert)
  let film,
    frame,
    transition,
    results,
    tiles,
    land,
    resizeTimer,
    deadline,
    didNavigate = false
  let started,
    held,
    ready = false,
    scanReady = false
  function skip() {
    viewed()
    stop()
  }
  function stop() {
    if (signal.aborted) return
    session.abort()
    transition?.skipTransition()
    clearTimeout(deadline)
    clearTimeout(resizeTimer)
    cancelAnimationFrame(frame)
    audio.pause()
    layer.remove()
    root.classList.remove('mdx-running', 'mdx-arriving')
    root.style.removeProperty('--mdx-x')
    root.style.removeProperty('--mdx-y')
    grid.style.removeProperty('--other')
    for (const tile of tiles || []) {
      if (!tile.classList.contains('mdx-flight')) continue
      tile.classList.remove('mdx-flight')
      for (const prop of ['transform', 'opacity', 'box-shadow', 'clip-path', '--extra'])
        tile.style.removeProperty(prop)
    }
    for (const el of oldInert) el.inert = false
    film?.dispose()
    film = null
  }
  function animate(now) {
    if (signal.aborted) return
    try {
      const elapsed = (now - started) / 1000
      // Stop at the dock if either the API or a thumbnail is slow. The normal
      // search keeps running even when the preview is skipped or times out.
      const waiting = (!ready && elapsed >= 3.34) || (!scanReady && elapsed >= 8.38)
      if (waiting && !held) {
        held = now
        audio.pause()
        label.textContent = 'Ищем мемы…'
      }
      if (!waiting && held) {
        started += now - held
        held = 0
        label.textContent = ''
        audio.play().catch(() => {})
      }
      const t = ((held || now) - started) / 1000
      if (t >= END) return skip()
      if (!held) {
        film.draw(t)
        if (t >= 20.2) {
          if (!land) {
            // Let the page recover its real scrollbar width before reading tile positions.
            viewed()
            root.classList.add('mdx-arriving')
            land = delivery(grid, tiles, canvas.width <= canvas.height)
          }
          layer.style.setProperty('--curtain', 1 - smooth(t, 20.82, 21.93))
          land(t)
        }
      }
      frame = requestAnimationFrame(animate)
    } catch (error) {
      console.warn('Memdex Express', error)
      stop()
    }
  }
  function populate() {
    if (!film || !results || signal.aborted || scanReady) return
    film.setResults(results.images, results.meta)
    scanReady = true
  }
  async function receive({ detail }) {
    if (detail.query !== query || detail.offset || detail.error || detail.items.length < 4) return stop()
    tiles = [...grid.querySelectorAll('.tile')]
    const rows = getRows()
    try {
      const images = await pictures(rows, tiles)
      if (signal.aborted) return
      if (images.length < 4) return stop()
      results = {
        images,
        meta: {
          count: info.count,
          total: rows.length,
          chopper:
            info.fusion_reranker === 'chopper' &&
            info.fusion &&
            !detail.fallback &&
            detail.kind === 'normal' &&
            detail.mode === 'auto' &&
            rows.length >= info.fusion_depth
        }
      }
      populate()
    } catch {
      stop()
    }
  }
  async function run(resize = false) {
    const module = await preload()
    if (!module || signal.aborted) return stop()
    if (resize) {
      if (!film || land) return
      film.dispose()
      ready = scanReady = false
    }
    sizeCanvas()
    film = module.createFilm(canvas, query)
    const current = film
    current.ready
      .then(() => {
        if (film === current) ready = true
      })
      .catch(() => {
        if (film === current) stop()
      })
    populate()
    if (resize) return
    started = performance.now()
    if (audio.currentTime > 0.18) audio.currentTime = 0
    animate(started)
  }
  function commit() {
    if (didNavigate) return
    didNavigate = true
    if (!signal.aborted) {
      for (const node of oldInert) node.inert = true
      document.body.append(layer)
      if (currentResults) receive({ detail: currentResults })
      else window.addEventListener('memdex:exposure', receive, { signal, once: true })
    }
    navigate()
    if (signal.aborted) return
    window.addEventListener('memdex:results-change', stop, { once: true, signal })
    layer.addEventListener('wheel', (e) => e.preventDefault(), { passive: false, signal })
    window.addEventListener('pagehide', stop, { once: true, signal })
    window.addEventListener(
      'keydown',
      (e) => {
        if (e.key === 'Escape') {
          e.preventDefault()
          e.stopImmediatePropagation()
          skip()
        }
      },
      { capture: true, signal }
    )
    window.addEventListener(
      'resize',
      () => {
        clearTimeout(resizeTimer)
        const vertical = innerWidth <= innerHeight
        const portrait = canvas.width <= canvas.height
        const aspectShift = Math.abs(innerWidth / innerHeight - canvas.width / canvas.height)
        if (land) {
          if (vertical !== portrait || innerWidth !== renderWidth) stop()
          return
        }
        // Ignore small visual viewport changes while the keyboard retracts.
        if (portrait !== vertical || (vertical && aspectShift > 0.06)) {
          resizeTimer = setTimeout(() => run(true).catch(stop), 120)
        }
      },
      { signal }
    )
    document.addEventListener(
      'visibilitychange',
      () => {
        if (document.hidden) stop()
      },
      { signal }
    )
    run().catch(stop)
  }
  deadline = setTimeout(stop, 33000)
  root.style.setProperty('--mdx-x', box.x + box.width / 2 + 'px')
  root.style.setProperty('--mdx-y', box.y + box.height / 2 + 'px')
  root.classList.add('mdx-running')
  if (!document.startViewTransition) return commit()
  try {
    transition = document.startViewTransition(commit)
    transition.ready.catch(() => {})
    transition.finished.catch(() => {
      stop()
      commit()
    })
  } catch {
    commit()
  }
}

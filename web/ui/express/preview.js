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
const wide = matchMedia('(min-width: 1081px) and (orientation: landscape) and (pointer: fine)')
let scenes,
  muted = false
function preload() {
  scenes ||= import('./film.js').catch(() => null)
  return scenes
}
if (!seen) preload()
if (wide.matches) import('./ui.js').then(({ install }) => install(wide)).catch(() => {})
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
  checkbox.disabled = !document.querySelector('input[name=mode][value=meaning]:checked')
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

const smooth = (n, a, b) => {
  const t = Math.max(0, Math.min(1, (n - a) / (b - a)))
  return t * t * (3 - 2 * t)
}

function controls(layer, audio, stop, pc) {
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
  if (!pc)
    audio.play().catch(() => {
      sound.hidden = true
    })
  return layer.querySelector('canvas')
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

  const pc = wide.matches
  const END = 24.8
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
  const canvas = controls(layer, audio, skip, pc)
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
    land?.dispose?.()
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
        // Ease out the small residual device latency without a jump in the
        // animation. The search and the film still work with audio blocked.
        if (t > 0.45 && t < 3.3 && !audio.paused && !audio.seeking && audio.currentTime > 0) {
          const drift = t - audio.currentTime
          if (Math.abs(drift) > 0.012) started += Math.max(-4, Math.min(4, drift * 1000))
        }
        if (t >= 21.05) {
          if (!land) {
            // Let the page recover its real scrollbar width before reading tile positions.
            viewed()
            root.classList.add('mdx-arriving')
            land = film.delivery(grid, tiles, repeat)
          }
          layer.style.setProperty('--curtain', 1 - smooth(t, 22.68, 23.64))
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
    if (pc) {
      // The audio device can start several frames after the first draw.
      // Seek once it is actually playing, never delay the picture on audio.
      audio
        .play()
        .then(() => {
          if (signal.aborted || held) return
          const elapsed = (performance.now() - started) / 1000
          if (Math.abs(elapsed - audio.currentTime) > 0.045) audio.currentTime = elapsed
        })
        .catch(() => {
          if (!signal.aborted) layer.querySelector('button').hidden = true
        })
    } else if (audio.currentTime > 0.18) audio.currentTime = 0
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
          if (pc || vertical !== portrait || innerWidth !== renderWidth) stop()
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

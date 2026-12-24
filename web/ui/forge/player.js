import { createFilm, createReveal } from './film.js'

const byId = (id) => document.getElementById(id)
const reduced = matchMedia('(prefers-reduced-motion: reduce)')

function soundtrack(file) {
  const track = new Audio(new URL(file + '.m4a', import.meta.url))
  track.volume = 0.47
  return track
}

function size(canvas) {
  const ratio = Math.min(
    devicePixelRatio,
    1920 / Math.max(innerWidth, innerHeight),
    Math.sqrt(1650000 / (innerWidth * innerHeight))
  )
  canvas.width = Math.round(innerWidth * ratio)
  canvas.height = Math.round(innerHeight * ratio)
}

function decode(img, timeout) {
  return new Promise((resolve) => {
    const timer = setTimeout(() => resolve(null), timeout)
    img
      .decode()
      .then(
        () => resolve(img.naturalWidth ? img : null),
        () => resolve(null)
      )
      .finally(() => clearTimeout(timer))
  })
}

export function start({ job, scene, caption, origin, onEnd, onShow }) {
  if (reduced.matches || document.hidden || !job || !['queued', 'running', 'done'].includes(job.state)) return null
  const runner = byId('runner')
  const result = byId('result').querySelector('img')
  const layer = document.createElement('div')
  layer.id = 'forge'
  layer.role = 'dialog'
  layer.ariaModal = 'true'
  layer.ariaLabel = 'Последний пиксель. Как работает FLUX'
  layer.innerHTML = `<canvas aria-hidden="true"></canvas>
 <div class="forge-bar">
  <span role="status"></span>
  <button type="button" class="forge-volume" aria-label="Выключить звук" aria-pressed="true">
   <svg aria-hidden="true" viewBox="0 0 24 24"><path d="M3 9h4l5-4v14l-5-4H3Z"/><path class="waves" d="M16 9q3 3 0 6m3-9q6 6 0 12"/><path class="mute" d="m16 9 6 6m0-6-6 6"/></svg>
  </button>
  <button type="button" class="forge-skip">Пропустить</button>
 </div>`
  const canvas = layer.querySelector('canvas'),
    bar = layer.querySelector('.forge-bar')
  const volume = layer.querySelector('.forge-volume'),
    skip = layer.querySelector('.forge-skip')
  const status = bar.querySelector('span')
  const controller = new AbortController()
  const events = { signal: controller.signal }
  const content = [...document.querySelectorAll('body>main,body>header')].filter((el) => !el.inert)
  const open = soundtrack('open'),
    finish = soundtrack('finish')
  let current = open,
    phase = 'loading',
    film,
    frame,
    startTime,
    aspect,
    muted = false,
    last = 0
  const setMute = (value) => {
    muted = value
    volume.setAttribute('aria-pressed', String(!muted))
    volume.ariaLabel = muted ? 'Включить звук' : 'Выключить звук'
    open.muted = finish.muted = muted
  }
  function play() {
    if (!muted)
      current.play().catch(() => {
        if (!current.paused || !layer.isConnected) return
        setMute(true)
      })
  }
  volume.onclick = () => {
    setMute(!muted)
    if (!muted && current.paused) {
      current.currentTime = last
      play()
    }
  }
  function show() {
    if (layer.isConnected) return
    // Preserve the page width without reserving space beside the fixed film.
    const root = document.documentElement
    root.style.setProperty('--forge-gutter', Math.max(0, innerWidth - root.clientWidth) + 'px')
    document.body.append(layer)
    content.forEach((el) => (el.inert = true))
    root.classList.add('forge-open')
    skip.focus({ preventScroll: true })
  }
  function hide() {
    if (!layer.isConnected) return
    layer.remove()
    content.forEach((el) => (el.inert = false))
    document.documentElement.classList.remove('forge-open')
    document.documentElement.style.removeProperty('--forge-gutter')
  }
  function stopDrawing() {
    cancelAnimationFrame(frame)
    current.pause()
    film?.dispose()
    film = null
  }
  function end(focus = true) {
    if (controller.signal.aborted) return
    controller.abort()
    stopDrawing()
    hide()
    delete runner.dataset.pixel
    delete runner.dataset.entering
    onEnd(focus)
  }
  skip.onclick = () => end()
  document.addEventListener(
    'keydown',
    (e) => {
      if (!layer.isConnected) return
      if (e.key === 'Escape') {
        e.preventDefault()
        end()
      } else if (e.key === 'Tab') {
        if (e.shiftKey && document.activeElement === volume) {
          e.preventDefault()
          skip.focus()
        } else if (!e.shiftKey && document.activeElement === skip) {
          e.preventDefault()
          volume.focus()
        }
      }
    },
    events
  )
  // Never obstruct the underlying status view or keep playing in a hidden tab.
  document.addEventListener(
    'visibilitychange',
    () => {
      if (document.hidden) end(false)
    },
    events
  )
  window.addEventListener('pagehide', () => end(false), events)
  reduced.addEventListener('change', () => end(), events)
  window.addEventListener(
    'resize',
    () => {
      if (layer.isConnected && Math.abs(Math.log(innerWidth / innerHeight / aspect)) > 0.28) end()
    },
    events
  )

  function animate(draw, seconds, finished) {
    last = 0
    startTime = performance.now()
    play()
    function tick(now) {
      try {
        last = Math.max(0, (now - startTime) * 0.001)
        if (last >= seconds) {
          finished()
          return
        }
        draw(last)
        frame = requestAnimationFrame(tick)
      } catch {
        end()
      }
    }
    tick(startTime)
  }
  function intoGame() {
    stopDrawing()
    delete runner.dataset.entering
    hide()
    phase = 'game'
    byId('runner-play').focus({ preventScroll: true })
  }
  function intro() {
    if (phase !== 'loading' || controller.signal.aborted) return
    try {
      size(canvas)
      aspect = innerWidth / innerHeight
      film = createFilm(canvas, scene)
      film.draw(0)
      phase = 'intro'
      show()
      onShow()
      const cx = origin.left + origin.width / 2,
        cy = origin.top + origin.height / 2
      if (layer.animate && cy > 0 && cy < innerHeight) {
        layer.animate(
          [
            { clipPath: 'circle(16px at ' + cx + 'px ' + cy + 'px)' },
            { clipPath: 'circle(150vmax at ' + cx + 'px ' + cy + 'px)' }
          ],
          { duration: 680, easing: 'cubic-bezier(.42,0,.23,1)' }
        )
      }
      let aligned = false
      animate(
        (t) => {
          if (t > 1 && !aligned) {
            aligned = true
            delete runner.dataset.entering
            byId('waiting').scrollIntoView({ block: 'center', behavior: 'instant' })
          }
          bar.style.opacity = String(Math.max(0, Math.min(1, (19.5 - t) * 3)))
          film.draw(t)
        },
        20,
        intoGame
      )
    } catch {
      end()
    }
  }
  async function finale() {
    const skippedIntro = phase === 'loading'
    stopDrawing()
    phase = 'decoding'
    bar.style.opacity = '1'
    skip.textContent = 'К мему'
    aspect = innerWidth / innerHeight
    if (!layer.isConnected) {
      layer.classList.add('forge-loading')
      show()
    }
    layer.getAnimations().forEach((animation) => animation.cancel())
    const clean = new Image()
    if (caption) clean.src = byId('save-background').href
    const [image, bg] = await Promise.all([decode(result, 4500), caption ? decode(clean, 1300) : null])
    if (controller.signal.aborted) return
    if (!image || result.hidden || !result.isConnected) return end()
    phase = 'reveal'
    if (skippedIntro) onShow()
    byId('result').scrollIntoView({ block: 'center', behavior: 'instant' })
    size(canvas)
    layer.classList.remove('forge-loading')
    const reveal = createReveal(canvas, result, bg)
    current = finish
    animate(
      (t) => {
        bar.style.opacity = String(Math.max(0, Math.min(1, (3.3 - t) * 3)))
        reveal(t)
      },
      4,
      end
    )
  }
  function update(latest, view) {
    if (controller.signal.aborted) return
    if (latest?.id !== job.id || (view !== 'waiting' && view !== 'result')) return end(false)
    if (latest.state === 'done' && view === 'result') {
      if (phase === 'decoding' || phase === 'reveal') return
      status.textContent = 'Мем готов'
      finale().catch(() => end())
    } else if (view === 'waiting' && ['queued', 'running'].includes(latest.state)) {
      status.textContent =
        latest.state === 'queued'
          ? 'В очереди · ' + (latest.ahead ?? 0) + ' впереди'
          : latest.waiting
            ? 'Ждём GPU'
            : 'Рисуем мем'
    } else end(false)
  }
  runner.dataset.pixel = '1'
  runner.dataset.entering = '1'
  frame = requestAnimationFrame(intro)
  return { update, end }
}

// Enhance the catalogue independently of search, recommendations and the film.
;(() => {
  const body = document.body
  const status = document.getElementById('status')
  const notice = document.getElementById('query-notice')
  const footer = document.querySelector('main > footer')
  if (!status || !footer || !notice || document.documentElement.hasAttribute('data-sirius')) return

  // Keep the description on the input. The original, visible notices are also
  // the fallback in browsers without native light dismissal and focus handling.
  if ('showPopover' in HTMLElement.prototype) {
    const about = document.createElement('button')
    about.className = 'catalogue-about'
    about.type = 'button'
    about.title = 'О поиске и коллекции'
    about.setAttribute('aria-labelledby', 'status catalogue-title')
    about.innerHTML = '<svg aria-hidden="true" viewBox="0 0 20 20"><circle cx="10" cy="10" r="8"/><path d="M10 9v5M10 6v.2"/></svg>'
    const panel = document.createElement('div')
    panel.id = 'catalogue-info'
    panel.popover = 'auto'
    panel.innerHTML = '<strong id="catalogue-title">О поиске и коллекции</strong><p></p><p></p><div></div>'
    about.popoverTargetElement = panel
    status.before(about)
    about.prepend(status)
    body.append(panel)
    panel.addEventListener('beforetoggle', event => {
      if (event.newState !== 'open') return
      const [privacy, filter] = panel.querySelectorAll('p')
      privacy.textContent = notice.textContent
      filter.textContent = footer.querySelector('span')?.textContent || ''
      const links = [...footer.querySelectorAll('a:not([hidden])')].map(link => {
        const copy = link.cloneNode(true)
        copy.removeAttribute('id')
        return copy
      })
      panel.lastElementChild.replaceChildren(...links)
      const bottom = about.getBoundingClientRect().bottom
      panel.style.top = Math.max(12, Math.min(bottom + 6, innerHeight * 0.32)) + 'px'
    })
    window.addEventListener('memdex:results-change', () => {
      if (panel.matches(':popover-open')) panel.hidePopover()
    })
  }

  const grid = document.querySelector('main > section')
  const hero = document.querySelector('.hero')
  const query = document.getElementById('query')
  if (!grid || !hero || !query) return

  // Keep the first row in view on phones. Reuse the site's filter controls
  // and handlers. The build without the personalised feed stays unchanged.
  const heading = document.getElementById('taste-head')
  const refresh = document.getElementById('taste-refresh')
  const filters = document.querySelector('.collection-bar > .filter-row')
  if (heading && refresh && filters && !document.getElementById('ordering')) {
    const toggle = document.createElement('button')
    toggle.type = 'button'
    toggle.id = 'feed-filter'
    toggle.title = 'Фильтры ленты'
    filters.id ||= 'feed-filter-row'
    toggle.setAttribute('aria-controls', filters.id)
    toggle.setAttribute('aria-label', toggle.title)
    toggle.setAttribute('aria-expanded', 'false')
    toggle.innerHTML = '<svg aria-hidden="true" viewBox="0 0 24 24"><path d="M3 7h3m6 0h9M3 17h9m6 0h3"/><circle cx="9" cy="7" r="3"/><circle cx="15" cy="17" r="3"/></svg>'
    refresh.before(toggle)
    heading.after(filters)
    toggle.onclick = () => {
      toggle.setAttribute('aria-expanded', String(toggle.getAttribute('aria-expanded') !== 'true'))
    }
  }

  const reduced = matchMedia('(prefers-reduced-motion: reduce)')
  const stage = document.createElement('div')
  stage.className = 'feed-stage'
  stage.setAttribute('aria-hidden', 'true')
  stage.innerHTML = '<div class="feed-roll"></div><div class="feed-roll"></div>'
  const [left, right] = stage.children
  const top = document.createElement('button')
  top.className = 'feed-up'
  top.type = 'button'
  top.title = 'Вернуться к поиску'
  top.setAttribute('aria-label', top.title)
  top.innerHTML = '<span></span><svg aria-hidden="true" viewBox="0 0 24 24"><path d="M12 20V4m-7 7 7-7 7 7"/></svg>'
  top.onclick = () => {
    query.focus({ preventScroll: true })
    window.scrollTo({ top: 0, behavior: reduced.matches ? 'instant' : 'smooth' })
  }
  body.prepend(stage)
  body.append(top)

  // Use native scrolling. The two rolls move by a fraction of the actual
  // distance, so adding rows at the end can't shift the drawing at the top.
  let active = false, period, frame = 0, last = 0, position = 0, depth = -1
  function draw(now) {
    frame = 0
    const target = Math.max(0, window.scrollY)
    if (reduced.matches || !active) {
      position = 0
    } else {
      const step = Math.min(64, last ? now - last : 16)
      position += (target - position) * (1 - Math.exp(-step / 78))
      if (Math.abs(position - target) < .35) position = target
      else frame = requestAnimationFrame(draw)
    }
    last = frame ? now : 0
    top.classList.toggle('ready', active && target > 520)
    const y = position
    left.style.transform = 'translate3d(0,' + -(y * .34 % period) + 'px,0)'
    right.style.transform = 'translate3d(0,' + -(y * .54 % period) + 'px,0) scaleX(-1)'
    top.firstElementChild.style.rotate = (-12 + 24 * Math.sin(y / 196)) + 'deg'
    const t = Math.min(1, y / 350)
    if (depth !== t) {
      depth = t
      hero.style.setProperty('--descent', t.toFixed(4))
      stage.style.opacity = String(.58 + t * .34)
    }
  }
  function schedule() {
    if (active && !frame) frame = requestAnimationFrame(draw)
  }
  function measure() {
    period = innerWidth <= 680 ? 680 : 1200
    stage.style.setProperty('--period', period + 'px')
    schedule()
  }
  function sync() {
    active = body.classList.contains('home') && !document.hidden &&
      !document.documentElement.classList.contains('mdx-running')
    cancelAnimationFrame(frame)
    position = Math.max(0, window.scrollY)
    draw(performance.now())
  }
  const route = new MutationObserver(sync)
  route.observe(body, { attributes: true, attributeFilter: ['class'] })
  route.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] })
  window.addEventListener('scroll', schedule, { passive: true })
  window.addEventListener('resize', measure)
  window.addEventListener('pageshow', sync)
  document.addEventListener('visibilitychange', sync)
  reduced.addEventListener('change', sync)
  measure()
  sync()

  // Never hide any cards while waiting for an observer. Search results and
  // the cinematic delivery have their own animations in express/ui.js.
  if (!window.IntersectionObserver || !Element.prototype.animate) return
  // The feed may rebuild its DOM on a mode change without changing the memes.
  const presented = new Set()
  const arrivals = new IntersectionObserver(entries => {
    let order = 0
    for (const entry of entries) {
      if (!entry.isIntersecting) continue
      const tile = entry.target
      arrivals.unobserve(tile)
      if (!active || reduced.matches || grid.inert || !tile.isConnected) continue
      const id = tile.querySelector('.mark')?.dataset.id
      if (id && presented.has(id)) continue
      if (id) presented.add(id)
      if (entry.boundingClientRect.top < innerHeight * .42) continue
      const lean = entry.boundingClientRect.left < innerWidth / 2 ? -1 : 1
      tile.animate([
        { transform: 'translateY(25px) rotate(' + 1.5 * lean + 'deg) scale(.97)', opacity: .48 },
        { transform: 'translateY(-2px) rotate(0) scale(1)', opacity: 1, offset: .78 },
        { transform: 'none', opacity: 1 }
      ], { duration: 450, delay: Math.min(order++, 3) * 34, fill: 'backwards', easing: 'cubic-bezier(.2,.7,.25,1)' })
    }
  })
  const additions = new MutationObserver(records => {
    for (const change of records) {
      for (const tile of change.removedNodes) {
        if (tile.nodeType === 1) arrivals.unobserve(tile)
      }
      if (!body.classList.contains('home') || reduced.matches) continue
      for (const tile of change.addedNodes) {
        if (tile.classList?.contains('tile')) arrivals.observe(tile)
      }
    }
  })
  additions.observe(grid, { childList: true })

  window.addEventListener('memdex:saved', ({ detail }) => {
    if (!active || reduced.matches || !detail?.id || detail.stale || document.querySelector('dialog[open]')) return
    const mark = grid.querySelector('.mark[data-id="' + CSS.escape(detail.id) + '"]')
    if (!mark) return
    const burst = document.createElement('span')
    burst.className = 'feed-burst'
    burst.setAttribute('aria-hidden', 'true')
    mark.append(burst)
    const flash = burst.animate([
      { transform: 'scale(.32) rotate(-14deg)', opacity: 0 },
      { transform: 'scale(.82)', opacity: 1, offset: .36 },
      { transform: 'scale(1.3) rotate(15deg)', opacity: 0 }
    ], { duration: 440, easing: 'ease-out' })
    flash.oncancel = flash.onfinish = () => burst.remove()
  })
})()

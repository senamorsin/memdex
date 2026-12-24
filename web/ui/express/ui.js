const { sin, cos, min, max, PI } = Math
const clamp = (x) => max(0, min(1, x))
function smooth(t, a, b) {
  const p = clamp((t - a) / (b - a))
  return p * p * (3 - 2 * p)
}
const mix = (a, b, t) => a + (b - a) * t

// Use a floating duplicate only for the travelling sticker. The pictures
// themselves are the very same clickable elements that stay on the page.
function sticker(unit, repeat) {
  const brand = document.querySelector('header .brand img')
  if (!brand) return
  // A phone's header usually scrolls above the fold during delivery. The
  // centre of the fixed Search icon is then the natural end of the trip.
  const targets = [brand, document.querySelector('#home-link svg'), repeat.querySelector('input')]
  const icon =
    targets.find((el) => {
      const rect = el?.getBoundingClientRect()
      return rect?.width && rect.top >= 0 && rect.bottom <= innerHeight
    }) || brand
  const target = icon.getBoundingClientRect()
  const down = target.top > innerHeight / 2
  const clone = brand.cloneNode()
  clone.setAttribute('aria-hidden', 'true')
  clone.style.cssText =
    'position:fixed;top:0;left:0;pointer-events:none;z-index:4002;width:160px;height:160px;opacity:0'
  document.body.append(clone)
  const original = icon.style.visibility
  icon.style.visibility = 'hidden'
  const x = target.left + target.width / 2,
    y = target.top + target.height / 2
  function draw(t) {
    if (t < 23.17) return
    const p = smooth(t, 23.48, 24.27),
      f = smooth(t, 23.17, 23.59)
    const hop = clamp((t - 24.27) / 0.41)
    const impact = sin(hop * PI * 3) * (1 - hop) ** 2
    const r =
      (mix(180 * unit * (0.16 + 0.84 * f + 0.24 * sin(PI * f)), target.width, p) + 32 * sin(PI * p) * unit) / 160
    const px = mix(innerWidth / 2, x, p) + (down ? -65 : 137) * unit * sin(PI * p)
    const py = mix(innerHeight / 2 + 70 * unit, y, p) - (down ? 58 : 232) * unit * sin(PI * p)
    const spin = 0.25 * (1 - f) - 2 * PI * p + 0.24 * impact
    clone.style.opacity = smooth(t, 23.17, 23.42) * (icon === brand ? 1 : 1 - smooth(t, 24.3, 24.58))
    if (icon !== brand) icon.style.visibility = t >= 24.42 ? original : 'hidden'
    clone.style.transform = `translate3d(${px - 80}px,${py - 80}px,0) rotate(${spin}rad) scale(${r * (1 - 0.19 * impact)},${r * (1 + 0.24 * impact)})`
  }
  draw.dispose = () => {
    icon.style.visibility = original
    clone.remove()
  }
  return draw
}
export function delivery(grid, tiles, repeat) {
  if (scrollY) window.scrollTo({ top: 0, behavior: 'instant' })
  if (innerWidth <= 1080) {
    // Move only as far as needed for the next row, behind the closed parcel.
    const nav = document.querySelector('header .links')
    const lowerEdge =
      nav && getComputedStyle(nav).position === 'fixed' ? nav.getBoundingClientRect().top : innerHeight
    const bottom = Math.max(...tiles.slice(0, 4).map((tile) => tile.getBoundingClientRect().bottom))
    const heading = document.querySelector('main .toolbar').getBoundingClientRect().top
    const shiftForCards = bottom - lowerEdge + 16
    // On short phones keep the replay control and both rows of pictures
    // together, without leaving a clipped filter field at the top.
    const shift =
      shiftForCards > heading - 14 && innerWidth <= 680
        ? Math.max(0, repeat.getBoundingClientRect().top - 6)
        : Math.max(0, Math.min(heading - 14, shiftForCards))
    if (shift) window.scrollBy({ top: Math.ceil(shift), behavior: 'instant' })
  }
  const portrait = innerWidth <= innerHeight
  const unit = portrait ? innerWidth / 1080 : min(innerWidth / 1920, innerHeight / 1080)
  const finish = sticker(unit, repeat)
  const cards = tiles.slice(0, 4).map((tile) => {
    const box = tile.getBoundingClientRect()
    const photo = tile.querySelector('.card').getBoundingClientRect()
    const fit = portrait
      ? min((0.381 * innerWidth) / box.width, (0.201 * innerHeight) / photo.height)
      : min((353 * unit) / box.width, (409 * unit) / photo.height)
    tile.classList.add('mdx-flight')
    return {
      tile,
      x: box.left + box.width / 2,
      y: box.top + box.height / 2,
      extra: box.height - photo.height,
      fit
    }
  })
  function fly(t) {
    grid.style.setProperty('--other', smooth(t, 23.28, 23.91))
    cards.forEach(({ tile, x, y, extra, fit }, i) => {
      const delay = 0.074 * i
      const age = t - 21.83 - delay
      const spread = clamp(age / 0.59)
      const mid = 1 - (1 - spread) ** 3
      const drop = smooth(age, 0.78, 1.51)
      const settle = clamp((age - 1.46) / 0.33)
      const spring = sin(settle * PI * 2.8) * (1 - settle) ** 2
      const reveal = smooth(age, 1.04, 1.47)
      const side = portrait ? (i % 2 ? 1 : -1) : i - 1.5
      const wave = sin(5 * t + 0.42 * side + (portrait && i > 1 ? PI : 0))
      const depth = 1 + (portrait ? 0.035 : 0.06) * wave + 0.064 * sin(spread * PI)
      const scale = mix(mix(0.07, fit * depth, mid), 1, drop)
      const px = innerWidth / 2 + unit * mid * (portrait ? side * 234 + wave * 11 : side * 357 + 29 * wave)
      const py = portrait
        ? mix(0.735 * innerHeight - 145 * unit, innerHeight * (i < 2 ? 0.245 : 0.475), mid) +
          unit * (9 * wave - 47 * sin(PI * spread))
        : innerHeight / 2 +
          unit * (mix(43, -192 + side * side * 34, mid) - 74 * sin(PI * spread) + 15 * cos(t * 6 + side))
      const dx = (px - x) * (1 - drop) + unit * side * 39 * sin(PI * drop)
      const dy = (py - y) * (1 - drop) + (1 - reveal) * extra * scale * 0.5 + unit * spring * 19
      const tilt = (side * (portrait ? 0.055 : 0.113) + 0.027 * wave + side * 0.16 * (1 - mid)) * (1 - drop)
      const turn = (side * (portrait ? 6 : 13) + 5 * wave) * (1 - drop)
      tile.style.opacity = smooth(age, 0, 0.105)
      tile.style.transform =
        settle === 1
          ? 'none'
          : `translate3d(${dx}px,${dy}px,0) perspective(1200px) rotate(${tilt}rad) rotateY(${turn}deg) rotateX(${-65 * (1 - mid)}deg) scale(${scale * (1 + 0.041 * spring)},${scale * (1 - 0.061 * spring)})`
      tile.style.setProperty('--extra', reveal)
      tile.style.clipPath = reveal === 1 ? '' : `inset(-6px -6px ${(1 - reveal) * extra - 6}px -6px round 22px)`
      tile.style.boxShadow =
        drop < 0.99
          ? `0 0 0 ${6 * (1 - drop)}px ${i % 2 ? '#d1ff42' : '#b9a0ff'}, 0 12px 32px rgba(0,0,0,${0.45 * (1 - drop)})`
          : ''
    })
    finish?.(t)
  }
  fly.dispose = () => finish?.dispose()
  return fly
}

// Subsequent searches get a short response without delaying the request or
// locking the grid. Skip pagination, restored history and the long sequence.
export function install(wide) {
  const root = document.documentElement
  const reduced = matchMedia('(prefers-reduced-motion: reduce)')
  const active = () => wide.matches && !reduced.matches && !root.classList.contains('mdx-running')
  function animate(el, transforms, duration, delay = 0) {
    if (!active()) return
    el?.animate(
      transforms.map((transform) => ({ transform })),
      { duration, delay, fill: 'backwards', easing: 'cubic-bezier(.2,.74,.33,1)' }
    )
  }
  const form = document.querySelector('form[role=search]')
  const brand = document.querySelector('header .brand img')
  const button = document.getElementById('submit')
  document.getElementById('query')?.addEventListener('focus', () => {
    animate(form, ['none', 'scale(1.012,.985)', 'scale(.998,1.012)', 'none'], 350)
    animate(brand, ['none', 'rotate(21deg)', 'rotate(-7deg)', 'none'], 460)
  })
  button?.addEventListener('pointerdown', () => {
    animate(button, ['none', 'scale(.91,.86)', 'scale(1.04,1.08)', 'none'], 280)
  })
  window.addEventListener('memdex:exposure', ({ detail }) => {
    if (
      !active() ||
      detail.error ||
      detail.offset ||
      !detail.query ||
      !['typed', 'example'].includes(detail.origin)
    )
      return
    document.querySelectorAll('section.matches>.tile:nth-child(-n+8)').forEach((tile, i) => {
      const side = (i % 4) - 1.5
      animate(
        tile,
        [
          `translate(${-side * 21}px,34px) rotate(${side * 2}deg) scale(.88)`,
          'translateY(-5px) scale(1.016)',
          'translateY(1px) scale(.998)',
          'none'
        ],
        470,
        i * 39
      )
    })
    animate(brand, ['none', 'rotate(-24deg) scale(1.17)', 'rotate(12deg)', 'none'], 520)
  })
}

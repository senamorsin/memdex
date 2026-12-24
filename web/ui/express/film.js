import { caption } from './captions.js'
import * as T from './three.module.js'
import { makeOrbit } from './orbit.js'
import { makeServer } from './server.js'
import { makeParcel } from './parcel.js'
import { makeScan } from './scan.js'

// Match the drawing surface to the camera. Portrait uses a fixed virtual
// width so typography and the box keep their scale across different phones.
export function createFilm(canvas, query) {
  const W = canvas.width,
    H = canvas.height,
    c = canvas.getContext('2d', { alpha: true })
  const portraitAspect = W <= H ? W / H : 0
  const width = portraitAspect ? 1080 : 1920
  const height = portraitAspect ? 1080 / portraitAspect : 1080
  const cx = width / 2,
    cy = height / 2
  const hero = [],
    str = Array.from(query)
  const seed = str.reduce((v, ch) => (v * 31 + ch.codePointAt(0)) % 100003, 431)
  const rad = Math.PI,
    TAU = rad * 2,
    { sin, cos, pow, sqrt, abs, max, min } = Math
  const sat = (n) => max(0, min(1, n)),
    lin = (t, a, b) => sat((t - a) / (b - a)),
    s = (t, a = 0, b = 1) => {
      let k = lin(t, a, b)
      return k * k * (3 - 2 * k)
    },
    out = (t, a = 0, b = 1) => 1 - pow(1 - lin(t, a, b), 3),
    mix = (a, b, k) => a + (b - a) * k,
    frac = (x) => x - Math.floor(x),
    rand = (n) => frac(sin(n * 127.1 + 193.4) * 43758.5453123)
  const lime = '#d1ff42',
    lav = '#b9a0ff',
    ink = '#101015',
    fog = '#f7f7ef',
    mono = 'monospace'
  const renderer = new T.WebGLRenderer({
    antialias: true,
    alpha: true,
    preserveDrawingBuffer: false,
    powerPreference: 'high-performance'
  })
  renderer.setSize(W, H)
  renderer.outputColorSpace = T.SRGBColorSpace
  renderer.toneMapping = T.ACESFilmicToneMapping
  renderer.toneMappingExposure = 1
  function rect(x, y, w, h, r, fill) {
    c.fillStyle = fill
    c.beginPath()
    c.roundRect(x, y, w, h, r)
    c.fill()
  }
  function full(color, a = 1) {
    if (a <= 0.001) return
    c.save()
    c.globalAlpha *= sat(a)
    c.fillStyle = color
    c.fillRect(-2, -2, width + 4, height + 4)
    c.restore()
  }
  function glow(x, y, r, co, a = 1, stretch = 1) {
    if (a <= 0.001) return
    c.save()
    c.globalAlpha *= sat(a)
    c.translate(x, y)
    c.scale(1, stretch)
    let g = c.createRadialGradient(0, 0, 0, 0, 0, r)
    g.addColorStop(0, co)
    g.addColorStop(0.36, co + '77')
    g.addColorStop(1, co + '00')
    c.fillStyle = g
    c.fillRect(-r, -r, r * 2, r * 2)
    c.restore()
  }
  function text(msg, x, y, size, col = fog, weight = 780, align = 'center', face = 'Memdex', space = -0.043) {
    c.font = weight + ' ' + size + 'px ' + face
    c.letterSpacing = space * size + 'px'
    c.textAlign = align
    c.textBaseline = 'middle'
    c.fillStyle = col
    c.fillText(msg, x, y)
  }
  function obj(x, y, a, z, opacity, fn) {
    if (opacity < 0.001 || z < 0.0001) return
    c.save()
    c.translate(x, y)
    c.rotate(a)
    c.scale(z, z)
    c.globalAlpha *= sat(opacity)
    fn()
    c.restore()
  }
  function gl() {
    c.drawImage(renderer.domElement, 0, 0, width, height)
  }
  function back(t, col = lav) {
    full('#0a0911')
    glow(cx - 50 + sin(t * 8) * 120, cy + 10, 1060, '#47267b', 0.43)
    glow(cx + 20, height * 0.202, 920, col, 0.12, 0.8)
    c.fillStyle = '#ddd8ff21'
    let off = (t * 32) % 44
    for (let i = 0; i < width / 44; i++)
      for (let j = -1; j < height / 44; j++) c.fillRect(i * 44 + 7, j * 44 + off, 2, 2)
  }
  function pulse(t, x, y, dur, co = lime) {
    if (t < 0 || t > dur) return
    let k = out(t, 0, dur)
    c.save()
    c.globalAlpha *= 1 - k
    c.beginPath()
    c.arc(x, y, k * 410, 0, TAU)
    c.lineWidth = 3 + 16 * (1 - k)
    c.strokeStyle = co
    c.stroke()
    c.restore()
  }
  function pack(back) {
    let p = makeParcel(T, back)
    p.userData.cats = hero
    return p
  }
  const flights = [false, true].map((b) => makeOrbit(T, renderer, pack(b), portraitAspect))
  const aisle = [false, true].map((b) => makeServer(T, renderer, pack(b), portraitAspect))
  const shotbox = [false, true].map((b) => {
    const group = pack(b),
      scene = new T.Scene(),
      cam = new T.PerspectiveCamera(
        portraitAspect ? (2 * Math.atan(cy / (6.4 * 285)) * 180) / rad : 33,
        width / height,
        0.03,
        100
      )
    cam.position.z = 6.4
    scene.add(group, new T.HemisphereLight(0xfdfaff, 0xc1a2ff, 1.24))
    for (const [col, int, x, y, z] of [
      [0xfff6dc, 2.4, -5, 6, 6],
      [0x9374ff, 4.2, 4, 4, -4],
      [0xf2ff97, 2, -2, 3, -2]
    ]) {
      const key = new T.DirectionalLight(col, int)
      key.position.set(x, y, z)
      scene.add(key)
    }
    const inside = new T.PointLight(b ? 0xc3a2ff : 0xdfff5a, 2, 2.5)
    scene.add(inside)
    return (x, y, scale, a, r, j, open) => {
      group.rotation.order = 'YXZ'
      group.rotation.set(a, r, j)
      group.position.set((x - cx) / 285, (cy - y) / 285, 0)
      group.scale.setScalar(scale)
      group.userData.open(open)
      inside.position.copy(group.position).add(new T.Vector3(0, 1.1 * scale, 0))
      inside.intensity = open * 3 * scale
      renderer.setClearColor(0x000000, 0)
      renderer.render(scene, cam)
      gl()
    }
  })

  let scan
  function setResults(pics, data) {
    hero.push(...pics.slice(0, 4))
    scan = makeScan({
      portraitAspect,
      T,
      renderer,
      c,
      gl,
      text,
      obj,
      full,
      rect,
      glow,
      back,
      s,
      sat,
      lin,
      mix,
      out,
      rand,
      lime,
      lav,
      ink,
      fog,
      mono,
      pics,
      data
    })
  }
  // Wrap by words, including emoji and long tokens, before measuring the
  // animation. Never split a grapheme when the letters become vector bars.
  const segmenter = typeof Intl.Segmenter === 'function' ? new Intl.Segmenter('ru') : null
  const letters = (word) => (segmenter ? Array.from(segmenter.segment(word), (x) => x.segment) : Array.from(word))
  function layoutQuery() {
    const glyphs = letters(query)
    const title = glyphs.length > 76 ? glyphs.slice(0, 75).join('') + '…' : query
    const lines = []
    c.save()
    c.font = '810 116px Memdex'
    c.letterSpacing = '-4.64px'
    const maxWidth = portraitAspect ? max(880, c.measureText(title).width / 3.4) : Infinity
    let current = ''
    // Keep short Russian prepositions with the word they introduce.
    const words = title
      .trim()
      .replace(/\s+/g, ' ')
      .replace(/(^| )(в|у|к|о|с|на|за|из|по|от|до|для|и) /giu, '$1$2\u00a0')
    for (const word of words.split(' ')) {
      if (current && c.measureText(current + ' ' + word).width > maxWidth) {
        lines.push(current)
        current = ''
      }
      if (current) current += ' '
      for (const glyph of letters(word)) {
        if (current && c.measureText(current + glyph).width > maxWidth) {
          lines.push(current)
          current = ''
        }
        current += glyph
      }
    }
    lines.push(current)
    const widest = max(1, ...lines.map((line) => c.measureText(line).width))
    const fit = min(1, (portraitAspect ? 924 : 1620) / widest, (height * 0.45) / (lines.length * 125))
    c.restore()
    return { fit, lines: lines.map((line) => ({ line, glyphs: letters(line) })) }
  }
  const title = layoutQuery()
  function queryText(t, push) {
    const size = mix(46, 116, push)
    obj(cx, cy, 0, title.fit, 1, () => {
      c.font = '810 ' + size + 'px Memdex'
      c.letterSpacing = -size * 0.04 + 'px'
      title.lines.forEach(({ line, glyphs }, row) => {
        const y = (row - (title.lines.length - 1) / 2) * size * 1.08
        const color = row && row === title.lines.length - 1 ? lime : fog
        if (t < 1) return text(line, 0, y, size, color, 810, 'center', 'Memdex', -0.04)
        let x = -c.measureText(line).width / 2
        glyphs.forEach((ch, i) => {
          const a = (row + i / glyphs.length) / title.lines.length
          const n = s(t, 1 + a * 0.41, 1.3 + a * 0.41)
          obj(x, y * (1 - n) - 112 * sin(n * rad), -0.38 * n, 1 + 0.37 * n, 1 - n, () =>
            text(ch, 0, 0, size, n > 0.2 ? lime : color, 810, 'left', 'Memdex', -0.04)
          )
          x += c.measureText(ch).width
        })
      })
    })
  }
  function intro(t) {
    const unfold = s(t, 1.33, 2.02),
      close = s(t, 2.53, 2.88)
    back(t)
    const push = out(t, 0.02, 0.86),
      transform = s(t, 1.03, 1.84)
    const chartY = portraitAspect ? cy - 0.194 * height * unfold : 535 - 258 * unfold
    const packed = portraitAspect ? height * 0.63 : 724
    const mouth = portraitAspect ? packed - 165 : 565
    if (t > 1.5) {
      let rise = out(t, 1.52, 2.16),
        lift = s(t, 2.86, 3.5)
      let x = cx - 52 * sin(lift * rad),
        y =
          mix(height + 500, packed, rise) -
          (packed - cy - 49) * close -
          (portraitAspect ? height * 0.04 + 49 : 49) * lift +
          61 * sin(lift * rad)
      glow(x, y + 224, 780, '#9782fd', 0.55 * rise, 0.16)
      glow(x, y + 170, 435, '#040415', 0.95 * rise, 0.22)
      glow(x, y - 100, 715, lime, 0.3 * (1 - close))
      const flightAngle = 0.14 * sin(t * 4.7) * (1 - lift) + 0.12 * lift
      shotbox[0](
        x,
        y,
        0.81 + 0.21 * close + (portraitAspect ? -0.12 : 0.07) * lift + 0.036 * sin(t * 8),
        mix(0.53, -0.34, lift),
        mix(-0.33 + 0.38 * (1 - rise), -0.52, lift),
        mix(flightAngle, -0.12, lift),
        1 - close
      )
      pulse(t - 2.86, cx, cy - 46, 0.46)
      if (lift > 0.01) speed(t, lift, lav)
    }
    if (t < 2.77) {
      glow(cx, chartY, 940, lime, 0.23 * transform, 0.38)
      if (t < 1.72) queryText(t, push)
      const bars = portraitAspect ? 58 : 96
      for (let j = 0; j < bars; j++) {
        const a = j / (bars - 1),
          r = rand(j + seed),
          q = s(t, 1 + a * 0.38, 1.32 + a * 0.4),
          drop = s(t, 1.84 + a * 0.38, 2.27 + 0.34 * a),
          x =
            cx +
            (a - 0.5) * (portraitAspect ? 880 : 1456) * (1 - drop) +
            118 * sin(drop * TAU + 3 * a) * sin(drop * rad),
          y = chartY + sin(a * TAU * 1.6 - t * 5) * 53 + drop * (portraitAspect ? mouth - chartY + 22 : 314)
        let h = q * (28 + 145 * r + 67 * pow(sin(12 * a + t * 4), 2)) * (1 - drop)
        if (h < 1) continue
        obj(x, y, sin(drop * rad) * (0.5 - a) * 1.7, 1, 1 - drop * drop, () => {
          rect(-5.8, -h / 2, 11.6, h, 7, j % 6 === 0 ? fog : j % 5 === 2 ? lav : lime)
          if (drop > 0) rect(-2, -h / 2 - 152 * drop, 4, 150 * drop, 5, '#edffaa6e')
        })
      }
      const g = sin(rad * s(t, 1.89, 2.67))
      glow(cx, mouth, 440, lime, g * 0.76, 0.3)
      glow(cx, mouth - 10, 550, fog, g * 0.85, 0.031)
    }
  }
  function speed(t, intensity, col) {
    if (intensity < 0.01) return
    c.save()
    c.lineCap = 'round'
    c.globalCompositeOperation = 'lighter'
    for (let i = 0; i < 182; i++) {
      let a = TAU * rand(i + 1),
        d = frac(rand(i * 3 + 3) + t * (0.35 + rand(i + 95))),
        r = 375 + d * max(770, cy - 225)
      c.globalAlpha = 0.62 * intensity * d
      let x = cos(a) * (portraitAspect ? 1 : 1.28),
        y = sin(a)
      c.strokeStyle = i % 4 ? col : fog
      c.lineWidth = 1 + 3 * rand(i + 9)
      c.beginPath()
      c.moveTo(cx + x * r, cy + y * r)
      c.lineTo(cx + x * (r + 240 * d), cy + y * (r + 240 * d))
      c.stroke()
    }
    c.restore()
  }
  function flare(t, when, w, col) {
    let g = pow(sat(1 - abs(t - when) / w), 2)
    if (g < 0.003) return
    glow(cx, cy - 40, 1550, col, 0.79 * g)
    glow(cx - 20, cy - 30, 1310, fog, g, 0.095)
    full(col, 0.12 * g)
  }

  function land(t) {
    const entry = s(t, 20.2, 20.72),
      open = s(t, 20.66, 21.02),
      exit = s(t, 21.27, 21.79),
      show = s(t, 20.82, 21.93)
    c.save()
    c.globalAlpha = 1 - show
    back(t)
    c.restore()
    const dock = portraitAspect ? height * 0.58 : 628
    const mouth = dock - 204
    glow(cx, dock + 17, 827, lav, (1 - show) * 0.61)
    glow(cx, dock + 242, 640, '#080015', 0.86 * (1 - exit), 0.17)
    let n = sin(entry * rad)
    if (exit < 1)
      shotbox[1](
        cx,
        mix(portraitAspect ? height * 0.46 : cy, dock, entry) + 100 * n + (height - dock + 483) * exit,
        mix(portraitAspect ? 0.9 : 1.15, 0.89, entry) + 0.047 * n,
        mix(-0.34, 0.45, entry),
        mix(-0.52, 0.12, entry),
        mix(0.12, -0.055, entry) + 0.19 * n,
        open
      )
    speed(t, 1 - entry, lav)
    pulse(t - 20.68, cx, dock + 18, 0.56, lav)
    let burst = sin(s(t, 20.73, 21.48) * rad)
    glow(cx, mouth, 557, lav, burst, 0.65)
    glow(cx, mouth - 10, 955, fog, burst, 0.04)
    const pi = s(t, 20.79, 22.49)
    if (pi > 0 && pi < 1) {
      for (let i = 0; i < 146; i++) {
        const a = rand(i) * rad + rad,
          rr = (420 + rand(i + 27) * 820) * pow(pi, 0.54)
        obj(
          cx + cos(a) * rr * (portraitAspect ? 0.68 : 1),
          mouth + 1 + sin(a) * rr * 0.85 + height * 0.9 * pi * pi,
          pi * 22 + i,
          1 + rand(i + 2),
          sin(rad * pow(pi, 0.55)),
          () => rect(-4, -8, 7, 14, 1, i % 4 < 2 ? lime : i % 4 === 3 ? fog : lav)
        )
      }
    }
  }
  function draw(t) {
    c.setTransform(W / width, 0, 0, H / height, 0, 0)
    c.imageSmoothingQuality = 'high'
    c.imageSmoothingEnabled = true
    c.globalCompositeOperation = 'source-over'
    c.globalAlpha = 1
    c.clearRect(0, 0, width, height)
    if (t < 20.2) full('#090910')
    c.save()
    if (t < 3.5) intro(t)
    else if (t < 6.95) {
      flights[0].render(lin(t, 3.5, 6.95), false)
      gl()
      speed(t, 1 - s(t, 3.5, 3.96) + s(t, 6.59, 6.95), lav)
    } else if (t < 9.35) {
      aisle[0].render(lin(t, 6.95, 9.35), false)
      gl()
    } else if (t < 15.7) scan(t - 9.35)
    else if (t < 17.6) {
      aisle[1].render(lin(t, 15.7, 17.6), true)
      gl()
    } else if (t < 20.2) {
      flights[1].render(lin(t, 17.6, 20.2), true)
      gl()
      speed(t, 1 - s(t, 17.6, 17.96) + s(t, 19.91, 20.2), lav)
    } else land(t)
    c.restore()
    if (t >= 9.35 && t < 9.51) full('#eeff7c', 0.87 * (1 - s(t, 9.35, 9.51)))
    for (let [when, width, col] of [
      [3.5, 0.21, '#adbdff'],
      [6.95, 0.19, lav],
      [9.35, 0.25, lime],
      [15.7, 0.18, lav],
      [17.6, 0.19, '#bcd9ff'],
      [20.2, 0.18, lav]
    ])
      flare(t, when, width, col)
    caption(c, t, 'Memdex', innerWidth < 740, portraitAspect)
  }

  return {
    ready: Promise.all(flights.map((f) => f.ready)),
    setResults,
    draw,
    dispose() {
      renderer.dispose()
      renderer.forceContextLoss()
    }
  }
}

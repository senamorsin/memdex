import { caption } from './captions.js'
import { delivery } from './ui.js'
import * as T from './three.module.js'
import { makeOrbit } from './orbit.js'
import { makeServer } from './server.js'
import { makeParcel } from './parcel.js'
import { makeScan } from './scan.js'

export function createFilm(canvas, query) {
  const W = canvas.width,
    H = canvas.height,
    c = canvas.getContext('2d', { alpha: true })
  // Keep the short edge fixed so cuts between the sticker, planet and parcel
  // match, even when the phone rotates during the trip.
  const portrait = W <= H
  const portraitAspect = portrait ? W / H : 0
  const width = portrait ? 1080 : 1920,
    height = portrait ? 1080 / portraitAspect : 1080
  const cx = width / 2,
    cy = height / 2
  const hero = [],
    str = Array.from(query)
  const seed = str.reduce((v, ch) => (v * 31 + ch.codePointAt(0)) % 100003, 431)
  const rad = Math.PI,
    TAU = rad * 2,
    { sin, cos, pow, abs, max, min } = Math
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
    fog = '#f7f7ef'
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
  function pack(back) {
    const p = makeParcel(T, back)
    p.userData.cats = hero
    return p
  }
  // Share the world, lights, GPU textures and shaders for both directions.
  function roundTrip(make) {
    const cargo = new T.Group()
    const outbound = pack(false),
      inbound = pack(true)
    cargo.add(outbound, inbound)
    cargo.userData.cats = hero
    cargo.userData.open = (v) => (outbound.visible ? outbound : inbound).userData.open(v)
    const shot = make(T, renderer, cargo, portraitAspect)
    return {
      ...shot,
      render(p, back, hide) {
        outbound.visible = !back
        inbound.visible = back
        shot.render(p, back, hide)
      }
    }
  }
  const flight = roundTrip(makeOrbit)
  const aisle = roundTrip(makeServer)
  let scan
  function setResults(pics, data) {
    hero.push(...pics.slice(0, 4))
    tint = sample(hero)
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
      pics,
      data
    })
  }
  let tint = lav
  // A tiny contact sheet captures the actual colour of the returning photos.
  function sample(images) {
    const sheet = document.createElement('canvas')
    sheet.width = 32
    sheet.height = 8
    const ctx = sheet.getContext('2d', { willReadFrequently: true })
    images.forEach((image, i) => ctx.drawImage(image, i * 8, 0, 8, 8))
    try {
      const rgb = ctx.getImageData(0, 0, 32, 8).data
      const sum = [0, 0, 0]
      for (let i = 0; i < rgb.length; i += 4) {
        const a = rgb[i],
          b = rgb[i + 1],
          d = rgb[i + 2]
        const weight = (max(a, b, d) - min(a, b, d)) ** 2
        sum[0] += weight * a
        sum[1] += weight * b
        sum[2] += weight * d
      }
      const low = min(...sum),
        range = max(...sum) - low
      if (range > 0) return '#' + sum.map((v) => Math.round(112 + (143 * (v - low)) / range).toString(16)).join('')
    } catch {
      /* Cross-origin media may be drawable but not readable. */
    }
    return lav
  }

  const focal = (portrait ? cx : cy) / Math.tan((19 * rad) / 180)
  const fov = portrait ? (360 * Math.atan(cy / focal)) / rad : 38
  const distance = 6.4
  const unit = focal / distance
  function studio(returning) {
    const box = pack(returning),
      scene = new T.Scene(),
      cam = new T.PerspectiveCamera(fov, width / height, 0.025, 100)
    cam.position.z = distance
    const key = new T.DirectionalLight(0xfff9e1, 2.1)
    key.position.set(-5, 6, 7)
    const rim = new T.DirectionalLight(0xbdafff, 3.1)
    rim.position.set(4, 3, -4)
    const light = new T.PointLight(0xffffff, 0, 3)
    scene.add(box, new T.HemisphereLight(0xe3eeff, 0xaebfff, 1.38), key, rim, light)
    const hinges = []
    if (returning) {
      // Put each wall and its top flap on a common crease along the bottom.
      const parts = [...box.children]
      for (let i = 0; i < 4; i++) {
        const wall = parts[i * 2]
        const crease = new T.Group()
        crease.position.copy(wall.position)
        crease.position.y = -0.72
        box.add(crease)
        crease.attach(wall)
        crease.attach(parts[i * 2 + 1])
        hinges.push(crease)
      }
    }
    function pose(x, y, size, pitch, yaw, roll, open, squash = 0) {
      box.rotation.set(pitch, yaw, roll, 'YXZ')
      box.position.set((x - cx) / unit, (cy - y) / unit, 0)
      box.scale.set(size * (1 + squash * 0.48), size * (1 - squash), size * (1 + squash * 0.48))
      box.userData.open(open)
    }
    function drawBox(power, alpha = 1) {
      if (alpha <= 0) return
      light.color.set(returning ? tint : lime)
      box.updateMatrix()
      light.position.set(0, 1, 0).applyMatrix4(box.matrix)
      light.intensity = power
      cam.updateProjectionMatrix()
      renderer.setClearColor(0, 0)
      renderer.render(scene, cam)
      c.save()
      c.globalAlpha *= alpha
      gl()
      c.restore()
    }
    return { box, cam, hinges, pose, drawBox }
  }
  const launch = studio(false),
    dock = studio(true)
  // Rasterise only the two hold frames at the end of each camera move.
  const stills = []
  function planet(index) {
    if (!stills[index]) {
      flight.render(index, !!index, true)
      const frame = document.createElement('canvas')
      frame.width = W
      frame.height = H
      frame.getContext('2d').drawImage(renderer.domElement, 0, 0)
      stills[index] = frame
    }
    return stills[index]
  }

  const chars =
    typeof Intl.Segmenter === 'function'
      ? Array.from(new Intl.Segmenter('ru').segment(query), (part) => part.segment)
      : str
  const title = chars.length > 76 ? chars.slice(0, 75).concat('…') : chars
  c.font = '810 120px Memdex'
  c.letterSpacing = '-4.8px'
  const advances = title.map((ch) => c.measureText(ch).width)
  const length = advances.reduce((a, b) => a + b, 0)
  const lines = []
  // Measure by grapheme, wrapping at spaces. Keep prepositions with their
  // following words, and also allow an unbroken long token to wrap.
  const limit = portrait ? max(920, length / 3.45) : Infinity
  for (let from = 0; from < title.length; ) {
    let to = from,
      split = -1,
      lineWidth = 0
    while (to < title.length && (to === from || lineWidth + advances[to] <= limit)) {
      if (
        title[to] === ' ' &&
        to > from &&
        !/(^| )(в|у|к|о|с|на|за|из|по|от|до|для|и)$/iu.test(title.slice(from, to).join(''))
      )
        split = to
      lineWidth += advances[to++]
    }
    if (to < title.length && split > from && title[to] !== ' ') to = split
    lines.push({ from, to, width: advances.slice(from, to).reduce((a, b) => a + b, 0) })
    from = to
    while (title[from] === ' ') from++
  }
  const fit = min(
    1.35,
    (portrait ? 931 : 1610) / max(1, ...lines.map((line) => line.width)),
    (height * 0.45) / (lines.length * 132)
  )
  const letters = []
  let travel = 0
  for (const [row, line] of lines.entries()) {
    let dx = -line.width / 2
    for (let j = line.from; j < line.to; j++) {
      letters.push({
        letter: title[j],
        x: (dx + advances[j] / 2) * fit,
        offset: (row - (lines.length - 1) / 2) * 132 * fit,
        f: (travel + advances[j] / 2) / max(1, length)
      })
      travel += advances[j]
      dx += advances[j]
    }
    if (line.to < title.length) travel += advances.slice(line.to, lines[row + 1].from).reduce((a, b) => a + b, 0)
  }
  const ribbonWidth = portrait ? 902 : 1490
  const lift = portrait ? height * 0.18 : 223
  const mouth = cy + lift - 197
  // The ribbon illustrates the query, with a stable pattern per string.
  const bars = Array.from({ length: portrait ? 64 : 104 }, (_, i) => {
    const f = i / (portrait ? 63 : 103)
    return {
      f,
      x: (f - 0.5) * ribbonWidth,
      h: 28 + rand(seed + i) * 158,
      delay: 0.34 * f,
      col: i % 9 < 2 ? lav : i % 7 === 4 ? fog : lime
    }
  })
  function ribbon(t) {
    const y = cy - (portrait ? height * 0.137 : 120) * s(t, 0.87, 1.77) - 69 * s(t, 1.72, 2.29)
    for (const { letter, x, offset, f } of letters) {
      const age = t - 0.21 * f
      const k = s(age, 0.98, 1.32)
      const pop = out(age, 0.14, 0.61)
      const zoom = 0.72 + 0.28 * pop + 0.036 * sin(rad * pop)
      obj(
        cx + mix(x, (f - 0.5) * ribbonWidth, k) * zoom,
        y + (1 - pop) * 74 + offset * (1 - k),
        0,
        fit * zoom,
        pop * (1 - k),
        () => {
          c.scale(1 - 0.96 * k, 1 + 0.88 * k)
          text(letter, 0, 0, 120, k > 0.2 ? lime : fog, 810, 'center', 'Memdex', -0.04)
        }
      )
    }
    function point(bar, at) {
      const u = lin(at, 1.65 + bar.delay, 2.19 + bar.delay)
      const a = TAU * (0.24 + 1.15 * u) + bar.f * 6.6
      const wind = s(u, 0, 0.62)
      const r = 1 - u ** 1.6
      const x = cx + mix(bar.x, cos(a) * (portrait ? 378 : 550), wind) * r
      const v = sin(a)
      const z = 1 + v * 0.48 * wind
      const py = mix(y + 20 * sin(9 * bar.f + t * 8), mouth, u ** 1.6) + v * wind * r * 114
      return { x, y: py, angle: wind * cos(a) * 0.74, scale: z * (1 - u * u), u }
    }
    const energy = sin(rad * s(t, 1.08, 2.64))
    glow(cx, y, 1020, lime, 0.16 * energy, 0.24)
    for (const bar of bars) {
      const a = s(t, 1.06 + 0.21 * bar.f, 1.35 + 0.21 * bar.f)
      if (!a) continue
      const pos = point(bar, t)
      if (pos.u > 0 && pos.u < 1) {
        c.globalAlpha = 0.35 * pos.u * pos.scale
        c.beginPath()
        c.moveTo(pos.x, pos.y)
        for (let k = 1; k <= 6; k++) {
          const pt = point(bar, t - k * 0.009)
          c.lineTo(pt.x, pt.y)
        }
        c.strokeStyle = bar.col
        c.lineWidth = 5 * pos.scale
        c.stroke()
        c.globalAlpha = 1
      }
      const h = (bar.h + 26 * sin(bar.f * 51 + t * 21)) * a
      obj(pos.x, pos.y, pos.angle, pos.scale, a, () => rect(-5.1, -h / 2, 10.2, h, 5.1, bar.col))
    }
  }

  function intro(t) {
    full('#0c0a14')
    const rise = out(t, 1.33, 2.12),
      seal = s(t, 2.4, 2.82),
      focus = s(t, 2.85, 3.4)
    const zoom = s(t, 2.95, 3.64)
    const thump = sin(lin(t, 2.68, 3.06) * TAU) * 0.122 * (1 - s(t, 2.81, 3.06))
    const weight = 0.86 + sin(rad * rise) * 0.065
    const py = mix(height + 260, cy + lift, rise) - lift * s(t, 2.52, 3.26) + 28 * thump
    glow(cx, cy - 115, 1190, '#613dd1', 0.4)
    glow(cx, py, 866, lime, 0.165 * rise, 0.72)
    for (let i = 0; i < 270; i++) {
      const a = rand(i + 33) * TAU,
        r = (0.21 + rand(i) * 0.87) * (1030 + 65 * t + 620 * zoom)
      const x = cx + cos(a) * r * (portrait ? 0.65 : 1),
        y = cy + sin(a) * r * (portrait ? 1.15 : 0.63)
      c.fillStyle = i % 3 ? '#ebeaff55' : '#d4ff6688'
      const size = 0.7 + rand(i - 1) * 1.9
      c.fillRect(x, y, size, size)
    }
    if (rise > 0) {
      const open = 1 - seal
      launch.pose(
        cx,
        py,
        weight,
        0.39 * (1 - focus),
        (0.51 - 0.27 * rise) * (1 - focus),
        (0.13 * sin(5.9 * t) - 0.05) * (1 - seal),
        open,
        thump
      )
      // Match the centre and projected radius of the printed smile to the globe.
      const sticker = new T.Vector3((2 * 163) / 1024 - 1, 1.45 * (0.5 - 388 / 742), 0.811)
      sticker.multiply(launch.box.scale).applyQuaternion(launch.box.quaternion)
      launch.box.position.lerp(sticker.negate(), focus)
      const targetZoom = 410.4 / (unit * weight * ((2 * 126) / 1024) * (21.5 / 24))
      launch.cam.zoom = 1 + (targetZoom - 1) * zoom ** 2.45
      launch.drawBox(3.35 * open)
      const flash = sin(rad * s(t, 1.93, 2.81))
      glow(cx, py - 176, 445, lime, flash * 0.87, 0.46)
      glow(cx, py - 176, 329, fog, flash * 0.88, 0.056)
    }
    if (t < 2.54) ribbon(t)
    if (t > 3.34) {
      const frame = planet(0)
      const factor = (launch.cam.zoom * unit * weight * ((2 * 126) / 1024) * (21.5 / 24)) / 410.4
      // Bring the planet through a round aperture at the printed sticker.
      // Only let the full sky show once the two discs coincide.
      const sky = s(t, 3.54, 3.7)
      full('#070614', s(t, 3.39, 3.64))
      c.save()
      c.beginPath()
      c.arc(cx, cy, 424 * factor, 0, TAU)
      c.clip()
      c.globalAlpha = s(t, 3.34, 3.59)
      c.drawImage(frame, cx * (1 - factor), cy * (1 - factor), width * factor, height * factor)
      c.restore()
      c.save()
      c.globalAlpha = sky
      c.drawImage(frame, 0, 0, width, height)
      c.restore()
    }
  }

  const landingLift = portrait ? height * 0.235 : 219
  function land(t) {
    const arrival = s(t, 21.05, 21.49)
    const unseal = s(t, 21.67, 22.14)
    const build = s(t, 21.25, 21.7) * (1 - s(t, 21.71, 22.05))
    const kick = lin(t, 21.43, 21.79)
    const squash = 0.15 * sin(TAU * kick) * (1 - kick)
    const tremor = build * sin(t * 71)
    const fold = s(t, 22.89, 23.42)
    const vanish = s(t, 23.32, 23.64)
    const show = 1 - s(t, 22.68, 23.59)
    full('#0c0a14', show)
    if (t < 21.69) {
      c.save()
      c.globalAlpha = 1 - s(t, 21.05, 21.69)
      c.drawImage(planet(1), 0, 0, width, height)
      c.restore()
    }
    if (vanish === 1) return
    const y =
      cy +
      landingLift * arrival +
      95 * squash +
      10 * tremor -
      38 * unseal -
      7 * sin(t * 9) * unseal -
      (landingLift - 119) * fold
    const size = 0.14520265 * distance - 0.205 * arrival - 0.1 * unseal - 0.15 * fold - 0.37 * vanish
    const shine = sin(rad * s(t, 21.59, 22.76))
    glow(cx, y - 122, 1015, tint, show * (0.36 * arrival + 0.18 * build), 0.83)
    glow(cx, y + 211, 600, lav, show * arrival * 0.52, 0.106)
    glow(cx, y + 196, 355, '#050313', show * arrival * 0.98, 0.15)
    for (let i = 0; i < 4; i++) {
      const v = s(t, 22.89 + i * 0.04, 23.25 + i * 0.04)
      dock.hinges[i].quaternion.setFromAxisAngle(
        new T.Vector3(cos((i * rad) / 2), 0, -sin((i * rad) / 2)),
        (v * rad) / 2
      )
    }
    dock.pose(
      cx + 8 * tremor,
      y,
      size,
      -0.34 + 0.63 * arrival + 0.134 * unseal + 1.147 * fold,
      (-0.52 + 0.78 * arrival + 0.06 * tremor - 0.42 * unseal) * (1 - fold),
      0.12 * (1 - arrival) + tremor * 0.033 + 0.06 * sin(unseal * TAU) + 0.22 * fold + 1.2 * vanish,
      unseal + 0.04 * build,
      squash
    )
    dock.drawBox(shine * 4 + build + fold * 5, 1 - vanish)
    glow(cx, y - 145, 499, tint, shine * 0.91, 0.72)
    glow(cx, y - 140, 504, fog, build * 0.53 + shine * 0.69, 0.033)
    // Paper fragments follow short ballistic arcs around the four photos.
    for (let i = 0; i < 84; i++) {
      const dt = t - 21.75 - rand(i) * 0.31
      if (dt <= 0 || dt > 1.4) continue
      const angle = rad * (0.1 + 0.8 * rand(i + 201)),
        speed = 620 + rand(i + 702) * 978
      const x = cx + cos(angle) * dt * speed
      const py = cy + landingLift - 177 - sin(angle) * dt * speed + 837 * dt * dt
      obj(x, py, i + dt * 10, 1 + rand(i + 2), s(dt, 0, 0.06) * (1 - s(dt, 0.64, 1.4)), () => {
        rect(-4, -7, 2 + 6 * abs(cos(i + dt * 16)), 13, 1.3, [tint, lav, lime, fog][i % 4])
      })
    }
  }

  function draw(t) {
    c.setTransform(W / width, 0, 0, H / height, 0, 0)
    c.imageSmoothingEnabled = true
    c.imageSmoothingQuality = 'high'
    c.globalAlpha = 1
    c.clearRect(0, 0, width, height)
    c.save()
    if (t < 3.7) intro(t)
    else if (t < 7.2) {
      flight.render(lin(t, 3.7, 7.2), false)
      gl()
    } else if (t < 9.7) {
      aisle.render(lin(t, 7.2, 9.7), false)
      gl()
    } else if (t < 16.6) scan(t - 9.7)
    else if (t < 18.45) {
      const p = lin(t, 16.6, 18.45)
      aisle.render(p, true)
      gl()
      if (p > 0.923) {
        flight.render(0, true)
        c.globalAlpha = s(p, 0.923, 1)
        gl()
      }
    } else if (t < 21.05) {
      flight.render(lin(t, 18.45, 21.05), true)
      gl()
    } else land(t)
    c.restore()
    caption(c, t, 'Memdex', innerWidth < 740, portraitAspect)
  }
  // Stagger texture uploads across frames. This avoids blocking the
  // first frame of a camera move on all the atlas uploads at once.
  let disposed = false
  const uploads = new Set()
  let next
  function schedule() {
    if (disposed || !uploads.size || next) return
    next = setTimeout(() => {
      next = 0
      if (disposed) return
      const texture = uploads.values().next().value
      uploads.delete(texture)
      renderer.initTexture(texture)
      schedule()
    }, 36)
  }
  function warmScene(scene, cam) {
    scene.traverse((obj) => {
      if (!obj.material) return
      for (const m of [].concat(obj.material)) {
        if (m.map) uploads.add(m.map)
        if (m.uniforms?.junction?.value) uploads.add(m.uniforms.junction.value)
      }
    })
    schedule()
    // Start compilation without a polling timer that could outlive skip().
    renderer.compile(scene, cam)
  }
  const serverPrep = setTimeout(() => aisle.prepare(warmScene), 730)
  const ready = flight.ready.then((maps) => {
    if (disposed) return
    for (const tx of maps) uploads.add(tx)
    flight.prepare(warmScene)
  })
  return {
    ready,
    setResults,
    draw,
    delivery,
    dispose() {
      disposed = true
      clearTimeout(next)
      clearTimeout(serverPrep)
      renderer.dispose()
      renderer.forceContextLoss()
    }
  }
}

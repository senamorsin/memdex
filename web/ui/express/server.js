import { ticketPose } from './scan.js'

// Tracking shot • rack aisle, optical gateway and return dock
export function makeServer(T, renderer, parcel, portraitAspect = 0) {
  const portrait = portraitAspect > 0
  const width = portrait ? 1080 : 1920
  const height = portrait ? 1080 / portraitAspect : 1080
  const tickets = Array.from({ length: 4 }, (_, i) => ticketPose(i, portraitAspect))
  const ticketLift = portrait ? Math.max(0.1, Math.min(0.72, 1.33 - 1.34 * portraitAspect)) : 0.72
  const scene = new T.Scene(),
    cam = new T.PerspectiveCamera(51, width / height, 0.04, 145),
    A = Math.PI * 2,
    lime = 0xd4ff4b,
    white = 0xf2faff
  let seed = 17403
  function rand() {
    seed = (seed * 16807) % 2147483647
    return seed / 2147483647
  }
  const sat = (x) => Math.min(1, Math.max(0, x)),
    s = (x) => x * x * (3 - 2 * x),
    pow = Math.pow
  const base = (color, extra = {}) => new T.MeshBasicMaterial({ color, toneMapped: false, ...extra })
  const phong = (color, specular = 0x655888) => new T.MeshPhongMaterial({ color, specular, shininess: 80 })
  const additive = { transparent: true, depthWrite: false, blending: T.AdditiveBlending }
  const plane = new T.PlaneGeometry(1, 1),
    block = new T.BoxGeometry(1, 1, 1)
  function obj(g, m, x = 0, y = 0, z = 0, parent = scene) {
    let n = new T.Mesh(g, m)
    n.position.set(x, y, z)
    parent.add(n)
    return n
  }
  function tex(w, h, paint) {
    let c = document.createElement('canvas')
    c.width = w
    c.height = h
    let k = c.getContext('2d')
    paint(k, w, h)
    let t = new T.CanvasTexture(c)
    t.colorSpace = T.SRGBColorSpace
    t.anisotropy = 4
    return t
  }
  let inst = new Map(),
    dummy = new T.Object3D()
  function cube(m, x, y, z, w, h, d, r = 0) {
    if (!inst.has(m)) inst.set(m, [])
    dummy.position.set(x, y, z)
    dummy.rotation.set(0, r, 0)
    dummy.scale.set(w, h, d)
    dummy.updateMatrix()
    inst.get(m).push(dummy.matrix.clone())
  }
  function batch() {
    for (let [m, a] of inst) {
      let group = new T.InstancedMesh(block, m, a.length)
      a.forEach((v, i) => group.setMatrixAt(i, v))
      group.frustumCulled = false
      scene.add(group)
    }
    inst.clear()
  }
  const glowMap = tex(128, 128, (ctx) => {
    let g = ctx.createRadialGradient(64, 64, 0, 64, 64, 64)
    for (let [p, a] of [
      [0, 1],
      [0.08, 0.81],
      [0.24, 0.46],
      [0.48, 0.19],
      [0.75, 0.053],
      [1, 0]
    ])
      g.addColorStop(p, 'rgba(255,255,255,' + a + ')')
    ctx.fillStyle = g
    ctx.fillRect(0, 0, 128, 128)
  })
  function haze(x, y, z, w, h, c, alpha) {
    let n = new T.Sprite(
      new T.SpriteMaterial({ map: glowMap, color: c, opacity: alpha, toneMapped: false, ...additive })
    )
    n.position.set(x, y, z)
    n.scale.set(w, h, 1)
    scene.add(n)
    return n
  }
  const icy = base(0xeae8ff),
    uv = base(0x9662ff),
    signal = base(lime),
    edge = phong(0x29283d),
    metal = phong(0x161423),
    black = phong(0x070711),
    cool = base(0x473784),
    steel = phong(0x444060)
  const deck = tex(1024, 1024, (k, w, h) => {
    k.fillStyle = '#171523'
    k.fillRect(0, 0, w, h)
    for (let i = -1; i < 14; i++) {
      const x = i * 79
      k.fillStyle = '#050615'
      k.fillRect(x, 0, 4, h)
      k.fillStyle = '#36334a'
      k.fillRect(x + 4, 0, 2, h)
      k.fillStyle = '#292438'
      for (let y = 0; y < h; y += 10) {
        k.fillRect(x + 9, y + 2, 60, 1)
      }
    }
    for (let i = 0; i < 9e3; i++) {
      k.fillStyle = 'rgba(150,162,206,' + rand() * 0.16 + ')'
      k.fillRect(rand() * w, rand() * h, rand() * 4, rand() * 2)
    }
  })
  deck.wrapS = deck.wrapT = T.RepeatWrapping
  deck.repeat.set(1, 9)
  const pad = obj(plane, new T.MeshPhongMaterial({ map: deck, shininess: 22, specular: 0x534d85 }), 0, -0.015, 4)
  pad.scale.set(9.2, 86, 1)
  pad.rotation.x = -Math.PI / 2
  let cap = obj(plane, new T.MeshBasicMaterial({ map: deck, color: 0x595275 }), 0, 7.1, 4)
  cap.scale.copy(pad.scale)
  cap.rotation.x = Math.PI / 2
  const panels = Array.from({ length: 4 }, (_, i) =>
    base(0xffffff, {
      map: tex(512, 1536, (k, w, h) => {
        k.fillStyle = '#090815'
        k.fillRect(0, 0, w, h)
        function rect(c, x, y, w, h) {
          k.fillStyle = c
          k.fillRect(x, y, w, h)
        }
        rect('#222134', 0, 0, w, 86)
        rect('#464361', 0, 0, w, 4)
        rect('#b999ff', 30, 24, 41, 39)
        rect('#1a1825', 39, 34, 21, 18)
        k.fillStyle = '#d4cef3'
        k.font = 'bold 30px monospace'
        k.fillText('MX / 0' + (i + 1), 95, 56)
        for (let x = 0; x < 8; x++) rect(x < 6 ? '#635b82' : '#bafc45', 324 + x * 16, 34, 10, 18)
        for (let j = 0; j < 19; j++) {
          let y = 100 + 74 * j
          rect('#25213a', 2, y, 508, 68)
          rect('#57516b', 2, y, 508, 2)
          rect('#100f1a', 8, y + 3, 494, 61)
          for (let x of [10, 486]) {
            rect('#474257', x, y + 6, 14, 50)
            rect('#151520', x + 4, y + 12, 6, 6)
            rect('#0b0b10', x + 4, y + 43, 6, 6)
          }
          if ((i + j) % 7 === 0) {
            rect('#302c43', 34, y + 6, 445, 52)
            rect('#776ba0', 49, y + 21, 74, 15)
            rect('#b19dff', 160, y + 28, 183, 4)
            rect('#1e192f', 358, y + 10, 102, 39)
            for (let u = 0; u < 5; u++) rect('#d6fe6f', 365 + 18 * u, y + 21, 9, 8)
            continue
          }
          const count = j % 2 ? 8 : 4
          for (let n = 0; n < count; n++) {
            let x = 35 + (344 / count) * n,
              wd = 344 / count - 4
            rect('#323044', x, y + 9, wd, 48)
            rect('#0a0913', x + 3, y + 12, wd - 6, 42)
            for (let v = 0; v < 5; v++) rect('#39364d', x + 8, y + 16 + v * 7, wd - 16, 2)
            rect(rand() < 0.45 ? '#d4ff4b' : rand() < 0.65 ? '#7b64da' : '#21182e', x + 4, y + 52, wd * 0.31, 3)
          }
          for (let u = 0; u < 4; u++)
            for (let v = 0; v < 3; v++) {
              const bright = rand() < 0.43,
                x = 392 + u * 21,
                cy = y + 15 + v * 15
              if (bright) {
                k.shadowBlur = 13
                k.shadowColor = '#bbc1ff'
              }
              rect(bright ? (rand() < 0.65 ? '#c6ff48' : '#b6a0ff') : '#343041', x, cy, 11, 6)
              k.shadowBlur = 0
            }
        }
      })
    })
  )
  const strips = base(0x9977ff, { ...additive, opacity: 0.45, map: glowMap }),
    beams = base(0x755eff, { ...additive, opacity: 0.27, map: glowMap })
  for (let sign of [-1, 1]) {
    const side = sign * 3.98
    for (let i = -17; i <= 20; i++) {
      let z = 2.02 * i
      cube(metal, sign * 4.8, 3.45, z, 1.56, 6.9, 2)
      const panel = obj(plane, panels[(i + 20 + (sign === 1 ? 2 : 0)) % 4], side, 3.4, z)
      panel.scale.set(1.84, 5.96, 1)
      panel.rotation.y = (-sign * Math.PI) / 2
      cube(edge, side, 3.43, z + 0.975, 0.16, 6.76, 0.12)
      cube(i % 3 === 0 ? icy : uv, sign * 3.87, 3.42, z + 0.975, 0.045, 6.6, 0.042)
      cube(steel, side, 6.75, z, 0.23, 0.22, 2)
      cube(black, side, 0.26, z, 0.27, 0.38, 2)
      cube(uv, sign * 3.81, 0.39, z, 0.034, 0.045, 1.86)
      cube(edge, sign * 3.16, 6.89, z, 0.28, 0.17, 1.98)
      cube(black, sign * 1.17, 6.91, z, 0.57, 0.18, 2)
      cube(i % 4 === 0 ? signal : icy, sign * 1.17, 6.803, z, 0.215, 0.057, 1.71)
      cube(edge, sign * 2.95, 0.017, z, 0.28, 0.023, 2)
      cube(i % 5 === 0 ? icy : uv, sign * 2.92, 0.043, z, 0.092, 0.034, 1.96)
      cube(signal, sign * 1.71, 0.026, z, 0.025, 0.031, 1.38)
      if (i % 2 === 0) {
        cube(black, 0, 7, z, 7.9, 0.15, 0.17)
        cube(cool, 0, 6.91, z, 7.9, 0.039, 0.032)
        let g = obj(plane, strips, sign * 3.67, 3.1, z + 0.98)
        g.scale.set(1.97, 12, 1)
        let e = obj(plane, beams, sign * 3.19, 0.063, z)
        e.rotation.x = -Math.PI / 2
        e.scale.set(4.1, 10, 1)
      }
      if (i % 4 === 0) haze(sign * 1.17, 6.61, z, 3.24, 1.45, 0xb9a8ff, 0.59)
    }
    for (let i = 0; i < 6; i++)
      cube(i % 3 === 2 ? cool : edge, sign * (2.0 + i * 0.145), 6.89, 0.25, 0.117, 0.11, 77)
  }
  scene.fog = new T.FogExp2(0x42356c, 0.045)
  scene.background = new T.Color(0x312356)
  haze(0, 3, -26, 35, 22, 0x946bff, 0.9)
  haze(0, 2.2, -17, 15, 13, 0x8569fb, 0.78)
  const dock = new T.Group()
  scene.add(dock)
  function disc(r, h, y, c) {
    return obj(new T.CylinderGeometry(r, r + 0.035, h, 88), c, 0, y, 0, dock)
  }
  disc(2.5, 0.135, 0.075, black)
  disc(2.39, 0.034, 0.16, uv)
  disc(2.37, 0.23, 0.284, edge)
  disc(2.22, 0.085, 0.42, black)
  disc(2.18, 0.042, 0.468, signal)
  disc(2.15, 0.12, 0.536, metal)
  disc(1.87, 0.018, 0.61, black)
  const diskTop = 0.62
  function circle(r1, r2, y, m) {
    let o = obj(new T.RingGeometry(r1, r2, 120), m, 0, y, 0)
    o.rotation.x = -Math.PI / 2
    return o
  }
  for (let r of [1.6, 1.76, 1.96, 2.04]) circle(r, r + 0.017, 0.626, r === 1.76 ? signal : steel)
  for (let i = 0; i < 48; i++) {
    let a = (i / 48) * A
    cube(
      i % 4 ? edge : icy,
      Math.sin(a) * 2.277,
      0.414,
      Math.cos(a) * 2.277,
      i % 4 ? 0.041 : 0.132,
      0.019,
      0.101,
      a
    )
  }
  const pulse = circle(0.962, 1, 0.648, base(lime, { ...additive, side: T.DoubleSide })),
    contact = circle(0, 1, 0.651, base(0x050319, { transparent: true, opacity: 0.85 }))
  const bounce = haze(0, 1.03, -0.87, 9, 4, lime, 0.62)
  const under = haze(0, 0.91, 0, 6, 2, 0x8c62ff, 0.35)
  batch()
  const key = new T.DirectionalLight(0xfff6ed, 2.72)
  key.position.set(4, 6, 3)
  const fill = new T.DirectionalLight(0x99a5ff, 1.4)
  fill.position.set(-5, 1, 2)
  const rim = new T.PointLight(0xb196ff, 32, 10, 2)
  const inside = new T.PointLight(lime, 0, 5, 2)
  const lamp = new T.PointLight(lime, 6, 4, 1.6)
  lamp.position.set(0, 0.78, 0.3)
  const hemi = new T.HemisphereLight(0xd3d5ff, 0x9075bb, 1.42)
  scene.add(key, fill, hemi, rim, inside, lamp, parcel)
  const packets = [],
    sheets = [lime, 0xefffb7, 0xb99cff].map((c) => base(c, { ...additive, side: T.DoubleSide }))
  const glyphs = Array.from({ length: 22 }, (_, j) => {
    const map = tex(384, 114, (k) => {
      k.fillStyle = ['#d4ff4b', '#ebffd1', '#cabbff', '#dbff69'][j % 4]
      k.font = 'bold 82px monospace'
      k.fillText((j % 3 === 1 ? '-' : '+') + '0.' + (Math.floor(rand() * 9000) + 1000), 9, 85)
    })
    return base(0xffffff, { map, ...additive, side: T.DoubleSide })
  })
  for (let i = 0; i < 180; i++) {
    let a = rand() * A,
      rad = 0.08 + rand() * 0.95,
      delay = rand() * 0.55
    let kind = i < 23 ? 0 : i < 98 ? 1 : 2
    let m = obj(kind === 0 ? plane : block, kind ? sheets[i % 3] : glyphs[i % glyphs.length])
    packets.push({ m, a, rad, delay, kind, rnd: rand() })
  }
  const streaks = [],
    bar = base(0xb5a2ff, { ...additive, opacity: 0.55 })
  for (let i = 0; i < 72; i++) {
    const a = rand() * A,
      r = 2.2 + rand() * 1.36,
      x = Math.sin(a) * r,
      y = Math.cos(a) * r
    let m = obj(block, i % 5 === 0 ? signal : bar, x, 0, 0)
    streaks.push({ x, y, z: rand(), m })
  }
  let flare = haze(0, 1.9, 0.04, 5, 4, lime, 0),
    star = haze(0, 2.06, 0.19, 12, 0.36, white, 0)
  const dustPos = new Float32Array(3 * 1000)
  for (let i = 0; i < 1000; i++) dustPos.set([rand() * 7.86 - 3.93, rand() * 6.91, rand() * 64 - 24], i * 3)
  const dn = new T.BufferGeometry()
  dn.setAttribute('position', new T.BufferAttribute(dustPos, 3))
  scene.add(
    new T.Points(
      dn,
      new T.PointsMaterial({ color: 0xc5c1ff, size: 0.019, transparent: true, opacity: 0.71, ...additive })
    )
  )
  let cards = null
  function createCards() {
    // Bounce a small amount of colour sampled from the actual ticket art
    // onto the inside of the carton while the flaps pass over it.
    const sampleCanvas = document.createElement('canvas')
    sampleCanvas.width = sampleCanvas.height = 1
    const sampler = sampleCanvas.getContext('2d', { willReadFrequently: true })
    cards = parcel.userData.cats.slice(0, 4).map((im, i) => {
      let texCard = tex(512, 622, (k) => {
        k.fillStyle = i % 2 ? '#d4ff4b' : '#fff'
        k.beginPath()
        k.roundRect(0, 0, 512, 622, 40)
        k.fill()
        k.save()
        k.beginPath()
        k.roundRect(12, 12, 488, 517, 31)
        k.clip()
        let sc = Math.max(488 / (im.naturalWidth || im.width), 517 / (im.naturalHeight || im.height))
        const w = (im.naturalWidth || im.width) * sc,
          h = (im.naturalHeight || im.height) * sc
        k.drawImage(im, 256 - w / 2, 270.5 - h / 2, w, h)
        k.restore()
        k.fillStyle = '#101015'
        k.font = '800 54px Memdex'
        k.fillText('0' + (i + 1), 26, 595)
        for (let j = 0; j < 45; j++) if (j % 3) k.fillRect(268 + j * 4.9, 555, 1 + sample(j + 16) * 3.5, 38)
      })
      const card = obj(plane, base(0xffffff, { fog: false, map: texCard, alphaTest: 0.5, side: T.DoubleSide }))
      sampler.drawImage(im, 0, 0, 1, 1)
      const [r, g, b] = sampler.getImageData(0, 0, 1, 1).data
      card.userData.tint = new T.Color(r / 255, g / 255, b / 255)
      return card
    })
  }
  const fract = (x) => x - Math.floor(x)
  const sample = (n) => fract(Math.sin(n * 127.1 + 193.4) * 43758.5453123)
  const mix = (a, b, t) => a + (b - a) * t
  const Pi = Math.PI,
    { sin, cos } = Math
  // The aperture is a real grille. Twin louvres slide apart in front
  // of a ribbed bore; the lens follows the vector stream through it.
  const gate = new T.Group()
  gate.position.set(0, 3.57, -4.4)
  scene.add(gate)
  const sleeve = new T.CylinderGeometry(1.6, 1.6, 6.8, 64, 1, true)
  const barrel = obj(sleeve, base(0x0b081b, { side: T.BackSide }), 0, 0, -3.4, gate)
  barrel.rotation.x = Pi / 2
  const ring = (r, w, m, z) => obj(new T.RingGeometry(r - w, r, 96), m, 0, 0, z, gate)
  ring(2.22, 0.63, black, 0)
  ring(2.17, 0.45, edge, 0.012)
  ring(2.18, 0.019, uv, 0.014)
  ring(1.98, 0.055, steel, 0.022)
  ring(1.72, 0.085, black, 0.04)
  ring(1.645, 0.033, signal, 0.052)
  ring(1.585, 0.05, metal, 0.043)
  for (let j = 0; j < 15; j++) {
    const z = -0.32 - j * 0.43
    ring(1.605, 0.091, edge, z)
    ring(1.544, 0.021, j % 4 === 0 ? signal : uv, z + 0.01)
  }
  for (let i = 0; i < 68; i++) {
    const a = (A * i) / 68
    const tooth = obj(
      block,
      i % 17 < 4 ? signal : i % 17 === 5 ? icy : black,
      1.831 * sin(a),
      1.831 * cos(a),
      0.026,
      gate
    )
    tooth.rotation.z = -a
    tooth.scale.set(0.063, 0.127, 0.04)
    if (i % 4 === 0) {
      const screw = obj(new T.CircleGeometry(0.048, 6), steel, 2.06 * sin(a), 2.06 * cos(a), 0.036, gate)
      screw.rotation.z = a
    }
  }
  // A steel gantry ties the circular duct to both rack banks.
  const support = new T.Group()
  support.position.z = gate.position.z - 0.38
  scene.add(support)
  for (const side of [-1, 1]) {
    obj(block, metal, side * 2.22, 3.53, 0, support).scale.set(0.44, 7, 0.5)
    obj(block, steel, side * 2.34, 3.53, 0.281, support).scale.set(0.062, 6.98, 0.07)
    obj(block, uv, side * 2.375, 3.53, 0.323, support).scale.set(0.019, 6.98, 0.024)
    for (const y of [1.17, 5.96]) {
      obj(block, metal, 0, y, -0.067, support).scale.set(4.43, 0.54, 0.47)
      obj(block, edge, 0, y, 0.153, support).scale.set(3.9, 0.32, 0.14)
      for (const n of [0, 1, 2, 3, 4, 5]) {
        const bolt = obj(block, n > 3 ? signal : cool, side * (1.22 + 0.106 * n), y, 0.245, support)
        bolt.scale.set(0.056, 0.2, 0.032)
        bolt.rotation.z = 0.41
      }
      const brace = obj(block, steel, side * 1.63, y + (3.56 - y) * 0.24, 0.205, support)
      brace.scale.set(0.23, 1.85, 0.128)
      brace.rotation.z = side * (y < 3 ? -0.78 : 0.78)
    }
  }
  // Batch the rigid fittings, keeping only the moving shutters independent.
  for (const assembly of [gate, support]) {
    const groups = new Map()
    for (const piece of assembly.children) {
      if (piece.geometry !== block) continue
      if (!groups.has(piece.material)) groups.set(piece.material, [])
      groups.get(piece.material).push(piece)
    }
    for (const [m, parts] of groups) {
      const instance = new T.InstancedMesh(block, m, parts.length)
      parts.forEach((part, i) => {
        part.updateMatrix()
        instance.setMatrixAt(i, part.matrix)
        part.removeFromParent()
      })
      assembly.add(instance)
    }
  }
  const shutters = []
  for (let i = -8; i <= 8; i++)
    for (let side of [-1, 1]) {
      let y = 0.184 * i,
        width = Math.sqrt(1.57 ** 2 - y ** 2)
      const slat = obj(block, steel, 0, y, -0.012, gate)
      slat.rotation.x = -0.68
      const light = obj(block, i % 4 ? edge : signal, 0, 0.552, 0.42, slat)
      light.scale.set(0.99, 0.056, 0.26)
      shutters.push({ slat, width, side, i })
    }
  // Atmospheric layers render in display colour to meet the neighbouring
  // scenes at their exact endpoints, independently of the ACES exposure.
  const gateSpace = base(0x080615, { fog: false })
  obj(new T.CircleGeometry(1.69, 64), gateSpace, 0, 0, -6.76, gate)
  const portalGlow = haze(0, 3.57, -5, 4, 4, lime, 0.52)
  const foreground = new T.Scene()
  // Preserve the positions of the sorter’s 368 incoming sparks. Growing one
  // texture through the aperture keeps this handoff to a single draw call.
  function approach() {
    const map = tex(width, height, (c, w, h) => {
      const cx = w / 2,
        cy = h / 2
      function glow(x, y, r, color, alpha, stretch = 1) {
        c.save()
        c.globalAlpha = alpha
        c.translate(x, y)
        c.scale(1, stretch)
        const g = c.createRadialGradient(0, 0, 0, 0, 0, r)
        g.addColorStop(0, color)
        g.addColorStop(0.36, color + '77')
        g.addColorStop(1, color + '00')
        c.fillStyle = g
        c.fillRect(-r, -r, 2 * r, 2 * r)
        c.restore()
      }
      const lime = '#d1ff42',
        fog = '#f7f7ef'
      c.fillStyle = '#080615'
      c.fillRect(0, 0, w, h)
      glow(cx + 70, cy - 10, 1390, '#6931c7', 0.17)
      for (let i = 0; i < 560; i++) {
        const x = sample(i + 81) * (w + 100) - 50,
          y = sample(i + 711) * (h + 60) - 30,
          size = sample(i + 124) * 2.4 + 0.5,
          b = sample(i + 808)
        c.fillStyle = b > 0.92 ? lime : b > 0.66 ? fog : '#b9a0ff'
        c.globalAlpha = (0.08 + b * 0.59) * (0.78 + 0.22 * sin(x))
        c.fillRect(x, y, size, size)
      }
      c.fillStyle = lime
      for (let i = 0; i < 368; i++) {
        const r = 20 + sample(i + 217) ** 1.65 * 1090,
          a = i * 2.39996 + r * 0.0008
        const size = (1 + 4 * sample(i + 1)) * (0.6 + r / 1550)
        c.globalAlpha = 0.19 + 0.7 * sample(i + 61)
        c.fillRect(cx + cos(a) * r, cy + sin(a) * r * 0.64, size, size)
      }
      c.globalAlpha = 1
      glow(cx, cy, 555, lime, 0.5, 0.35)
      glow(cx, cy, 690, lime, 0.82, 0.027)
      glow(cx, cy, 110, fog, 0.85)
    })
    map.colorSpace = T.NoColorSpace
    return map
  }
  const air = new T.ShaderMaterial({
    transparent: true,
    depthTest: false,
    depthWrite: false,
    toneMapped: false,
    uniforms: {
      junction: { value: null },
      phase: { value: 0 },
      strength: { value: 0 },
      mode: { value: 0 },
      sensor: { value: portrait ? new T.Vector2(1, height / width) : new T.Vector2(1.77778, 1) }
    },
    vertexShader: `
      varying vec2 v;
      void main(){ v=uv;gl_Position=vec4(position.xy*2.,0.,1.); }
    `,
    fragmentShader: `
      varying vec2 v;
      uniform float phase, strength, mode;
      uniform vec2 sensor;
      uniform sampler2D junction;
      float hash(vec2 q) {
        vec3 n=fract(vec3(q.xyx)*vec3(.1031,.1030,.0973));
        n+=dot(n,n.yzx+33.33);
        return fract((n.x+n.y)*n.z);
      }
      float noise(vec2 p){
        vec2 u=fract(p),i=floor(p);u=u*u*(3.-2.*u);
        return mix(mix(hash(i),hash(i+vec2(1.,0.)),u.x),
                   mix(hash(i+vec2(0.,1.)),hash(i+1.),u.x),u.y);
      }
      void main(){
        vec2 q=(v-.5)*sensor;
        float r=length(q);
        if(mode < .5){
          vec2 uv=q*(7.-5.8*phase)+vec2(3.7+phase*.8,7.);
          float n=.55*noise(uv)+.25*noise(uv*2.13)+.13*noise(uv*4.43)+.07*noise(uv*9.2);
          float a=1.-smoothstep(.04,.85,phase*1.43-.36*r-.84*(n-.5));
          vec3 fog=vec3(198.,217.,247.)/255.+(.23*(n-.5)+.1*r)*min(1.,phase*5.);
          gl_FragColor=vec4(fog,mix(a,1.,1.-smoothstep(.0,.16,phase))*strength);
        }else if(mode < 1.5){
          vec3 col=vec3(17.,11.,33.)/255.;
          float center=sensor.x==1. ? .11*sensor.y : .148;
          float d=length((q-vec2(0.,center))*vec2(.93,1.43));
          col=mix(col,vec3(.478,.341,.859),.42*max(0.,1.-d));
          d=length((q-vec2(0.,center-.054))*vec2(1.33,4.02));
          col=mix(col,vec3(.741,.666,1.),.14*max(0.,1.-d));
          gl_FragColor=vec4(col,strength);
        }else if(mode < 2.5) {
          gl_FragColor=vec4(texture2D(junction,(v-.5)*(1.-.22*(1.-phase))+.5).rgb,strength);
        }else{
          vec3 col=vec3(8.,6.,21.)/255.+vec3(.06,.025,.135)*exp(-r*3.4);
          for(int j=0;j<3;j++){
            vec2 pt=q*(52.+float(j)*33.)*(1.-phase*(.18+.11*float(j)));
            vec2 cell=floor(pt);
            float h=hash(cell+float(j)*3.4);
            vec2 d=fract(pt)-vec2(.2+.6*hash(cell),.2+.6*hash(cell+23.));
            col+=mix(vec3(.77,.7,1.),vec3(.76,.96,.24),step(.94,h))
                *step(.973,h)*exp(-dot(d,d)*240.)*(.36+.27*float(j));
          }
          gl_FragColor=vec4(col,strength);
        }
      }
    `
  })
  const screen = obj(plane, air)
  screen.frustumCulled = false
  screen.renderOrder = 900
  const orbitKey = new T.DirectionalLight(0xfff9e1, 2.1)
  const orbitRim = new T.DirectionalLight(0xbdafff, 3.1)
  orbitKey.position.set(-5, 6, 7)
  orbitRim.position.set(4, 3, -4)
  const orbitHemi = new T.HemisphereLight(0xe3eeff, 0xaebfff, 1.38)
  scene.add(orbitKey, orbitRim, orbitHemi)
  foreground.add(orbitKey.clone(), orbitRim.clone(), orbitHemi.clone())

  const seal = obj(
    plane,
    base(0xffffff, {
      map: tex(128, 512, (ctx, w, h) => {
        ctx.fillStyle = '#d4ff4b'
        ctx.fillRect(0, 0, w, h)
        ctx.fillStyle = '#1a1722'
        for (let y = 0; y < h; y += 82) {
          ctx.beginPath()
          ctx.moveTo(13, y + 46)
          ctx.lineTo(64, y + 16)
          ctx.lineTo(115, y + 46)
          ctx.lineTo(115, y + 66)
          ctx.lineTo(64, y + 36)
          ctx.lineTo(13, y + 66)
          ctx.fill()
        }
      })
    }),
    0,
    0.755,
    0,
    parcel
  )
  seal.rotation.x = -Pi / 2
  const clamp = obj(block, steel, 0, 0, 0, parcel)
  clamp.scale.set(0.58, 0.11, 0.132)
  const edgeGlow = obj(block, signal, 0, 0.36, 0.52, clamp)
  edgeGlow.scale.set(0.88, 0.16, 0.08)
  const pose = new T.Quaternion(),
    local = new T.Quaternion(),
    angles = new T.Euler()
  const near = new T.Vector3()
  const setParent = (o, parent) => {
    if (o.parent !== parent) parent.add(o)
  }
  function render(p, back = false) {
    const e = (a, b) => sat((p - a) / (b - a)),
      k = (a, b) => s(e(a, b))
    const exit = back ? k(0.76, 0.923) : 0
    const lift = back ? k(0.626, 0.848) : 0
    const impact = back ? 0 : e(0.408, 0.538)
    const spring = sin(impact * Pi * 3) * pow(1 - impact, 2)
    const flight = back ? k(0.64, 0.978) : pow(1 - e(0, 0.427), 1.72)
    const z = back ? flight * 29 : flight * 32
    const x = back ? -sin(flight * Pi * 1.8) * 0.63 : 1.23 * sin(flight * 5.2) * Math.sqrt(flight)
    const descend = back ? lift : 1 - k(0.19, 0.423)
    const py = diskTop + 0.741 + descend * (1.7 + 0.26 * sin(flight * 5)) - 0.124 * spring
    const open = back ? 1 - k(0.44, 0.57) : k(0.455, 0.619)
    const dive = back ? 0 : k(0.595, 0.843)
    const race = back ? 0 : pow(e(0.685, 1), 1.64)
    const snap = back ? sin(Pi * e(0.556, 0.642)) : 0
    const cameraZ = back
      ? z + 7.78 - 3.39 * k(0.132, 0.54) + 1.4 * k(0.6, 0.8) + 1.097 * exit
      : z + 4.62 + 1.72 * sin(Pi * e(0.04, 0.461)) - 0.44 * k(0.41, 0.583) - 16.82 * race
    if (back) {
      cam.position.set(
        (1.19 - 1.61 * k(0.048, 0.56) - 1.05 * sin(Pi * flight)) * (1 - exit),
        mix(3.48 + 1.6 * k(0.124, 0.55) - 2.74 * lift, py, exit),
        cameraZ
      )
      const fanLift = portrait ? Math.min(1.4, 0.79 / portraitAspect) : 1.29
      cam.lookAt(x, py + fanLift * (1 - k(0.19, 0.495)) + 0.31 * (1 - exit), z)
      cam.rotateZ((0.048 * sin(7 * p) - 0.242 * flight) * (1 - exit))
      cam.fov = 43 + 5 * k(0.1, 0.51) + 10 * k(0.65, 0.81) - 20 * exit
    } else {
      cam.position.set(
        (-1.45 * sin(p * 6) - 0.46) * (1 - dive),
        mix(py + 0.69 + 1.94 * k(0.07, 0.524) + 0.112 * sin(p * 16), 3.57, dive),
        cameraZ
      )
      cam.lookAt(x * 0.8, mix(py + 0.38 + 0.18 * k(0.4, 0.57), 3.57, dive), mix(z, -5, dive) - race * 17)
      cam.rotateZ(0.157 * sin(10 * p + 1) * (1 - k(0.205, 0.526)) + 0.046 * sin(p * 12) - 0.275 * sin(dive * Pi))
      cam.fov = 56 + 6 * sin(Pi * e(0, 0.32)) - 9 * k(0.21, 0.55) + 21 * dive - 18 * k(0.9, 1)
    }
    if (portrait) {
      // Keep a fixed span in world units around the parcel through the crane
      // move, then let the lens open into the vent or lock onto the globe.
      const span = back
        ? 4.79 + 0.43 * open + 0.72 * (1 - k(0.15, 0.47)) + 0.43 * lift
        : 4.82 + 0.44 * open + 0.54 * (1 - k(0.06, 0.39))
      const distance = Math.hypot(cam.position.x - x, cam.position.y - py, cameraZ - z)
      const plane = span / (2 * distance)
      const lens = back ? mix(plane, Math.tan((19 * Pi) / 180), exit) : mix(plane, 0.66 - 0.18 * k(0.88, 1), dive)
      cam.fov = T.MathUtils.radToDeg(2 * Math.atan(lens / portraitAspect))
      // Lift the optical axis on long phones so the vent clears the captions.
      const shift = back ? 0 : 0.066 * k(0.2, 0.46) * (1 - dive) * sat((0.72 - portraitAspect) / 0.2)
      cam.setViewOffset(portraitAspect, 1, 0, -shift, portraitAspect, 1)
    } else cam.updateProjectionMatrix()
    cam.updateMatrixWorld()
    const space = back ? k(0.8, 0.93) : k(0.902, 0.976)
    const overlay = back ? (p < 0.2 ? 1 - k(0, 0.152) : space) : p < 0.3 ? 1 - k(0.171, 0.23) : space
    if (!back && !air.uniforms.junction.value) air.uniforms.junction.value = approach()
    screen.visible = overlay > 0
    air.uniforms.mode.value = back ? (p < 0.2 ? 1 : 3) : p < 0.3 ? 0 : 2
    air.uniforms.strength.value = overlay
    air.uniforms.phase.value = back ? e(0.8, 1) : p < 0.3 ? e(0, 0.206) : e(0.895, 1)

    gate.visible = support.visible = !back
    portalGlow.visible = !back
    portalGlow.material.opacity = 0.13 + 0.38 * k(0.55, 0.81)
    gate.rotation.z = -0.37 + 0.29 * sin(4.6 * p) + 0.54 * dive
    for (const { slat, width, side, i } of shutters) {
      const gap = k(0.771 + 0.003 * Math.abs(i), 0.886 + 0.003 * Math.abs(i))
      slat.position.x = side * width * (0.5 + 0.5 * gap)
      slat.scale.set(width * (1 - gap), 0.086, 0.128)
      slat.visible = gap < 0.995
    }

    // Let the orbit key and rim take over while still within the racks.
    const outside = back ? k(0.69, 0.8) : 0
    key.intensity = 2.72 * (1 - outside)
    fill.intensity = 1.4 * (1 - outside)
    rim.intensity = 32 * (1 - outside)
    hemi.intensity = 1.42 * (1 - outside)
    orbitKey.intensity = 2.1 * outside
    orbitRim.intensity = 3.1 * outside
    orbitHemi.intensity = 1.38 * outside
    const flying = back && p >= 0.8
    setParent(parcel, flying ? foreground : scene)
    parcel.position.set(x, py, z)
    parcel.scale.set(1 + 0.054 * spring, 1 - 0.131 * spring - 0.032 * snap, 1 + 0.054 * spring)
    parcel.rotation.order = 'YXZ'
    parcel.rotation.set(
      0.41 * sin(5 * flight) * flight,
      -0.413 + 1.36 * flight * (back ? -1 : 1),
      0.49 * sin(flight * 5.7) * flight + 0.043 * spring
    )
    if (back) {
      pose.copy(cam.quaternion).multiply(local.setFromEuler(angles.set(-0.34, -0.52, 0.12, 'YXZ')))
      parcel.quaternion.slerp(pose, exit)
      if (exit > 0) parcel.scale.setScalar(mix(1, cam.position.distanceTo(parcel.position) * 0.14520265, exit))
    }
    parcel.userData.open(open)
    const tape = back ? k(0.566, 0.63) : 0
    seal.visible = back && tape > 0
    seal.scale.set(0.456, 1.597 * tape, 1)
    seal.position.z = -0.799 * (1 - tape)
    clamp.visible = back && p > 0.545 && p < 0.659
    clamp.position.set(0, 0.813 + 0.4 * (1 - k(0.545, 0.566)) + 0.18 * k(0.63, 0.659), -0.799 + 1.598 * tape)
    clamp.scale.y = 0.11 * (k(0.545, 0.561) - k(0.635, 0.659))

    rim.position.set(x - 1.9, py + 2, z - 2.2)
    const hit = back ? k(0.61, 0.745) : k(0.409, 0.615)
    pulse.scale.setScalar(0.96 + 2.51 * hit)
    pulse.material.opacity = sin(Pi * hit) * 0.91
    under.material.opacity = 0.21 + 0.28 * open
    bounce.material.opacity = 0.39 * open + 0.47 * sin(Pi * hit)
    contact.material.opacity = 0.83 * (1 - descend)
    contact.scale.set(1.49, 1.04, 1)
    const wind = back ? k(0.64, 0.83) * (1 - exit) : 1 - k(0.22, 0.41) + dive
    for (const { m, x, y, z } of streaks) {
      m.visible = wind > 0.002
      if (!m.visible) continue
      const fz = cameraZ - 19 + ((z + 4 + (back ? -1 : 1) * p * 3.52) % 1) * 19
      m.position.set(x, 3.29 + y * 0.81, fz)
      m.scale.set(0.006 * wind, 0.008 * wind, (1.2 + 2 * z) * wind)
    }

    if (back && !cards && parcel.userData.cats?.length >= 4) createCards()
    let peek = 0
    inside.color.setHex(lime)
    if (cards)
      cards.forEach((m, i) => {
        const a = i - 1.5,
          r = back ? e(0.068 + 0.052 * i, 0.324 + 0.05 * i) : 1
        m.visible = r < 0.999
        if (!m.visible) return
        setParent(m, p < 0.155 ? foreground : scene)
        // Pull the tickets above the aperture before dropping them. The
        // trajectory clears the near flap even as the camera cranes up.
        const g = s(sat(r / 0.75))
        const fall = s(sat((r - 0.49) / 0.51))
        const distance = portrait ? cam.position.distanceTo(parcel.position) * 0.84 : 6.16
        const px = (distance * Math.tan((Pi * cam.fov) / 360)) / (height / 2)
        const ticket = tickets[i]
        near
          .set((ticket.x - width / 2) * px, (height / 2 - ticket.y) * px, -distance)
          .applyQuaternion(cam.quaternion)
          .add(cam.position)
        m.position.copy(near).lerp(parcel.position, g)
        m.position.y = mix(near.y + ticketLift * sin(Pi * r), py + 0.12, fall)
        m.quaternion.copy(cam.quaternion)
        m.rotateZ(ticket.spin)
        pose.copy(parcel.quaternion).multiply(local.setFromEuler(angles.set(-Pi / 2, 0, 0.06 * a)))
        m.quaternion.slerp(pose, s(sat((r - 0.3) / 0.65)))
        const size = mix(px * ticket.width, 0.95, g) * (1 + 0.1 * sin(Pi * r))
        m.scale.set(size, (size * 622) / 512, 1)
        const light = sin(Pi * e(0.205 + 0.049 * i, 0.324 + 0.05 * i))
        inside.color.lerp(m.userData.tint, 0.64 * light)
        peek += light
      })

    const emit = back ? 0 : e(0.543, 0.824)
    for (const { m, a, rad, delay, kind, rnd } of packets) {
      const q = sat((emit - delay) * 2.23)
      m.visible = q > 0 && q < 1
      if (!m.visible) continue
      const d = rad * (0.34 + 0.9 * sin(Pi * q)) * (1 - 0.76 * q),
        v = sin(a + q * 4),
        w = cos(a + q * 4)
      m.position.set(v * d, 1.85 + 1.72 * q + 1.43 * sin(Pi * q) + w * d * 0.43, w * d * (1 - q) - 4.88 * q * q)
      if (kind === 0) {
        m.quaternion.copy(cam.quaternion)
        m.rotateZ((rnd - 0.5) * q * 1.19)
        const size = (0.29 + 0.39 * sin(q * Pi)) * (0.7 + rnd * 0.44)
        m.scale.set(size, 0.28 * size, 1)
      } else {
        const wide = (kind === 1 ? 0.012 : 0.041) * (0.5 + rnd)
        m.scale.set(wide, kind === 1 ? 0.23 + rnd * 0.44 : 0.066, wide)
        m.rotation.set(-q * 1.72, a * 0.01, -v * rad * 0.42)
      }
    }
    inside.position.set(x, py + 0.79, z)
    inside.intensity = open * (2 + peek * 2.6)
    flare.material.color.copy(inside.color)
    const glow = back ? 0.28 * peek + 0.35 * snap : 0.54 * sin(Pi * emit)
    flare.material.opacity = glow
    star.material.opacity = glow * 0.78
    flare.position.set(x, py + 0.88, z + 0.02)
    star.position.set(x, py + 0.88, z + 0.06)
    flare.scale.set(4, 2.25, 1)
    star.scale.set(6, 0.23, 1)
    renderer.render(scene, cam)
    if (flying || (back && p < 0.155)) {
      const clear = renderer.autoClear
      try {
        renderer.autoClear = false
        renderer.clearDepth()
        renderer.render(foreground, cam)
      } finally {
        renderer.autoClear = clear
      }
    }
  }
  return {
    render,
    prepare(warmScene) {
      air.uniforms.junction.value ??= approach()
      warmScene(scene, cam)
    }
  }
}

// Motion set • server aisle, dock and vector launch
export function makeServer(T, renderer, parcel, portraitAspect = 0) {
  const scene = new T.Scene(),
    cam = new T.PerspectiveCamera(51, portraitAspect || 16 / 9, 0.04, 145),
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
    let kind = i < 42 ? 0 : i < 98 ? 1 : 2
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
  const cone = obj(
    new T.CylinderGeometry(1.6, 0.51, 1, 32, 1, true),
    base(0xc7ff6a, { ...additive, opacity: 0.17, side: T.DoubleSide })
  )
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
        k.fillStyle = '#17171d'
        k.font = 'bold 54px monospace'
        k.fillText('0' + (i + 1), 26, 595)
        for (let j = 0; j < 45; j++) if (j % 3) k.fillRect(268 + j * 4.9, 555, 1 + rand() * 3.5, 38)
      })
      return obj(plane, base(0xfdfbff, { map: texCard, alphaTest: 0.5, side: T.DoubleSide }))
    })
  }
  function render(p, back = false) {
    let e = (a, b) => sat((p - a) / (b - a)),
      k = (a, b) => s(e(a, b))
    const t = back ? 1 - p : p
    const ramp = back ? k(0.625, 0.995) : 1 - k(0, 0.52)
    let z = back ? ramp * 28 : 31.5 * pow(1 - e(0, 0.538), 1.77)
    let descend = back ? k(0.64, 0.87) : 1 - k(0.28, 0.535)
    let roll = back ? e(0.65, 1) : 1 - e(0, 0.568)
    let droop = back ? 0 : Math.sin(e(0.521, 0.607) * Math.PI)
    let x = back ? Math.sin(ramp * 5) * 0.75 - 0.35 * ramp : 1.24 * Math.sin(roll * 4.9) * roll
    const py = diskTop + 0.745 + descend * (1.64 + 0.33 * Math.sin(roll * 4.6)) - 0.047 * droop
    let entering = back ? 0 : 1 - k(0, 0.24),
      leaving = back ? k(0.78, 1) : 0
    let opening = back ? 1 - k(0.405, 0.644) : k(0.587, 0.763)
    parcel.position.set(x, py, z)
    parcel.scale.set(1 + 0.035 * droop, 1 - 0.072 * droop, 1 + 0.035 * droop)
    parcel.rotation.order = 'YXZ'
    parcel.rotation.set(
      0.008 * opening + roll * (0.1 + 0.45 * Math.sin(roll * 5)),
      -0.23 - 0.23 * Math.sin(t * 3.2) + roll * (back ? -1 : 1) * 1.26,
      -0.019 * opening + roll * 0.65 * Math.sin(roll * 4.4)
    )
    if (entering > 0) {
      parcel.rotation.y += entering * -1.51
      parcel.rotation.z += entering * 0.68
      parcel.rotation.x -= entering * 0.01
    }
    if (leaving > 0) {
      parcel.rotation.y += leaving * 1.01
      parcel.rotation.x -= leaving * 0.15
      parcel.rotation.z += leaving * 0.51
    }
    parcel.userData.open(opening)
    rim.position.set(x - 1.9, py + 2, z - 2.2)
    let bx = back
      ? Math.sin(1.13 - p * 2.65) * 1.24 * (1 - ramp)
      : (-1.6 * Math.sin(p * 5.3) - 0.47) * (1 - k(0.63, 0.945))
    let by = back
      ? 3.66 + 1.69 * k(0.21, 0.57) - 2.7 * k(0.64, 0.95)
      : py + 1.74 + 1.47 * k(0.421, 0.775) + 0.13 * Math.sin(p * A * 2.2)
    const dash = back ? 0 : k(0.766, 1)
    let cz
    if (back) {
      let accel = pow(e(0.61, 1), 2)
      cz = z + 6.95 - 2.52 * k(0.18, 0.59) + 1.44 * k(0.57, 0.75) - 2.24 * pow(e(0.827, 1), 2.1)
      cam.position.set(bx + x * 0.27 - 0.63 * leaving, by - 0.02 * leaving, cz)
      if (!portraitAspect) {
        cam.fov = 43 + 4 * k(0.15, 0.55) + 16 * k(0.65, 0.85) - 8 * k(0.85, 1)
        cam.lookAt(x * (0.78 + 0.22 * leaving), py + 1.24 * (1 - k(0.17, 0.56)) + 0.28 - 0.33 * accel, z)
      }
    } else {
      cz = z + 5.1 - 1.9 * entering + 1.42 * Math.sin(Math.PI * e(0, 0.62)) - 0.85 * k(0.48, 0.72)
      cz -= (portraitAspect ? 1.54 : 3.86) * dash
      cam.position.set(bx - 0.73 * entering, by - 0.93 * dash - 1.52 * entering, cz)
      if (!portraitAspect) {
        cam.fov = 51 + 11 * roll - 3 * k(0.44, 0.72) + 18 * dash
        cam.lookAt(x * (0.7 + 0.3 * entering), py + 0.22 * (1 - entering) + 0.39 * k(0.46, 0.71) + 0.84 * dash, z)
      }
    }
    if (portraitAspect) {
      // Track the parcel with a horizontal field of view. Shifting the lens
      // leaves space for the fan above it without tipping the aisle upwards.
      const fan = back ? 1 - k(0.215, 0.52) : 0
      const docked = back ? 1 - k(0.63, 0.86) : k(0.31, 0.65)
      const width = 4.72 + 0.52 * roll + 0.36 * opening + 1.32 * fan + 0.32 * (dash - entering - leaving)
      const centre = 0.5 + 0.086 * docked + fan * (Math.min(0.68, 0.382 + 0.42 * portraitAspect) - 0.586)
      const offset = -0.04 * entering - 0.024 * leaving + 0.011 * fan - 0.055 * dash
      cam.lookAt(x, py + 0.34 * dash, z)
      const distance = cam.position.distanceTo(parcel.position)
      cam.fov = (360 / Math.PI) * Math.atan(width / (2 * distance * portraitAspect))
      cam.setViewOffset(portraitAspect, 1, offset * portraitAspect, 0.5 - centre, portraitAspect, 1)
    } else cam.updateProjectionMatrix()
    cam.rotateZ(
      back
        ? 0.062 * Math.sin(p * 7.62) - ramp * 0.24
        : 0.18 * roll * Math.sin(p * 10 + 1.5) + 0.048 * Math.sin(p * 11) - 0.36 * dash
    )
    cam.updateMatrixWorld()
    const hit = back ? k(0.645, 0.76) : k(0.514, 0.785)
    pulse.scale.setScalar(0.96 + 2.51 * hit)
    pulse.material.opacity = Math.sin(Math.PI * hit) * 0.94
    under.material.opacity = 0.24 + 0.28 * opening
    bounce.material.opacity = 0.42 * opening + 0.5 * Math.sin(Math.PI * hit)
    contact.material.opacity = 0.83 * (1 - descend)
    contact.scale.set(1.49, 1.04, 1)
    let flash = back ? 0 : k(0.673, 0.804),
      wind = back ? k(0.64, 0.863) : 1 - k(0.26, 0.555)
    for (let { m, x, y, z } of streaks) {
      m.visible = wind > 0.002
      if (!m.visible) continue
      let fz = cz - 19 + ((z + 4 + (back ? -1 : 1) * p * 3.52) % 1) * 19
      m.position.set(x, 3.29 + y * 0.81, fz)
      m.scale.set(0.006 * wind, 0.008 * wind, (1.2 + 2 * z) * wind)
    }
    if (back && !cards && parcel.userData.cats?.length >= 4) createCards()
    if (cards)
      cards.forEach((m, i) => {
        const a = i - 1.5,
          r = back ? e(0.06 + 0.049 * i, 0.354 + 0.048 * i) : 1,
          g = r * r * (2 - r)
        m.visible = back && r < 0.995
        if (!m.visible) return
        const scale = 1.48 * (1 - 0.95 * g)
        m.position.set(
          (a * 1.61 - 0.05) * (1 - g),
          1.4 + (2.54 - 0.12 * a * a) * (1 - g) + 0.33 * Math.sin(Math.PI * r),
          (0.23 - 0.28 * a * a - 0.2 * a) * (1 - g)
        )
        m.scale.set(scale, (scale * 622) / 512, 1)
        m.rotation.set(-g * 1.22 - 0.17, 0.16 - 0.14 * a - 0.6 * g, -a * 0.13 + g * a * 0.58)
        if (portraitAspect) {
          m.position.x = a * 1.26 * (1 - g)
          m.position.y -= 0.4 * sat((portraitAspect - 0.62) / 0.32) * (1 - g)
          m.scale.multiplyScalar(0.83)
        }
      })
    const emission = back ? 0 : e(0.68, 0.989)
    for (let { m, a, rad, delay, kind, rnd } of packets) {
      const q = sat((emission - delay) * 1.62)
      m.visible = q > 0
      if (!m.visible) continue
      let d = rad * (0.63 + q * 3.03),
        v = Math.sin(a),
        w = Math.cos(a)
      m.position.set(v * d, 1.78 + q * (5.44 - 2.27 * rad), w * d + 1.47 * q)
      if (kind === 0) {
        m.quaternion.copy(cam.quaternion)
        m.rotateZ(q * (rnd - 0.5) * 1.84)
        m.scale.set((0.57 + q * 0.67) * (0.67 + rnd * 0.75), 0.241 + q * 0.166, 1)
      } else {
        const wide = (kind === 1 ? 0.014 : 0.043) * (0.5 + rnd)
        m.scale.set(wide, kind === 1 ? 0.54 + rnd * 0.87 : 0.074, wide)
        m.rotation.set((w * rad + 0.52) * 0.65, a * 0.01, -v * rad * 0.68)
      }
    }
    let h = flash * 5.5
    cone.visible = h > 0.03
    cone.position.y = 2.12 + h / 2
    cone.scale.y = h
    cone.material.opacity = flash * 0.085
    inside.position.set(x, py + 1, z)
    inside.intensity = opening * (2.24 + flash * 3.7)
    const ld = back ? 0.7 * Math.sin(k(0.12, 0.587) * Math.PI) : flash * 0.74
    flare.material.opacity = ld * (1 + 0.36 * k(0.815, 0.923))
    star.material.opacity = ld * 0.82
    flare.position.y = 1.98 + flash * 1.28
    star.position.y = flare.position.y
    flare.scale.set(4 + flash * 1.93, 3 + flash * 1.4, 1)
    const dataGradient = k(0.92, 1)
    if (!back && dataGradient > 0) {
      flare.material.opacity += 2.8 * dataGradient
      star.material.opacity += 0.6 * dataGradient
    }
    renderer.render(scene, cam)
  }
  return { render }
}

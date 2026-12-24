// The sorter and the receiving server share this camera-space pose at 16.60.
export function ticketPose(i, portraitAspect = 0) {
  const q = i - 1.5
  return {
    x: portraitAspect ? 540 + q * 241 : 960 + q * 311,
    y: portraitAspect ? (0.39 * 1080) / portraitAspect + (q * q - 1.25) * 39 : 344 + q * q * 52,
    width: portraitAspect ? 219 : 283,
    spin: -q * 0.13
  }
}

// Local time runs from 0 to 6.90. Positions use focal-plane pixels.
export function makeScan({
  portraitAspect = 0,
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
}) {
  const { sin, cos, min, max, PI } = Math,
    TAU = PI * 2
  const n = pics.length,
    count = data.count,
    total = data.total,
    chopper = data.chopper === true
  const portrait = portraitAspect > 0
  const width = portrait ? 1080 : 1920,
    height = portrait ? 1080 / portraitAspect : 1080,
    cx = width / 2,
    cy = height / 2
  const compact = portrait && height < 1570
  const galaxyScale = portrait ? min(0.878, height / 2110) : 1
  const galaxyY = portrait ? height * 0.634 : cy
  const tickets = Array.from({ length: 4 }, (_, i) => ticketPose(i, portraitAspect))
  const cols = portrait
    ? n <= 6
      ? 2
      : n <= 12
        ? 3
        : n <= 15 && !compact
          ? 3
          : compact && n > 16
            ? 5
            : 4
    : n <= 4
      ? 2
      : n <= 6 || n === 9
        ? 3
        : n <= 12 || n === 16
          ? 4
          : 5
  const rows = Math.ceil(n / cols),
    step = portrait ? min(980 / cols, 460) : min(1695 / cols, 816 / (rows * 0.602), 624)
  const stepY = portrait ? min(step * 1.17, (height * 0.593) / rows) : step * 0.602
  const gridY = portrait ? height * 0.068 : 72
  const faceW = portrait ? 512 : 716,
    faceH = portrait ? Math.round((faceW * stepY) / step) : 410,
    badgeSize = portrait ? 1.21 : 1
  const tileCols = portrait ? (height > 2110 ? 5 : height > 1610 ? 6 : height > 1230 ? 8 : 10) : 10
  const tileRows = Math.ceil(100 / tileCols),
    tileWidth = portrait ? 943 / tileCols : 162,
    tileHeight = portrait ? min(87, (height * 0.582) / tileRows) : 86,
    tileCentre = portrait ? gridY : 66
  function pos(i) {
    const row = Math.floor(i / cols),
      len = min(cols, n - row * cols)
    return [((i % cols) - (len - 1) / 2) * step, (row - (rows - 1) / 2) * stepY + gridY]
  }
  function memes(value) {
    const last = value % 10,
      teens = value % 100
    return teens >= 11 && teens <= 14 ? 'мемов' : last === 1 ? 'мем' : last >= 2 && last <= 4 ? 'мема' : 'мемов'
  }
  const number = (value) => value.toLocaleString('ru-RU')
  // The request only exposes final order. This deck is a staging layout, never a prior rank.
  const deck = Array.from({ length: n }, (_, j) => j).sort((a, b) => rand(18 + a) - rand(18 + b))
  const [u, v] = pos(3)
  const start = deck.reduce((best, _, i) => {
    const [x, y] = pos(i),
      [bx, by] = pos(best)
    return (x - u) ** 2 + (y - v) ** 2 > (bx - u) ** 2 + (by - v) ** 2 ? i : best
  }, 0)
  const hero = deck.indexOf(3)
  ;[deck[start], deck[hero]] = [deck[hero], deck[start]]
  const focal = 540 / Math.tan((43 * PI) / 360)
  const scene = new T.Scene(),
    cam = new T.PerspectiveCamera(portrait ? (360 * Math.atan(cy / focal)) / PI : 43, width / height, 1, 9000)
  cam.position.z = focal
  // One particle per indexed meme. Positions within the spiral are illustrative:
  // the search response supplies the size and ranked hits, not the full vectors.
  const stars = new Float32Array(3 * count)
  const seeds = new Float32Array(3 * count)
  for (let i = 0; i < count; i++) {
    const a = i * 9 + 876,
      radius = 13 + 600 * rand(a) ** 0.72
    const scatter = rand(a + 1) + rand(a + 2) + rand(a + 3) - 1.5
    const arm = ((i % 3) * TAU) / 3 + Math.log(1 + radius / 198) * 3.53
    stars[3 * i] = radius
    stars[3 * i + 1] = arm + scatter * (rand(a + 4) < 0.82 ? 0.166 : 2.7)
    stars[3 * i + 2] = (rand(a + 5) + rand(a + 6) - 1) * (27 + 38 * (1 - radius / 625))
    seeds[3 * i] = rand(a + 7)
    seeds[3 * i + 1] = rand(a + 8)
    seeds[3 * i + 2] = i % 100
  }
  const geo = new T.BufferGeometry()
  geo.setAttribute('position', new T.BufferAttribute(stars, 3))
  geo.setAttribute('seed', new T.BufferAttribute(seeds, 3))
  const tGalaxy = { value: 0 },
    offset = { value: 0 },
    drop = { value: 0 }
  const dust = new T.Points(
    geo,
    new T.ShaderMaterial({
      transparent: true,
      depthTest: false,
      depthWrite: false,
      blending: T.AdditiveBlending,
      toneMapped: false,
      uniforms: {
        t: tGalaxy,
        offset,
        drop,
        galaxyScale: { value: galaxyScale },
        grid: { value: new T.Vector4(tileCols, tileRows, tileWidth, tileHeight) },
        tileCentre: { value: tileCentre },
        px: { value: renderer.domElement.height / height }
      },
      vertexShader: `
      uniform float t, px, offset, drop, galaxyScale, tileCentre;
      uniform vec4 grid;
      attribute vec3 seed;
      varying vec4 tint;
      mat2 rot(float a){return mat2(cos(a),sin(a),-sin(a),cos(a));}
      void main(){
        float r = position.x;
        float open = smoothstep(.025,.86,t);
        float wind = smoothstep(2.05,2.68,t);
        float pull = smoothstep(2.02+.13*seed.x,2.59+.09*seed.y,t);
        float gather = smoothstep(2.63,2.98,t);
        float front = (t-1.44)*918.-r;
        float wave = 1.-smoothstep(0.,55.,abs(front));
        float alive = step(.837,seed.y);
        float snuff = smoothstep(3.,156.,front);
        float fire = smoothstep(-26.,23.,front);
        float angle = position.y+t*(.46+75./(r+420.))+.89*(1.-open)+wind*(4.+seed.x);
        float radial = r*(1.+1.4*pow(1.-open,2.))*(1.-.993*pull);
        vec3 p=vec3(radial*cos(angle),radial*sin(angle),position.z*(1.-pull));
        p.z += 83.*wave + (seed.x-.5)*334.*snuff*(1.-pull);
        p.yz=rot(1.29-.41*open-.55*smoothstep(1.33,2.4,t))*p.yz;
        p.xy=rot(.62-.18*t+wind*1.47)*p.xy;
        p.z*=.67;
        p*=galaxyScale;
        float row=floor(seed.z/grid.x);
        float cols=min(grid.x,100.-row*grid.x);
        vec3 aim=vec3((mod(seed.z,grid.x)-.5*(cols-1.))*grid.z,(.5*(grid.y-1.)-row)*grid.w-tileCentre,0.);
        p=mix(p,aim,gather);
        gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.);
        gl_Position.xy+=vec2(offset,drop)*gl_Position.w;
        float depth=clamp(1369./gl_Position.w,.39,2.);
        float hot=seed.x*seed.x*seed.x;
        vec3 lilac=mix(vec3(.31,.16,.93),vec3(.89,.83,1.),hot);
        vec3 lime=mix(vec3(.44,.82,.013),vec3(.87,1.,.23),seed.x);
        vec3 col=mix(lilac,lime,max(fire,step(.985,seed.y)));
        col+=vec3(.58,.72,.64)*wave;
        float a=(.32+.65*hot+.41*wave+.35*alive*fire);
        a*=1.-snuff*(1.-alive);
        a*=smoothstep(.05,.65,t)*(1.-smoothstep(2.89,3.09,t));
        a*=.88+.12*sin(13.*t+seed.y*72.);
        gl_PointSize=px*sqrt(galaxyScale)*(2.32+4.61*hot+wave*2.7+alive*fire*2.32)*depth;
        tint=vec4(col,a);
      }`,
      fragmentShader: `
      varying vec4 tint;
      void main(){
        vec2 v=gl_PointCoord*2.-1.;
        float g=clamp(1.-dot(v,v),0.,1.);
        gl_FragColor=vec4(tint.rgb,tint.a*g*g);
      }`
    })
  )
  dust.frustumCulled = false
  scene.add(dust)
  const plane = new T.PlaneGeometry(1, 1)
  function material(width, height, fn) {
    const cv = document.createElement('canvas')
    cv.width = width
    cv.height = height
    const b = cv.getContext('2d')
    fn(b, width, height)
    const tex = new T.CanvasTexture(cv)
    tex.colorSpace = T.SRGBColorSpace
    tex.anisotropy = 4
    return new T.MeshBasicMaterial({ map: tex, transparent: false, alphaTest: 0.38, toneMapped: false })
  }
  function bars(idx, active) {
    return material(416, 224, (b, w, h) => {
      const accent = active ? lime : idx % 3 === 1 ? '#b593ff' : '#8275bf',
        fg = active ? '#171920' : '#d0befb'
      b.beginPath()
      b.roundRect(1, 1, w - 2, h - 2, 33)
      b.fillStyle = active ? lime : '#241e3a'
      b.fill()
      b.strokeStyle = accent
      b.lineWidth = 7
      b.stroke()
      b.clip()
      for (let j = 0; j < 34; j++) {
        const h0 = 12 + rand(idx * 5 + j + 232) * 105
        b.fillStyle = j % 4 === 0 ? fg : active ? '#262433' : accent
        b.fillRect(25 + 11 * j, 96 - h0 / 2, 7, h0)
      }
      b.fillStyle = fg
      for (let i = 0; i < 9; i++) b.fillRect(25 + i * 27, 169, 11 + 12 * rand(idx * 91 + i), 13)
      b.fillRect(360, 165, 5, 28)
      b.fillRect(334, 177, 50, 5)
    })
  }
  const front = (j) =>
    material(faceW, faceH, (b, w, h) => {
      const accent = j === 3 ? lime : fog
      b.beginPath()
      b.roundRect(0, 0, w, h, 40)
      b.fillStyle = accent
      b.fill()
      b.save()
      b.beginPath()
      b.roundRect(9, 9, w - 18, h - 18, 33)
      b.clip()
      b.fillStyle = '#141420'
      b.fillRect(0, 0, w, h)
      const p = pics[j]
      const iw = p.naturalWidth || p.width,
        ih = p.naturalHeight || p.height
      const z = max(w / iw, h / ih)
      b.drawImage(p, (w - iw * z) / 2, (h - ih * z) / 2, iw * z, ih * z)
      if (portrait ? Math.abs(Math.log((iw * h) / (ih * w))) > 0.16 : iw / ih < 1.48 || iw / ih > 2.17) {
        b.fillStyle = '#1e1947aa'
        b.fillRect(0, 0, w, h)
        const contain = min(w / iw, h / ih)
        b.drawImage(p, (w - iw * contain) / 2, (h - ih * contain) / 2, iw * contain, ih * contain)
      }
      b.restore()
    })
  // A small separate texture lets the number appear only after sorting, without
  // uploading a second WebGL texture of every search result.
  function badge(j) {
    const mat = material(126, 92, (b, w, h) => {
      b.fillStyle = j < 4 ? lime : fog
      b.beginPath()
      b.roundRect(0, 0, w, h, [38, 0, 32, 0])
      b.fill()
      b.fillStyle = ink
      b.font = '900 63px Memdex'
      b.textAlign = 'center'
      b.fillText(String(j + 1).padStart(2, '0'), w / 2, 67)
    })
    const chip = new T.Mesh(plane, mat)
    chip.scale.set((126 * badgeSize) / faceW, (92 * badgeSize) / faceH, 1)
    chip.position.set(-0.5 + chip.scale.x / 2, 0.5 - chip.scale.y / 2, 1)
    chip.visible = false
    return chip
  }
  const muted = Array.from({ length: 16 }, (_, i) => bars(i + 1, false)),
    active = Array.from({ length: 16 }, (_, i) => bars(i + 1, true))
  const pass = pics.slice(0, 4).map((p, j) =>
    material(512, 622, (k) => {
      k.fillStyle = j % 2 ? '#d4ff4b' : '#fff'
      k.beginPath()
      k.roundRect(0, 0, 512, 622, 40)
      k.fill()
      k.save()
      k.beginPath()
      k.roundRect(12, 12, 488, 517, 31)
      k.clip()
      const iw = p.naturalWidth || p.width,
        ih = p.naturalHeight || p.height,
        sc = max(488 / iw, 517 / ih),
        w = sc * iw,
        h = sc * ih
      k.drawImage(p, 256 - w / 2, 270.5 - h / 2, w, h)
      k.restore()
      k.fillStyle = ink
      k.font = '800 54px Memdex'
      k.fillText('0' + (j + 1), 26, 595)
      for (let i = 0; i < 45; i++) if (i % 3) k.fillRect(268 + i * 4.9, 555, 1 + rand(i + 16) * 3.5, 38)
    })
  )
  // The abstract bar tiles illustrate the comparison, not a count of API results.
  const parts = [],
    occupied = new Set()
  for (let i = 0; i < 100; i++) {
    const m = new T.Mesh(plane, muted[i % 16])
    scene.add(m)
    const j = deck[i],
      part = { m, i, j }
    if (i < n) {
      const slot = Math.floor(((i + 0.5) * 20) / n),
        row = Math.floor(slot / 5),
        col = slot % 5
      part.cell = portrait
        ? Math.floor(((Math.floor(slot / 4) + 0.5) * Math.floor(100 / tileCols)) / 5) * tileCols +
          Math.round(((slot % 4) * (tileCols - 1)) / 3)
        : (row * 2 + 1 + (col % 2)) * 10 + col * 2 + (row % 2)
      occupied.add(part.cell)
      part.image = front(j)
      part.chip = badge(j)
      m.add(part.chip)
      part.from = pos(i)
      part.to = pos(j)
    }
    parts.push(part)
  }
  let k = n
  for (let i = 0; i < 100; i++) if (!occupied.has(i)) parts[k++].cell = i
  const sky = Array.from({ length: 560 }, (_, i) => ({
    x: rand(i + 81) * (width + 100) - 50,
    y: rand(i + 711) * (height + 60) - 30,
    size: rand(i + 124) * 2.4 + 0.5,
    bright: rand(i + 808)
  }))
  function backdrop(t, x, y) {
    const dim = s(t, 5.65, 5.87),
      end = s(t, 6.02, 6.83)
    full('#080615')
    glow(cx + 70, cy - 10, 1390, '#6931c7', (0.17 + 0.13 * s(t, 2.54, 3.14)) * (1 - 0.86 * dim))
    const enter = 1 - s(t, 0, 0.49),
      swirl = 1 - s(t, 0.32, 0.95)
    c.save()
    for (const star of sky) {
      const { size, bright } = star
      c.fillStyle = bright > 0.92 ? lime : bright > 0.66 ? fog : lav
      c.globalAlpha =
        (0.08 + bright * 0.59) *
        (0.78 + 0.22 * sin(t * 2 + star.x)) *
        (1 - 0.66 * s(t, 2.5, 3.4)) *
        (1 - 0.72 * dim)
      c.fillRect(star.x + (bright - 0.5) * 16 * t, star.y + size * t, size, size)
    }
    if (swirl > 0) {
      c.fillStyle = lime
      for (let i = 0; i < 368; i++) {
        const r = 20 + ((rand(i + 217) + t * 0.75) % 1) ** 1.65 * 1090
        const a = i * 2.39996 + r * 0.0008 + t * 0.49
        const size = (1 + 4 * rand(i + 1)) * (0.6 + r / 1550)
        c.globalAlpha = swirl * (0.19 + 0.7 * rand(i + 61))
        c.fillRect(cx + cos(a) * r, cy + sin(a) * r * 0.64, size, size)
      }
    }
    c.restore()
    if (enter > 0) {
      glow(cx, cy, 555, lime, 0.5 * enter, 0.35)
      glow(cx, cy, 690, lime, 0.82 * enter, 0.027)
      glow(cx, cy, 110, fog, 0.85 * enter)
    }
    if (t < 2.91) {
      const appear = s(t, 0.08, 0.73) * (1 - s(t, 2.13, 2.85))
      const size = 1 - 0.93 * s(t, 2.13, 2.69)
      obj(x, y, -0.52 + 0.18 * t, size * galaxyScale, appear, () => {
        glow(0, 0, 850, '#6439ec', 0.48, 0.76)
        glow(0, 0, 590, '#c38dff', 0.36, 0.55)
        glow(0, 0, 297, '#dfacff', 0.63, 0.49)
        glow(0, 0, 83, fog, 0.7, 0.63)
        glow(0, 0, 210, lime, 0.56 * s(t, 1.39, 1.53))
      })
      const shock = lin(t, 1.44, 2.3)
      if (shock > 0 && shock < 1) {
        obj(x, y, -0.52 + 0.18 * t, galaxyScale, (1 - shock ** 3) * 0.72, () => {
          c.scale(1, 0.69 + shock * 0.23)
          c.strokeStyle = lime
          for (const r of [shock * 793, shock * 785, shock * 750]) {
            c.lineWidth = r === shock * 793 ? 3.8 : 1.12
            c.beginPath()
            c.arc(0, 0, r, 0, TAU)
            c.stroke()
          }
        })
      }
    }
    if (end > 0) {
      full('#110b21', end)
      glow(cx, portrait ? height * 0.39 : 380, 1160, '#7a57db', 0.42 * end, 0.65)
      glow(cx, portrait ? height * 0.39 + 58 : 438, 814, '#bdaaff', 0.14 * end, 0.33)
    }
  }
  // The streak curls round the title before striking the galaxy's nucleus.
  function trail(at) {
    const q = sat((at - 0.09) / 1.35)
    if (portrait) {
      const arc = sin(q * PI)
      return [cx - 418 * arc * cos(q * PI * 0.92), mix(cy, galaxyY, q) + height * 0.257 * arc]
    }
    return [960 - 545 * sin(q * PI) + 310 * q * q * q, 540 + 387 * sin(q * PI) * Math.sqrt(q) * 1.28]
  }
  function strike(t, x, y) {
    if (t > 2.85) return
    const head = min(1.44, t)
    if (t < 1.74) {
      c.save()
      c.lineCap = 'round'
      c.globalCompositeOperation = 'lighter'
      for (let i = 0; i < 62; i++) {
        const at = head - i * 0.005,
          fade = (1 - i / 62) ** 1.28
        const [x0, y0] = trail(at),
          [x1, y1] = trail(at - 0.005)
        c.globalAlpha = fade * (1 - s(t, 1.44, 1.66))
        c.lineWidth = 3 + 9 * fade
        c.strokeStyle = lime
        c.beginPath()
        c.moveTo(x0, y0)
        c.lineTo(x1, y1)
        c.stroke()
        if (i % 2 === 0) {
          c.fillStyle = fog
          const w = rand(i + 8) * 5 + 1
          c.fillRect(x0 + (rand(i + 9) - 0.5) * i * 2, y0 + (rand(i + 10) - 0.5) * i * 2, w, w)
        }
      }
      c.restore()
      const [hx, hy] = trail(head)
      const energy = 1 - s(t, 1.46, 1.78)
      glow(hx, hy, 155, lime, 0.68 * energy)
      glow(hx, hy, 51, lime, energy)
      obj(hx, hy, 0, 1, energy, () => {
        c.fillStyle = fog
        c.beginPath()
        c.arc(0, 0, 11, 0, TAU)
        c.fill()
      })
    }
    const hit = s(t, 1.375, 1.445) * (1 - s(t, 1.445, 1.79))
    const pinch = s(t, 2.43, 2.67) * (1 - s(t, 2.67, 2.96))
    glow(x, y, 690, lime, 0.69 * hit, 0.024)
    glow(x, y, 258, lime, 0.66 * (hit + pinch))
    glow(x, y, 142, fog, 0.92 * (hit + pinch))
    glow(x, y, 1140, lime, 0.78 * pinch, 0.022)
  }
  // Damped oscillator at rest at t=0, blending the tiny final displacement to zero.
  function spring(progress) {
    const response = Math.exp(-6.3 * progress) * (cos(9.3 * progress) + (6.3 / 9.3) * sin(9.3 * progress))
    return 1 - response * (1 - s(progress, 0.72, 1))
  }
  function impact(x, y, phase, j) {
    const kick = sin(PI * phase)
    if (kick < 0.001) return
    glow(x, y, 538, j % 2 ? lime : lav, 0.55 * kick)
    glow(x, y, 637, lime, 0.55 * kick, 0.025)
    c.save()
    c.globalAlpha = 0.82 * kick
    for (let i = 0; i < 36; i++) {
      const a = TAU * rand(i + j * 37),
        d = 66 + phase * (151 + rand(i + 3) * 465)
      const end = d + kick * (32 + rand(i + 8) * 96)
      c.lineWidth = rand(i + 96) * 3.2 + 0.76
      c.strokeStyle = i % 3 === 0 ? fog : i % 3 === 1 ? lav : lime
      c.beginPath()
      c.moveTo(x + d * cos(a), y + d * sin(a))
      c.lineTo(x + end * cos(a), y + end * sin(a))
      c.stroke()
    }
    c.restore()
  }
  function cards(t) {
    const breath = s(t, 5.56, 5.87),
      launch = s(t, 6.02, 6.7)
    const skew = -0.106 + 0.15 * s(t, 2.89, 3.8) - 0.044 * s(t, 4.21, 5.44)
    const roll = 0.065 * (1 - s(t, 2.83, 3.89)) + 0.027 * sin(6 * t) * s(t, 4.13, 4.47) * (1 - s(t, 5.12, 5.6))
    const kick = s(t, 6.02, 6.1) * (1 - s(t, 6.1, 6.44))
    for (const { m, i, cell, j, image, chip, from, to } of parts) {
      const r = rand(i + 713),
        row = Math.floor(cell / tileCols),
        col = cell % tileCols
      const reveal = out(t, 2.835 + r * 0.134, 3.099 + r * 0.134)
      const sweep = lin(t, 3.15, 3.61) * (tileCols + 2) - 1
      const fade = s(t, 3.54 + r * 0.16, 4.08 + r * 0.16)
      if (reveal <= 0 || (i >= n && fade > 0.976) || (j >= 4 && launch > 0.645)) {
        m.visible = false
        continue
      }
      m.visible = true
      const expand = s(t, 2.63, 2.98)
      const rowLength = min(tileCols, 100 - row * tileCols)
      let x = (col - (rowLength - 1) / 2) * tileWidth * expand,
        y = ((row - (tileRows - 1) / 2) * tileHeight + tileCentre) * expand,
        z = 0
      let w = portrait ? tileWidth * 0.88 : 142,
        h = portrait ? tileHeight * 0.84 : 74,
        turn = (1 - reveal) * 1.23,
        tilt = 0,
        spin = (r - 0.5) * (1 - reveal)
      m.material = i < n && sweep > col ? active[i % 16] : muted[i % 16]
      if (i >= n) {
        x *= 1 + 2.1 * fade
        y += (y - tileCentre) * 2.22 * fade
        z = fade * (672 + 573 * r)
        turn += fade * 1.49
        spin += (r - 0.5) * 1.93 * fade
      } else {
        const pick = s(t, 3.575 + (0.124 * (row + col)) / 18, 4.132 + (0.081 * (row + col)) / 18)
        const hero = j === 3
        const shift = lin(t, 4.34 + 0.24 * r, 5.39 + 0.17 * r)
        const race = hero
          ? s(t, 4.33, 5.54)
          : portrait
            ? mix(out(shift, 0, 0.71), spring(shift), 0.36)
            : spring(shift)
        const arc = sin(PI * (hero ? race : min(1, shift * 1.38)))
        const side = s(t, 4.385 + 0.19 * r, 4.92 + 0.12 * r)
        const [x0, y0] = from,
          [x1, y1] = to
        const feature = portrait ? arc * (2 - arc) : arc * arc
        const drift = portrait ? 34 : 104
        x = mix(x, mix(x0, x1, race) + (hero ? -116 : drift * (r - 0.5)) * arc, pick)
        y = mix(y, mix(y0, y1, race) + (hero ? -63 : drift * (r - 0.5)) * arc, pick)
        z = 64 * sin(PI * pick)
        if (hero) {
          x = mix(x, -15, feature * (portrait ? 1 : 0.81))
          y = mix(y, portrait ? gridY : 68, feature)
          z += arc * (portrait ? min(741, 1155 - step * 1.87) : 566 - 0.9 * max(0, step - 388))
          turn += TAU * s(race, 0.04, 0.545)
          tilt = 0.18 * arc
          spin -= 0.21 * arc
        } else {
          turn += PI * side
          z += arc * (r - 0.61) * (portrait ? 81 : 277)
          spin += arc * 0.31 * (r - 0.5)
        }
        turn += PI * pick
        spin += pick * (1 - race) * 0.16 * (r - 0.5)
        if (pick > 0.5) m.material = image
        chip.visible = s(t, 5.328 + j * 0.006, 5.47 + j * 0.006) > 0.02
        if (chip.visible) {
          const scale = spring(lin(t, 5.33 + j * 0.006, 5.672 + j * 0.006))
          chip.scale.set(((126 * badgeSize) / faceW) * scale, ((92 * badgeSize) / faceH) * scale, 1)
        }
        const dim = j >= 4 ? 1 - 0.947 * breath : 1
        image.color.setScalar(dim)
        chip.material.color.setScalar(dim)
        const scale = hero ? 1 + 0.28 * arc : 1
        w = mix(w, step * 0.9 * scale, pick)
        h = mix(h, (step * 0.9 * scale * faceH) / faceW, pick)
        if (j >= 4) {
          z -= breath * 170 + launch * 785
          x *= 1 + launch * 6
          y += launch * (y * 5 + 663)
          turn += launch * 1.5
          spin += launch * (r - 0.5) * 2.5
          w *= 1 - launch
          h *= 1 - launch
        } else if (breath > 0) {
          const q = j - 1.5,
            delay = 6.02 + 0.08 * j
          // Four tilted, loaded springs hang motionless for 150 ms before release.
          const u = lin(t, delay, delay + 0.595),
            jump = spring(u)
          const flip = s(t, delay, delay + 0.226)
          const p = sin(PI * lin(t, delay, delay + 0.429))
          const ticket = tickets[j]
          const sourceX = mix(x, q * (portrait ? 224 : 291), breath),
            sourceY = mix(y, (portrait ? -0.032 * height : -68) + q * q * 18, breath)
          const recoil = portrait ? (j === 3 ? 137 : 106) : j === 3 ? 58 : 21
          x = mix(sourceX, ticket.x - cx, jump) - q * p * recoil
          y = mix(sourceY, ticket.y - cy, jump) + p * (portrait ? height * 0.175 : 171 - 32 * q * q)
          z += mix(-102 * breath, 0, jump) + p * (portrait ? 382 + 15 * j : 410 + 32 * j)
          turn += PI * flip + q * 0.083 * breath * (1 - flip)
          tilt += 0.255 * breath * (1 - flip) - p * 0.195
          spin = mix(spin + q * 0.048 * breath, ticket.spin, jump) - p * (0.17 + 0.065 * q)
          w = mix(mix(w, portrait ? 202 : 264, breath), ticket.width, jump) + (portrait ? 49 : 32) * p
          if (flip > 0.5) {
            m.material = pass[j]
            chip.visible = false
          }
          h = m.material === pass[j] ? (w * 622) / 512 : (w * faceH) / faceW
          glow(cx + sourceX, cy + sourceY, 342, lime, 0.215 * breath * (1 - flip), 0.62)
          impact(ticket.x, ticket.y + 88, lin(t, delay, delay + 0.37), j)
        }
      }
      if (cos(turn) < 0) turn -= PI
      const xx = cos(roll) * x + sin(roll) * y,
        yy = cos(roll) * y - sin(roll) * x
      m.position.set(xx * cos(skew) + 11 * kick * cos(57 * t), -yy + 9 * kick * sin(47 * t), z - sin(skew) * xx)
      m.rotation.order = 'ZYX'
      m.rotation.set(tilt, turn + skew, spin + roll)
      m.scale.set(w * reveal, h * reveal, 1)
    }
  }
  function titles(t) {
    const build = out(t, 0.36, 0.89) * (1 - s(t, 1.65, 1.99))
    if (portrait) {
      const value = Math.round(count * out(t, 0.36, 1.025))
      const size = compact ? 0.91 : min(1.07, height / 2010)
      obj(cx, height * (compact ? 0.235 : 0.265), 0, size * (0.91 + 0.09 * build), build, () => {
        if (compact) {
          text(number(value) + ' ' + memes(count), 0, 69, count > 99999 ? 98 : 110, fog, 880)
        } else {
          text(number(value), 0, -2, count > 99999 ? 180 : 222, fog, 880, 'center', 'Memdex', -0.045)
          text(memes(count) + ' в индексе', 0, 149, 63, lav, 630)
        }
        obj(0, compact ? -65 : -195, -0.043, 1, 1, () => {
          rect(-265, -50, 530, 100, 22, lime)
          text(chopper ? 'Сравниваем векторы' : 'Ищем совпадения', 0, 0, 44, ink, 810)
        })
      })
    } else
      obj(122 - 97 * (1 - build), 511, 0, 0.91 + 0.09 * build, build, () => {
        const value = Math.round(count * out(t, 0.36, 1.025))
        text(number(value), 0, -9, count > 99999 ? 153 : 198, fog, 885, 'left', 'Memdex', -0.053)
        text(memes(count) + ' в индексе', 6, 129, 62, lav, 615, 'left')
        obj(226, -180, -0.046, 1, 1, () => {
          rect(-222, -42, 444, 84, 22, lime)
          text(chopper ? 'Сравниваем векторы' : 'Ищем совпадения', 0, 0, 37, ink, 810)
        })
      })
    const h1 = s(t, 2.69, 2.95) * (1 - s(t, 3.49, 3.72))
    const h2 = s(t, 3.715, 3.965) * (1 - s(t, 4.22, 4.417))
    const h3 = s(t, 4.414, 4.626) * (1 - s(t, 5.55, 5.86))
    const heading = portrait ? 0.188 * height : 83
    const direction = portrait ? 24 : -54
    obj(cx, heading + direction * (1 - h1), 0, 0.94 + 0.06 * h1, h1, () => {
      text(total >= 100 && chopper ? '100 кандидатов' : 'Отбор кандидатов', 0, 0, 78, fog, 830)
    })
    obj(cx, heading + direction * (1 - h2), 0, 0.94 + 0.06 * h2, h2, () => {
      text(
        total > n ? 'Топ-' + n + ' из ' + number(total) : n + ' ' + memes(n) + ' в подборке',
        0,
        0,
        78,
        lime,
        830
      )
    })
    if (portrait) {
      obj(cx, height * 0.193 + direction * (1 - h3), 0, min(1.06, height / 1760), h3, () => {
        text(chopper ? 'Chopper' : 'Готовим', -401, -39, 110, fog, 890, 'left')
        obj(264, -42, -0.055, 1, 1, () => {
          rect(-132, -51, 264, 102, 22, lime)
          text('ТОП-4', 0, 0, 64, ink, 890)
        })
        text(chopper ? 'переранжирует мемы' : 'вашу выдачу', 0, 64, 59, lav, 620)
      })
      return
    }
    obj(960, 89 - 70 * (1 - h3), 0, 0.956 + 0.044 * h3, h3, () => {
      text(chopper ? 'Chopper' : 'Готовим', -818, 0, 94, fog, 900, 'left')
      text(chopper ? 'переранжирует мемы' : 'вашу выдачу', -399, 5, 54, lav, 640, 'left')
      obj(636, -2, -0.054, 1, 1, () => {
        rect(-158, -49, 316, 98, 22, lime)
        text('ТОП-4', 0, 0, 66, ink, 890)
      })
    })
  }
  return function renderScan(t) {
    const drift = s(t, 0.08, 0.735) * (1 - s(t, 1.48, 2.3))
    const x = portrait ? cx : cx + 310 * drift
    const y = mix(cy, galaxyY, drift)
    backdrop(t, x, y)
    dust.visible = t > 0 && t < 3.09
    tGalaxy.value = t
    offset.value = (x - cx) / cx
    drop.value = (cy - y) / cy
    cards(t)
    renderer.setClearColor(0x000000, 0)
    renderer.render(scene, cam)
    gl()
    strike(t, x, y)
    const sweep = lin(t, 3.15, 3.61)
    if (sweep > 0 && sweep < 1) {
      const beam = cx + ((tileCols + 2) * sweep - (tileCols + 1) / 2) * tileWidth
      const half = portrait ? (tileHeight * tileRows) / 2 : 419
      obj(beam, cy + tileCentre, -0.065, 1, sin(PI * sweep), () => {
        glow(0, 0, 113, lime, 0.56, 5.1 * (half / 419))
        glow(0, 0, 15, lime, 0.84, 34 * (half / 419))
        rect(-1.45, -half, 2.9, 2 * half, 2, fog)
      })
    }
    titles(t)
  }
}

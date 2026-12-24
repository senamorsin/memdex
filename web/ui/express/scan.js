// The vector theatre and flip-card sorter. Units are pixels on the camera's focal plane.
export function makeScan({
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
  data,
  portraitAspect = 0
}) {
  const { sin, cos, min, max, PI } = Math,
    TAU = PI * 2
  const n = pics.length,
    count = data.count,
    total = data.total,
    chopper = data.chopper === true
  const portrait = portraitAspect > 0
  const height = portrait ? 1080 / portraitAspect : 1080
  const cx = portrait ? 540 : 960,
    cy = height / 2
  const globeScale = portrait ? min(1.045, height / 1950) : 1
  const globeY = portrait ? height * 0.62 : 526
  const cols = portrait
    ? n <= 8
      ? 2
      : n <= 15
        ? 3
        : 4
    : n <= 4
      ? 2
      : n <= 6 || n === 9
        ? 3
        : n <= 12 || n === 16
          ? 4
          : 5
  const rows = Math.ceil(n / cols),
    step = portrait ? min(986 / cols, 470) : min(1695 / cols, 816 / (rows * 0.602), 624)
  const stepY = portrait ? min(step * 1.18, (height * 0.625) / rows) : step * 0.602
  const gridY = portrait ? height * 0.04 : 72
  const faceW = portrait ? 512 : 716,
    faceH = portrait ? Math.round((faceW * stepY) / step) : 410
  const tileCols = portrait ? 6 : 10,
    tileY = portrait ? min(91, (height * 0.63) / 17) : 86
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
  // Keep a virtual pixel at z=0 aligned with the overlay, including on tall screens.
  const fov = portrait ? (360 * Math.atan(cy / focal)) / PI : 43
  const scene = new T.Scene(),
    cam = new T.PerspectiveCamera(fov, portrait ? portraitAspect : 16 / 9, 1, 9000)
  cam.position.z = focal
  const seeds = new Float32Array(min(count, 65536) * 3)
  for (let i = 0; i < seeds.length; i++) seeds[i] = rand(i + 2678)
  const geo = new T.BufferGeometry()
  geo.setAttribute('position', new T.BufferAttribute(seeds, 3))
  const clock = { value: 0 },
    unit = { value: renderer.domElement.height / height }
  const dust = new T.Points(
    geo,
    new T.ShaderMaterial({
      transparent: true,
      blending: T.AdditiveBlending,
      depthTest: false,
      depthWrite: false,
      toneMapped: false,
      uniforms: {
        t: clock,
        px: unit,
        centre: { value: portrait ? new T.Vector2() : new T.Vector2(346, 14) },
        scaleOrb: { value: globeScale },
        drop: { value: portrait ? (globeY - cy) / cy : 0 }
      },
      vertexShader: `
 uniform float t,px,scaleOrb,drop;
 uniform vec2 centre;
 varying vec4 tint;
 #define tau 6.283185307
 mat2 rot(float a){return mat2(cos(a),-sin(a),sin(a),cos(a));}
 void main(){
  float stage=smoothstep(0.,.87,t);
  float sink=smoothstep(1.65,2.55,t);
  float a=position.x*tau;
  float r=170.+450.*pow(position.z,3.);
  float z=fract(position.y+min(t*.61,.6))*3200.-1980.;
  float theta=a+z*.0013+t*.91;
  vec3 stream=vec3(r*cos(theta),r*sin(theta),z);
  float ring=floor(position.y*86.)/85.-.5;
  float rho=sqrt(max(.0001,1.-4.*ring*ring));
  float phi=a+t*(1.1+position.z*.18)+ring*2.4;
  vec3 orb=vec3(cos(phi)*rho,2.*ring,sin(phi)*rho);
  float outer=step(.42,position.z);
  orb*=mix(310.*pow(position.z/.42,.32),386.+position.z*21.,outer);
  float scan=1.-smoothstep(.00,.122,abs(ring-.51+clamp((t-.48)*.81,0.,1.06)));
  orb*=1.+.046*scan+.014*sin(32.*ring+t*6.);
  orb.yz=rot(.23+sin(t*3.)*.26)*orb.yz;
  orb.xy=rot(-.26-.16*t)*orb.xy;
  orb*=scaleOrb;orb.xy+=centre;
  vec3 pt=mix(stream,orb,stage);
  pt.xy-=centre;
  pt.xy=rot(-sink*1.47)*pt.xy;
  pt*=1.-.973*pow(sink,.48);
  pt.xy+=centre*(1.-sink);
  pt.z+=sink*780.;
  gl_Position=projectionMatrix*modelViewMatrix*vec4(pt,1.);
  gl_Position.y-=drop*stage*(1.-sink)*gl_Position.w;
  float depth=clamp(1369./gl_Position.w,.22,9.);
  float lum=position.z*position.z;
  gl_PointSize=px*(mix(1.6,5.2,lum)+(1.-stage)*2.4+scan*2.3)*depth;
  vec3 cold=mix(vec3(.26,.22,1.),vec3(.74,.37,1.),lum);
  vec3 acid=mix(vec3(.44,.78,.015),vec3(.85,1.,.145),lum);
  float passed=step(.48-clamp((t-.48)*.81,0.,1.06),ring);
  vec3 col=mix(cold,acid,passed*.96+.18*step(.84,position.z));
  col+=vec3(.62,.86,.56)*scan;
  tint=vec4(col,(.31+lum*.61+scan*.53)*clamp(depth*.98,.36,1.)*(1.-smoothstep(2.,2.38,t)));
 }`,
      fragmentShader: `varying vec4 tint;void main(){vec2 v=gl_PointCoord*2.-1.;float g=clamp(1.-dot(v,v),0.,1.);gl_FragColor=vec4(tint.rgb,tint.a*g);}`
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
      if (portrait ? Math.abs(Math.log((iw * h) / (ih * w))) > 0.15 : iw / ih < 1.48 || iw / ih > 2.17) {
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
    const size = portrait ? 1.19 : 1
    chip.scale.set((126 * size) / faceW, (92 * size) / faceH, 1)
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
        ? (Math.floor(slot / 4) * 3 + 1 + (slot % 2)) * tileCols + Math.round(((slot % 4) * 5) / 3)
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
  function cards(t) {
    let take = s(t, 3.79, 4.22),
      sort = s(t, 4.24, 5.46),
      finish = s(t, 5.45, 6.27)
    let yaw = -0.13 + 0.19 * s(t, 2.36, 3.32) - 0.11 * s(t, 3.53, 4.64) + 0.05 * finish,
      roll = 0.072 - 0.082 * s(t, 2.48, 3.48) + 0.024 * sin(t * 2.52) * (1 - finish)
    for (const { m, i, cell, j, image, chip, from, to } of parts) {
      const r = rand(i + 17),
        row = Math.floor(cell / tileCols),
        col = cell % tileCols
      const fly = out(t, 1.97 + r * 0.25, 2.72 + r * 0.25),
        pick = s(t, 2.77 + (row + col) * 0.015, 3.54 + (row + col) * 0.014)
      const begin = s(t, 2.61 + (row + col) * 0.009, 2.83 + (row + col) * 0.009)
      const burst = s(t, 2.92 + 0.19 * r, 3.58 + 0.19 * r)
      if (fly <= 0 || (i >= n && burst >= 0.97) || (j >= 4 && finish > 0.94)) {
        m.visible = false
        continue
      }
      m.visible = true
      let x = portrait ? (col - (row === 16 ? 1.5 : 2.5)) * 156 : (col - 4.5) * 162,
        y = portrait ? (row - 8) * tileY + gridY : (row - 4.5) * 86 + 77,
        z = 0,
        rot = 0,
        turn = 0,
        w = 142,
        h = portrait ? tileY * 0.83 : 74
      const focus = j === 3
      let pitch = 0
      if (i >= n) {
        x *= 1 + burst * 2
        y += (y - 65) * burst * 2.1
        z += burst * (660 + 750 * r)
        rot += burst * (r - 0.5) * 1.7
        turn = burst * 1.5
        m.material = muted[i % 16]
      } else {
        const jump = s(t, 4.23 + 0.16 * r, 5.03 + 0.12 * r)
        const race = focus ? s(t, 4.15, 5.45) : jump
        let [x0, y0] = from,
          [x1, y1] = to
        let yk = sin(race * PI)
        const drift = portrait ? 33 * (r - 0.5) : 36 + 103 * (r - 0.5)
        x = mix(x, mix(x0, x1, race) + yk * (focus ? -112 : drift), pick)
        y = mix(
          y,
          mix(y0, y1, race) -
            (focus ? (take - sort) * 18 : 0) +
            yk * (focus ? -59 : (portrait ? 48 : 93) * (r - 0.5)),
          pick
        )
        if (focus) {
          // Arc through the centre, leaving headroom even when the last row is short.
          if (portrait) {
            const arc = yk * (2 - yk)
            x = mix(x, -12, arc)
            y = mix(y, gridY, arc)
          } else {
            x = mix(x, -41, yk * yk * 0.74)
            y = mix(y, 64, yk * yk)
          }
        }
        const liftZ = portrait ? 720 - 1.69 * (step - 246) : 554 - 0.52 * max(0, step - 400)
        z =
          pick * (focus ? (take - sort) * 69 + yk * liftZ : (i === j ? -120 : portrait ? 22 : 64) * yk) +
          70 * sin(pick * PI)
        const turn2 = s(t, 4.26 + 0.27 * r, 4.78 + 0.25 * r)
        const spin = s(race, 0.035, 0.55)
        turn = PI * pick + (focus ? TAU * spin : PI * turn2)
        const side = cos(turn) < 0
        m.material = pick < 0.5 ? (begin > 0.5 ? active[i % 16] : muted[i % 16]) : image
        chip.visible = focus ? spin > 0.75 : turn2 > 0.5
        if (side) turn -= PI
        w = mix(w, step * 0.9, pick)
        h = mix(h, (step * 0.9 * faceH) / faceW, pick)
        rot += sin(pick * PI) * 0.12 * (0.5 - r) + pick * (1 - race) * 0.13 * (r - 0.5)
        if (focus) {
          const grow = 1 + yk * 0.29
          w *= grow
          h *= grow
          rot -= 0.19 * yk
          pitch = 0.23 * yk
        }
        const fan = s(t, 5.36 + 0.062 * j, 6.08 + 0.062 * j)
        if (j >= 4) {
          z -= 940 * finish
          x *= 1 + 5 * finish
          y += 650 * finish + finish * y * 3.2
          turn += finish * 1.8
          rot += finish * (r - 0.5) * 2.5
          w *= 1 - finish
          h *= 1 - finish
        } else {
          const q = j - 1.5,
            lift = sin(fan * PI)
          if (fan > 0) {
            const flip = s(fan, 0.1, 0.84)
            turn += PI * flip
            if (flip > 0.5) {
              m.material = pass[j]
              chip.visible = false
              turn -= PI
            }
          }
          x = mix(x, q * (portrait ? 241 : 354), fan)
          const fanY = portrait ? -0.11 * height + (q * q - 1.25) * 39 : -133 + q * q * 60
          y = mix(y, fanY, fan) + lift * 146
          z += (portrait ? 50 : 136) * lift
          rot = mix(rot, -q * 0.11, fan)
          w = mix(w, portrait ? 219 : 322, fan)
          if (!portrait || fan > 0) h = m.material === pass[j] ? (w * 622) / 512 : (w * faceH) / faceW
        }
      }
      let spread = 1 - fly
      x = x * fly + spread * 65
      y = y * fly
      z -= spread * 1100
      let xx = cos(roll) * x + sin(roll) * y,
        yy = cos(roll) * y - sin(roll) * x
      m.position.set(xx * cos(yaw), -yy, z - sin(yaw) * xx)
      m.rotation.order = 'ZYX'
      m.rotation.set(spread * 0.88 + pitch, turn + yaw + spread * 1.41, rot + roll + spread * (r - 0.5) * 2)
      m.scale.set(w * fly, h * fly, 1)
    }
  }
  function title(t) {
    let build = out(t, 0.37, 0.87),
      leave = s(t, 1.7, 2.1),
      g = build * (1 - leave)
    if (portrait) {
      const factor = min(1.08, height / 1820)
      obj(cx, height * 0.255 - 95 * (1 - g), 0, factor * (0.89 + 0.11 * g), g, () => {
        const shown = Math.round(count * out(t, 0.34, 1.08))
        text(number(shown), 0, 0, count >= 100000 ? 188 : 230, fog, 880, 'center', 'Memdex', -0.045)
        text(memes(count) + ' в индексе', 0, 159, 65, lav, 640)
        obj(0, -197, -0.045, 1, 1, () => {
          rect(-268, -51, 536, 102, 23, lime)
          text(chopper ? 'Сравниваем векторы' : 'Ищем совпадения', 0, 0, 45, ink, 810)
        })
      })
    } else
      obj(130 - 185 * (1 - g), 500, 0.015 * (1 - g), 0.89 + 0.11 * g, g, () => {
        const shown = Math.round(count * out(t, 0.34, 1.08))
        text(number(shown), 0, -11, count >= 100000 ? 157 : 202, fog, 870, 'left', 'Memdex', -0.058)
        text(memes(count) + ' в индексе', 5, 137, 64, lav, 620, 'left', 'Memdex')
        obj(215, -181, -0.045, 1, 1, () => {
          rect(-218, -42, 436, 84, 22, lime)
          text(chopper ? 'Сравниваем векторы' : 'Ищем совпадения', 0, 0, 37, ink, 800, 'center', 'Memdex')
        })
      })
    const h1 = s(t, 2.09, 2.44) * (1 - s(t, 2.92, 3.07))
    const h2 = s(t, 3.26, 3.53) * (1 - s(t, 3.76, 3.92))
    const headerY = portrait ? height * 0.134 : 88
    obj(cx, headerY - 50 * (1 - h1), 0, 0.91 + 0.09 * h1, h1, () => {
      text('Отбор кандидатов', 0, 0, 77, fog, 820, 'center', 'Memdex')
    })
    obj(cx, headerY - 52 * (1 - h2), 0, 0.94 + 0.06 * h2, h2, () => {
      text(
        total > n ? 'Топ-' + n + ' из ' + number(total) : n + ' ' + memes(n) + ' в подборке',
        0,
        0,
        78,
        lime,
        820,
        'center',
        'Memdex'
      )
    })
    const h3 = s(t, 3.93, 4.17) * (1 - s(t, 5.31, 5.57))
    if (portrait) {
      obj(cx, headerY - 55 * (1 - h3), 0, min(1.05, height / 1790) * (0.95 + 0.05 * h3), h3, () => {
        text(chopper ? 'Chopper' : 'Готовим', -393, -41, 110, fog, 890, 'left')
        obj(259, -44, -0.06, 1, 1, () => {
          rect(-128, -51, 256, 102, 21, lime)
          text('ТОП-4', 0, -1, 63, ink, 880)
        })
        text(chopper ? 'переранжирует мемы' : 'вашу выдачу', 0, 64, 58, lav, 620)
      })
      return
    }
    obj(960, 94 - 72 * (1 - h3), 0, 0.98 + 0.02 * h3, h3, () => {
      text(chopper ? 'Chopper' : 'Готовим', -781, 0, 91, fog, 890, 'left', 'Memdex')
      text(chopper ? 'переранжирует мемы' : 'вашу выдачу', -382, 4, 52, lav, 615, 'left', 'Memdex')
      obj(597, 0, -0.05, 1, 1, () => {
        rect(-173, -55, 346, 110, 22, lime)
        text('ТОП-4', 0, -1, 70, ink, 880, 'center', 'Memdex')
      })
    })
  }
  return function (t) {
    back(t * 0.63)
    let dark = s(t, 0, 0.5) * (1 - s(t, 1.76, 2.4))
    let dash = 1 - s(t, 0.02, 0.57)
    if (dash > 0) {
      glow(cx, cy - 19, 1300, lime, dash * 0.55, 0.19)
      glow(cx, cy - 28, 422, fog, dash * 0.64)
      for (let i = 0; i < 193; i++) {
        let a = i * 2.41 + t * 1.26,
          d = 110 + ((rand(i) + t * 1.54) % 1) * 930
        const x = cos(a),
          y = sin(a) * (portrait ? height / 1380 : 1)
        c.save()
        c.globalAlpha = dash * (d / 1200)
        c.strokeStyle = i % 3 ? lime : lav
        c.lineWidth = 1 + rand(i * 231) * 4
        c.beginPath()
        c.moveTo(cx + d * x, cy - 24 + d * y)
        c.lineTo(cx + d * x * (1 + dash * 0.52), cy - 24 + d * y * (1 + dash * 0.52))
        c.stroke()
        c.restore()
      }
    }
    glow(portrait ? cx : 1302, globeY - 6, 668 * globeScale, '#8a59ff', 0.31 * dark)
    glow(portrait ? cx : 1312, globeY + 29, 712 * globeScale, lime, 0.19 * dark, 0.3)
    if (dark > 0) {
      obj(portrait ? cx : 1305, globeY, -0.27 - 0.32 * t, globeScale, dark, () => {
        for (let i = 0; i < 4; i++) {
          c.beginPath()
          c.ellipse(0, 0, 463 + i * 34, 445 - i * 91, 0, 0, TAU)
          c.lineWidth = i === 0 ? 2 : 1.6
          c.strokeStyle = i === 0 ? '#bda2ff7a' : '#a184ff51'
          c.stroke()
          let a = t * (i + 1) * 0.67 + i * 4
          glow((463 + i * 34) * cos(a), (445 - i * 91) * sin(a), 26, i % 2 ? lime : lav, 0.9)
        }
      })
    }
    if (portrait && t > 5.44) {
      const pack = s(t, 5.44, 6.14)
      glow(cx, height * 0.39, 745, '#8a59ff', 0.35 * pack, 0.72)
      glow(cx, height * 0.415, 520, lime, 0.24 * pack, 0.52)
    }
    clock.value = t
    dust.visible = t < 2.39
    cards(t)
    renderer.setClearColor(0x000000, 0)
    renderer.render(scene, cam)
    gl()
    title(t)
    const halo = sin(PI * s(t, 1.84, 2.38))
    glow(cx, cy, 950, lime, halo * 0.72, 0.036)
    glow(cx + 6, cy - 10, 415, lime, halo * 0.57)
    const beam = lin(t, 2.52, 3.12)
    if (beam > 0 && beam < 1) {
      const xx = -80 + beam * (portrait ? 1240 : 2100)
      const extent = portrait ? tileY * 8.5 : 423
      const hit = sin(beam * PI)
      obj(xx, portrait ? cy + gridY : 607, -0.075, 1, hit, () => {
        glow(0, 0, 113, lime, 0.43, 5 * (extent / 423))
        glow(0, 0, 13, lime, 0.8, 37 * (extent / 423))
        rect(-1.3, -extent, 3, 2 * extent, 2, fog)
      })
    }
    const rise = sin(PI * s(t, 4.16, 5.46))
    if (rise > 0) {
      glow(portrait ? cx : 1050, portrait ? cy + gridY : 520, 490, lime, 0.12 * rise)
    }
  }
}

/* Memdex dispatch. Y up, front +Z. All art is drawn once, then shared between parcels. */
const packages = new Map()
export function makeParcel(T, back = false) {
  const g = new T.Group()
  g.name = back ? 'Memdex / express return' : 'Memdex / query dispatch'
  const tint = back ? '#b998ff' : '#c08956',
    ink = '#191820',
    green = '#d2ff35',
    paper = '#fffdf0'
  const memo = packages.get(back) || {}
  packages.set(back, memo)
  let seed = 629
  function rnd() {
    seed = (Math.imul(seed, 1664525) + 1013904223) | 0
    return (seed >>> 0) / 4294967296
  }
  function rect(c, x, y, w, h, color, rad = 0) {
    c.fillStyle = color
    c.beginPath()
    c.roundRect(x, y, w, h, rad)
    c.fill()
  }
  function text(c, s, x, y, sz, wt = 830, col = ink, mono = false, sp = -0.045) {
    c.font = wt + ' ' + sz + 'px ' + (mono ? 'monospace' : 'Memdex,Inter,Arial,sans-serif')
    c.fillStyle = col
    c.letterSpacing = sp * sz + 'px'
    c.textBaseline = 'middle'
    c.fillText(s, x, y)
  }
  function sticker(c, x, y, rot, fn) {
    c.save()
    c.translate(x, y)
    c.rotate(rot)
    c.shadowColor = '#27152580'
    c.shadowOffsetY = 4
    c.shadowBlur = 4
    fn()
    c.restore()
  }
  function flat(c) {
    c.shadowBlur = 0
    c.shadowOffsetY = 0
    c.shadowColor = 'transparent'
  }
  function smile(c, x, y, r) {
    c.save()
    c.translate(x, y)
    c.scale(r / 24, r / 24)
    c.rotate(-0.235)
    c.translate(-24, -24)
    c.fillStyle = green
    c.lineWidth = 2.9
    c.lineCap = 'round'
    c.strokeStyle = ink
    c.beginPath()
    c.arc(24, 24, 21.5, 0, 6.284)
    c.fill()
    flat(c)
    c.stroke()
    c.stroke(new Path2D('M12.5 26.4C15 38.3 32 40.3 36.3 26M11 27l3-1.6M35 25l2.4 1.4'))
    if (back) {
      c.fillStyle = ink
      c.fill(new Path2D('M4 12h40v4h-2v4h-2v3h-2v2h-8v-2h-2v-2h-2v-4h-4v4h-2v2h-2v2h-8v-2H8v-3H6v-4H4Z'))
      c.strokeStyle = paper
      c.lineWidth = 1.55
      c.stroke(new Path2D('M10 15l4 4M15 15l2 2M29 15l4 4M34 15l2 2'))
    } else {
      c.lineWidth = 5
      c.stroke(new Path2D('M16.5 14.5v5M29.5 14.5v5'))
    }
    c.restore()
  }
  function code(c, x, y, w, h) {
    let u = x
    while (u < x + w - 6) {
      let k = 2 + Math.floor(rnd() * 5)
      rect(c, u, y, k, h, ink)
      u += k + 2 + Math.floor(rnd() * 4)
    }
  }
  function strip(c, w, h, corner = false) {
    let x = w / 2 - 120
    c.save()
    c.fillStyle = green
    c.beginPath()
    c.moveTo(x, -1)
    c.lineTo(x + 240, -1)
    for (let i = 0; i <= 60; i++) c.lineTo(x + 240 - i * 4, h - (corner ? rnd() * 11 : -1))
    c.closePath()
    c.shadowOffsetY = 3
    c.shadowColor = '#48251055'
    c.fill()
    flat(c)
    let sheen = c.createLinearGradient(x, 0, x + 240, 0)
    for (let [t, color] of [
      [0, '#ffffff4c'],
      [0.025, '#ffffff00'],
      [0.04, '#16240911'],
      [0.064, '#ffffff00'],
      [0.48, '#ffffff20'],
      [0.51, '#ffffff01'],
      [0.95, '#2b321912'],
      [0.97, '#ffffff40'],
      [1, '#ffffff15']
    ])
      sheen.addColorStop(t, color)
    c.fillStyle = sheen
    c.fill()
    if (corner) {
      for (let i = 0; i < 13; i++) {
        let a = x + 4 + i * 18
        c.beginPath()
        c.moveTo(a, 20)
        c.lineTo(a + 10, 20)
        c.lineTo(a + 2, 39)
        c.lineTo(a - 8, 39)
        c.fillStyle = ink
        c.fill()
      }
      text(c, 'MDX', x + 23, 97, 57, 890)
      text(c, '✦', x + 176, 92, 42, 730)
      for (let i = 0; i < 14; i++) rect(c, x + 12 + i * 16, 143, 9, 3, ink)
    } else {
      for (let y = 12; y < h; y += 127) {
        c.save()
        c.translate(w / 2, y + 42)
        c.fillStyle = ink
        c.fill(new Path2D('M-89 42L-89 0L0 -42L89 0L89 42L0 1Z'))
        c.restore()
      }
    }
    c.restore()
  }
  function makeArt(key, w, h) {
    let a = document.createElement('canvas')
    a.width = w
    a.height = h
    let c = a.getContext('2d')
    const inner = key === 'interior',
      trim = key === 'edge'
    rect(c, 0, 0, w, h, inner ? '#885637' : trim ? '#916443' : tint)
    if (!trim) {
      for (let i = 0; i < w; i += 10) {
        rect(c, i, 0, 4, h, '#492a1305')
        rect(c, i + 4, 0, 4, h, '#fffcee08')
      }
      for (let i = 0; i < 5000; i++) {
        let x = rnd() * w,
          y = rnd() * h
        rect(c, x, y, rnd() * 10 + 1, 1, rnd() < 0.5 ? '#fffce444' : '#331e1822')
      }
    }
    if (key === 'face') {
      strip(c, w, 179, true)
      sticker(c, 163, 388, 0, () => smile(c, 0, 0, 126))
      text(c, 'memdex', 300, 390, 165, 885, ink, false, -0.069)
      sticker(c, 801, 125, -0.105, () => {
        rect(c, -121, -54, 242, 108, ink, 20)
        flat(c)
        rect(c, -116, -49, 232, 98, back ? green : '#ba9bff', 15)
        text(c, back ? 'TOP 4' : 'AIR ✦', -92, 3, 64, 880)
      })
      rect(c, 58, 560, 908, 4, ink)
      text(c, back ? 'FOUND IT!' : 'EXPRESS', 59, 629, 45, 880)
      rect(c, 307, 594, 4, 67, ink)
      text(c, back ? 'R / 004' : 'Q / 001', 341, 627, 43, 700, ink, true)
      code(c, 612, 590, 355, 77)
      for (let i = 0; i < 3; i++) rect(c, 65 + i * 23, 95, 13, 51, ink)
    } else if (key === 'side') {
      sticker(c, 405, 297, 0.045, () => {
        rect(c, -321, -219, 642, 438, paper, 17)
        flat(c)
        rect(c, -298, -197, 596, 114, ink, 9)
        text(c, 'MDX', -275, -132, 77, 886, green)
        text(c, back ? '←  HOME' : '→  GPU', 12, -133, 64, 850, paper)
        text(c, back ? 'FOUND  /  04' : 'QUERY  /  01', -292, -18, 51, 750, ink, true)
        rect(c, -291, 31, 582, 4, ink)
        code(c, -286, 54, 572, 115)
        text(c, 'M E M D E X     •     7 0 8 3 2 1 7 4', -270, 186, 23, 600, ink, true)
      })
      for (let dx of [91, 197]) {
        c.save()
        c.translate(dx, 571)
        c.fillStyle = ink
        c.fill(new Path2D('M0 47L42 0L84 47H56V118H28V47Z'))
        c.restore()
      }
      rect(c, 85, 700, 203, 13, ink)
      sticker(c, 529, 643, -0.1, () => {
        rect(c, -172, -57, 344, 114, green, 8)
        flat(c)
        text(c, 'memdex', -142, 2, 71, 890, ink, false, -0.063)
      })
    } else if (key === 'cover') {
      strip(c, w, h)
      smile(c, 198, 198, 111)
      sticker(c, 824, 208, -0.16, () => {
        rect(c, -118, -61, 236, 122, paper, 8)
        flat(c)
        code(c, -95, -42, 194, 62)
        text(c, 'PRIORITY', -86, 39, 33, 780, ink, true)
      })
    } else if (key === 'under') {
      strip(c, w, 157, true)
      smile(c, w / 2, 423, 147)
    } else if (inner) {
      let grad = c.createLinearGradient(0, 0, 0, h)
      grad.addColorStop(0, '#24143920')
      grad.addColorStop(1, '#100917d3')
      rect(c, 0, 0, w, h, grad)
    } else if (trim) {
      for (let x = 0; x < w; x += 14) rect(c, x, 4, 7, h - 8, '#482d1b')
    }
    const p = c.getImageData(0, 0, w, h),
      arr = p.data
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const idx = (y * w + x) * 4,
          e = Math.min(y, h - y - 1, x, w - x - 1)
        let n =
          (rnd() + rnd() - 1) * (arr[idx + 1] > 216 ? 10 : 28) +
          (e < 3 ? 24 : e < 8 ? (-21 * (8 - e)) / 5 : 0) -
          13 * Math.exp(-e / 23)
        arr[idx] += n
        arr[idx + 1] += n
        arr[idx + 2] += n
      }
    c.putImageData(p, 0, 0)
    let map = new T.CanvasTexture(a)
    map.colorSpace = T.SRGBColorSpace
    map.anisotropy = 4
    return new T.MeshStandardMaterial({
      map,
      emissiveMap: map,
      emissive: new T.Color(1, 1, 1),
      emissiveIntensity: inner ? 0.026 : 0.205,
      roughness: 0.73,
      metalness: 0
    })
  }
  function mat(key, w, h) {
    return memo[key] || (memo[key] = makeArt(key, w, h))
  }
  const face = mat('face', 1024, 742),
    side = mat('side', 810, 742),
    cover = mat('cover', 1024, 410),
    under = mat('under', 1024, 796),
    edge = mat('edge', 1024, 16),
    inner = mat('interior', 320, 320)
  // Compressed rounded edges with analytic normals; uv and face order match BoxGeometry.
  function slab(parent, w, h, d, materials, x, y, z, rot = 0) {
    const key = 'slab-' + [w, h, d].join('-')
    if (!memo[key]) {
      const geo = new T.BoxGeometry(w, h, d, 5, 5, 5),
        pos = geo.attributes.position,
        norm = geo.attributes.normal,
        uv = geo.attributes.uv
      let r = Math.min(0.01, h * 0.42, w * 0.42, d * 0.42)
      const half = new T.Vector3(w / 2 - r, h / 2 - r, d / 2 - r)
      for (let i = 0; i < pos.count; i++) {
        let P = new T.Vector3().fromBufferAttribute(pos, i)
        for (let [k, L] of [
          ['x', w],
          ['y', h],
          ['z', d]
        ]) {
          let t = Math.round((P[k] / L + 0.5) * 5)
          P[k] = [-L / 2, -L / 2 + r * 0.44, -L / 2 + r, L / 2 - r, L / 2 - r * 0.44, L / 2][t]
        }
        const A = P.clone().clamp(half.clone().negate(), half),
          N = P.clone().sub(A).normalize()
        P.copy(A).addScaledVector(N, r)
        const j = Math.floor(i / 36)
        uv.setXY(
          i,
          0.5 + [-P.z / d, P.z / d, P.x / w, P.x / w, P.x / w, -P.x / w][j],
          0.5 + [P.y / h, P.y / h, -P.z / d, P.z / d, P.y / h, P.y / h][j]
        )
        pos.setXYZ(i, P.x, P.y, P.z)
        norm.setXYZ(i, N.x, N.y, N.z)
      }
      memo[key] = geo
    }
    const obj = new T.Mesh(memo[key], materials)
    obj.position.set(x, y, z)
    obj.rotation.y = rot
    parent.add(obj)
    return obj
  }
  const pivots = []
  for (let i = 0; i < 4; i++) {
    let k = (i * Math.PI) / 2,
      f = i % 2 === 0,
      z = f ? 0.792 : 0.982
    slab(
      g,
      f ? 2 : 1.55,
      1.45,
      0.036,
      [edge, edge, edge, edge, f ? face : side, inner],
      z * Math.sin(k),
      0,
      z * Math.cos(k),
      k
    )
    const axis = new T.Group(),
      off = f ? 0.799 : 0.961
    axis.position.set(off * Math.sin(k), f ? 0.737 : 0.711, off * Math.cos(k))
    axis.rotation.y = k
    g.add(axis)
    const hinge = new T.Group()
    axis.add(hinge)
    const length = f ? 0.796 : 0.923
    slab(
      hinge,
      f ? 1.994 : 1.539,
      0.024,
      length,
      [edge, edge, f ? cover : inner, inner, edge, edge],
      0,
      0,
      -length / 2
    )
    pivots.push(hinge)
  }
  slab(g, 1.932, 0.035, 1.55, [edge, edge, inner, under, edge, edge], 0, -0.704, 0)
  g.userData.open = (v) => {
    for (let i = 0; i < 4; i++) {
      const offset = [0, 0.274, 0.045, 0.332][i],
        t = Math.max(0, Math.min(1, (v - offset) / (i % 2 ? 0.668 : 0.8)))
      const u = 1 - (1 - t) ** 2.15
      pivots[i].rotation.x = (u + 0.045 * Math.sin(Math.PI * t * 1.9) * t) * [2.19, 2.05, 2.12, 2.06][i]
    }
    // Subtle edge shade even when fully extended.
  }
  g.userData.open(0)
  return g
}

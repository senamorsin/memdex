// Foundry tracking shot. The reactor faces +Z, with the transfer shaft behind it.
export function makeFactory({ T, renderer, aspect, prompt, style, reference }) {
  const scene = new T.Scene()
  const camera = new T.PerspectiveCamera(52, aspect, 0.045, 107)
  const { PI, sin, cos, min, max, atan, tan } = Math
  const tau = 2 * PI
  const W = 1080 * max(1, aspect),
    H = W / aspect
  const sat = (x) => min(1, max(0, x))
  const mix = (a, b, v) => a + (b - a) * v
  const lerp = (t, a, b) => sat((t - a) / (b - a))
  const smooth = (t, a, b) => {
    const s = lerp(t, a, b)
    return s * s * (3 - 2 * s)
  }
  let seed = 25179
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647
  const clock = { value: 0 },
    pull = { value: 0 },
    iris = { value: 0 }
  const box = new T.BoxGeometry(),
    plane = new T.PlaneGeometry()
  const basic = (color, extra = {}) => new T.MeshBasicMaterial({ color, toneMapped: false, ...extra })
  const paint = (color, specular = 0x887dc3, shininess = 45) =>
    new T.MeshPhongMaterial({ color, specular, shininess })
  const graphite = paint(0x161428),
    steel = paint(0x544e76),
    rim = paint(0x938ea8),
    black = paint(0x070912, 0x3c3354)
  const enamel = paint(0x5843aa),
    copper = paint(0xeb5914, 0xffd18f)
  const lime = basic(0xd5ff3b),
    white = basic(0xfff9e9),
    violet = basic(0xb493ff),
    orange = basic(0xff792d),
    uv = basic(0x673bff)
  const add = { transparent: true, depthWrite: false, blending: T.AdditiveBlending }
  function mesh(geom, mat, x = 0, y = 0, z = 0, parent = scene) {
    const o = new T.Mesh(geom, mat)
    o.position.set(x, y, z)
    parent.add(o)
    return o
  }
  function group(parent = scene) {
    const o = new T.Group()
    parent.add(o)
    return o
  }
  function texture(w, h, draw) {
    const c = document.createElement('canvas')
    c.width = Math.ceil(w)
    c.height = Math.ceil(h)
    draw(c.getContext('2d'), c.width, c.height)
    const map = new T.CanvasTexture(c)
    map.colorSpace = T.SRGBColorSpace
    map.anisotropy = 4
    return map
  }
  function rect(c, x, y, w, h, r, color) {
    c.fillStyle = color
    c.beginPath()
    c.roundRect(x, y, w, h, r)
    c.fill()
  }
  // Reuse one set of geometry buffers for the hundreds of repeated rail and dial details.
  const parts = new Map(),
    tool = new T.Object3D()
  function solid(m, x, y, z, w, h, d, angle = 0, parent = scene) {
    if (!parts.has(parent)) parts.set(parent, new Map())
    const targets = parts.get(parent)
    if (!targets.has(m)) targets.set(m, [])
    tool.position.set(x, y, z)
    tool.scale.set(w, h, d)
    tool.rotation.set(0, 0, angle)
    tool.updateMatrix()
    targets.get(m).push(tool.matrix.clone())
  }
  const radial = (m, angle, r, z, w, h, d, parent) =>
    solid(m, sin(angle) * r, cos(angle) * r, z, w, h, d, -angle, parent)
  function dial(r, width, z, m, parent = scene) {
    return mesh(new T.RingGeometry(r - width, r, 128), m, 0, 0, z, parent)
  }
  function pipe(points, r, m) {
    const curve = new T.CatmullRomCurve3(points.map((p) => new T.Vector3(...p)))
    return mesh(new T.TubeGeometry(curve, 54, r, 10, false), m)
  }
  const halo = texture(128, 128, (c) => {
    const g = c.createRadialGradient(64, 64, 0, 64, 64, 64)
    for (const [stop, alpha] of [
      [0, 1],
      [0.12, 0.68],
      [0.32, 0.28],
      [0.55, 0.102],
      [1, 0]
    ])
      g.addColorStop(stop, 'rgba(255,255,255,' + alpha + ')')
    c.fillStyle = g
    c.fillRect(0, 0, 128, 128)
  })
  function glow(x, y, z, w, h, color, opacity) {
    const sprite = new T.Sprite(new T.SpriteMaterial({ map: halo, toneMapped: false, color, opacity, ...add }))
    sprite.position.set(x, y, z)
    sprite.scale.set(w, h, 1)
    scene.add(sprite)
    return sprite
  }
  scene.background = new T.Color(0x100d25)
  scene.fog = new T.FogExp2(0x251a50, 0.023)
  scene.add(new T.HemisphereLight(0xfff4ff, 0x8370d8, 1.32))
  const sun = new T.DirectionalLight(0xffe3ba, 2.32)
  sun.position.set(4, 7, 4)
  scene.add(sun)
  const wash = new T.DirectionalLight(0xa68afe, 2.34)
  wash.position.set(-8, -1, 3)
  scene.add(wash)
  const plasma = new T.PointLight(0xdfff5f, 34, 12)
  plasma.position.set(0, 0, 2.18)
  scene.add(plasma)
  const sweep = new T.PointLight(0xb28aff, 74, 15)
  scene.add(sweep)

  // Recessed hatches with machined vent slots, bolt heads and painted safety bands.
  const hatch = texture(768, 768, (c, w, h) => {
    c.fillStyle = '#111123'
    c.fillRect(0, 0, w, h)
    for (let i = 0; i < 4; i++)
      for (let j = 0; j < 3; j++) {
        const x = i * 192 + 3,
          y = j * 256 + 3
        rect(c, x, y, 186, 250, 8, '#575071')
        rect(c, x, y + 3, 186, 247, 8, '#25233d')
        for (const a of [9, 175]) for (const b of [10, 238]) rect(c, x + a, y + b, 5, 5, 2, '#9484bf')
        rect(c, x + 18, y + 23, 148, 141, 6, '#0c0b16')
        for (let k = 0; k < 10; k++) {
          rect(c, x + 20, y + 26 + 13 * k, 144, 6, 2, '#40385e')
          rect(c, x + 20, y + 26 + 13 * k, 144, 1, 0, '#726189')
        }
        for (let k = 0; k < 8; k++)
          rect(c, x + 19 + k * 13, y + 183, 9, 4, 1, random() > 0.78 ? '#bcff6b' : '#100f25')
        rect(c, x + 20, y + 203, 84, 16, 3, '#0b0b15')
        rect(c, x + 114, y + 183, 50, 36, 4, '#504666')
        rect(c, x + 119, y + 188, 40, 26, 3, '#141123')
      }
    for (let i = 0; i < 12000; i++) rect(c, random() * w, random() * h, 2 + random() * 7, 1, 0, '#ada1ce16')
  })
  hatch.wrapS = hatch.wrapT = T.RepeatWrapping
  hatch.repeat.set(6, 2)
  const cladding = new T.MeshPhongMaterial({ map: hatch, color: 0xad9fd7, specular: 0x483462, shininess: 14 })
  for (const sign of [-1, 1]) {
    const wall = mesh(plane, cladding, sign * 8.2, 0, 19)
    wall.rotation.y = (-sign * PI) / 2
    wall.scale.set(58, 16, 1)
    const deck = mesh(plane, cladding, 0, sign * 7.49, 19)
    deck.rotation.x = (sign * PI) / 2
    deck.scale.set(17, 58, 1)
    for (let i = 0; i < 5; i++) {
      const side = sign * (5.5 + 0.42 * i),
        y = -4.25 - 0.35 * i
      pipe(
        [
          [side, y, 46],
          [side, y, 20],
          [side, y, 13],
          [side * 1.04, y + 1.68, 8],
          [side * 0.96, y + 1.9, 4.1],
          [side * 0.76, y + 1.72, 1.1],
          [side * 0.58, y + 1.81, -1]
        ],
        i === 1 ? 0.09 : 0.168,
        [steel, violet, enamel, copper, graphite][i]
      )
      pipe(
        [
          [side, 5.5, 46],
          [side, 5.5, 21],
          [side, 5.5, 11],
          [side, 4, 6],
          [side, 3.2, 3.4],
          [side * 0.61, 2.77, -0.3]
        ],
        i === 2 ? 0.066 : 0.174,
        [graphite, steel, lime, enamel, rim][i]
      )
    }
    for (let i = 0; i < 17; i++) {
      const z = 3 * i - 0.8,
        column = sign * 7.64
      solid(graphite, column, 0, z, 0.74, 15, 0.74)
      solid(steel, column - sign * 0.4, 0, z, 0.09, 14, 0.39)
      solid(i % 4 === 1 ? orange : violet, sign * 7.06, 0.1, z, 0.08, 3.25, 0.036)
      solid(black, sign * 5.79, -4.15, z, 4.2, 0.3, 0.32)
      solid(steel, sign * 6.32, 5.24, z, 2.86, 0.25, 0.65)
      for (const d of [-1, 1]) {
        solid(graphite, sign * 3.9, d * 6.86, z, 8, 0.67, 0.47)
        solid(steel, sign * 6.11, d * 5.83, z, 0.38, 4.18, 0.56, d * sign * 0.8)
        solid(violet, sign * 6.1, d * 5.82, z + 0.3, 0.072, 3.73, 0.038, d * sign * 0.8)
        solid(black, sign * 2.33, d * 6.49, z, 1.48, 0.46, 2.98)
        solid(i % 4 === 0 ? lime : white, sign * 2.33, d * 6.23, z, 0.31, 0.063, 2.43)
        solid(uv, sign * 3.15, d * 6.257, z, 0.076, 0.064, 2.97)
      }
      if (i % 2 === 0) {
        glow(sign * 7.02, 0, z + 0.25, 3.6, 7.6, 0x9d68ff, 0.39)
        glow(sign * 2.34, 6.11, z, 3.6, 1.42, 0xa475ff, 0.32)
      }
      // Side catwalks and double safety rails.
      solid(graphite, sign * 6.47, -1.52, z, 3.22, 0.23, 3)
      solid(orange, sign * 4.83, -1.51, z, 0.054, 0.047, 2.82)
      for (const y of [-1.08, -0.68]) solid(copper, sign * 4.98, y, z, 0.058, 0.063, 3)
      solid(copper, sign * 4.98, -1.05, z, 0.097, 0.93, 0.095)
      for (let k = 0; k < 6; k++) solid(steel, sign * 5.98, -1.37, z - 1.35 + 0.51 * k, 2.14, 0.046, 0.183)
    }
    // Serial gantries frame the camera as it descends into the production line.
    for (const z of [16.6, 25.5, 34.4, 43.3]) {
      for (const side of [-1, 1]) {
        solid(black, sign * 5.19, side * 3.98, z + 0.1, 0.91, 5.57, 1.15, side * sign * 0.78)
        solid(enamel, sign * 5.18, side * 3.97, z + 0.68, 0.66, 5.04, 0.14, side * sign * 0.78)
        solid(lime, sign * 4.91, side * 3.65, z + 0.77, 0.081, 3.94, 0.07, side * sign * 0.78)
        solid(black, sign * 5.4, side * 2.15, z + 0.16, 1.17, 1.19, 1.5)
        for (let a = 0; a < 4; a++)
          solid(orange, sign * 5.45, side * 2.09 + 0.16 * (a - 1.5), z + 0.93, 0.84, 0.064, 0.045)
      }
      solid(graphite, 0, sign * 5.91, z, 7.06, 0.74, 1.04)
      solid(steel, 0, sign * 5.81, z + 0.57, 6.85, 0.27, 0.15)
      solid(white, 0, sign * 5.52, z, 4.3, 0.08, 0.43)
    }
  }

  // Three independently geared rings, vanes and a deep, open bore.
  const stator = group(),
    teeth = group(),
    inner = group()
  const inside = paint(0x191329)
  inside.side = T.BackSide
  const shaft = mesh(new T.CylinderGeometry(2.67, 2.67, 6.24, 80, 1, true), inside, 0, 0, -3.12)
  shaft.rotation.x = PI / 2
  for (let j = 0; j < 8; j++) {
    const z = -0.38 - 0.76 * j
    dial(2.69, 0.18, z, black)
    dial(2.546, 0.035, z + 0.015, j % 5 === 0 ? orange : j % 3 ? uv : lime)
    for (let i = 0; i < 12; i++)
      radial(j % 4 === 0 ? orange : violet, (i * tau) / 12 + j * 0.083, 2.56, z, 0.11, 0.047, 0.52)
  }
  dial(10.99, 8.31, -0.68, black)
  dial(6.35, 3.72, -0.36, steel)
  dial(6.28, 3.6, -0.33, graphite)
  dial(5.86, 0.053, -0.22, uv)
  dial(5.61, 0.16, -0.2, black)
  dial(4.92, 0.23, 0.14, rim)
  dial(4.82, 0.106, 0.2, violet)
  dial(4.5, 0.98, 0.06, black)
  dial(3.74, 0.09, 0.255, white)
  dial(3.45, 0.58, 0.37, enamel)
  dial(3.28, 0.15, 0.39, black)
  dial(2.98, 0.295, 0.45, graphite)
  dial(2.82, 0.075, 0.5, lime)
  dial(2.73, 0.056, 0.53, white)
  for (let i = 0; i < 100; i++) {
    const a = (i * tau) / 100
    radial(i % 5 === 0 ? lime : steel, a, 5.42, -0.05, 0.049, i % 5 === 0 ? 0.36 : 0.2, 0.15, stator)
    radial(i % 8 < 4 ? rim : graphite, a, 3.42, 0.445, 0.097, 0.121, 0.143, inner)
    if (i % 2 === 0) radial(i % 10 === 0 ? orange : enamel, a, 4.25, 0.29, 0.31, 0.53, 0.35, teeth)
    if (i % 10 === 0) {
      radial(black, a, 5.48, 0.21, 0.99, 1.52, 0.67)
      radial(steel, a, 5.5, 0.57, 0.83, 1.44, 0.22)
      radial(graphite, a, 5.48, 0.703, 0.69, 1.35, 0.066)
      radial(i % 20 === 0 ? lime : orange, a, 5.52, 0.76, 0.173, 1.05, 0.039)
      radial(enamel, a, 3.92, 0.547, 0.63, 0.93, 0.72)
      radial(black, a, 3.9, 0.944, 0.498, 0.792, 0.094)
      for (let n = 0; n < 3; n++) radial(violet, a, 3.72 + 0.17 * n, 1.012, 0.34, 0.07, 0.022)
    }
  }
  const blades = []
  for (let i = 0; i < 12; i++) {
    const a = (i * tau) / 12
    const geometry = new T.Shape()
    geometry.moveTo(-0.09, -1.69)
    geometry.quadraticCurveTo(0.95, -0.86, 1.43, 1.38)
    geometry.lineTo(-0.87, 1.63)
    geometry.quadraticCurveTo(-0.88, -0.94, -0.09, -1.69)
    const vane = mesh(new T.ShapeGeometry(geometry), i % 2 ? steel : graphite)
    vane.position.z = -0.11 + 0.007 * i
    blades.push({ vane, a })
  }
  const signTex = texture(928, 206, (c, w, h) => {
    rect(c, 0, 0, w, h, 17, '#302c49')
    rect(c, 6, 6, w - 12, h - 12, 12, '#0c0b18')
    rect(c, 10, 10, w - 20, 3, 1, '#b69ced')
    c.font = '930 167px Memdex,Arial,sans-serif'
    c.textAlign = 'center'
    c.textBaseline = 'middle'
    c.letterSpacing = '-7px'
    c.fillStyle = '#dcff4b'
    c.shadowColor = '#d9ff4990'
    c.shadowBlur = 18
    c.fillText('FLUX', w / 2, 110, 641)
    c.shadowBlur = 0
    for (const sign of [-1, 1])
      for (let i = 0; i < 4; i++) {
        rect(c, 464 + sign * (338 + i * 23) - 5, 51, 10, 104, 3, i === 0 ? '#ff7721' : '#af91ff')
      }
  })
  solid(black, 0, 4.34, 1.05, 5.1, 1.31, 0.74)
  solid(steel, 0, 4.34, 1.39, 4.98, 1.21, 0.14)
  mesh(plane, basic(0xffffff, { map: signTex }), 0, 4.34, 1.473).scale.set(4.88, 1.081, 1)
  const hot = glow(0, 0, 0.72, 11, 11, 0xa675ff, 0.52)
  const glint = glow(0, 0, 0.98, 13, 0.34, 0xd8ff59, 0)
  const burning = glow(0, 0, 0.9, 7, 6, 0xfe7421, 0.24)
  for (const [parent, materials] of parts)
    for (const [material, mats] of materials) {
      const inst = new T.InstancedMesh(box, material, mats.length)
      mats.forEach((mat, i) => inst.setMatrixAt(i, mat))
      parent.add(inst)
    }
  parts.clear()
  // The same per-instance seeds drive the intake helix and the dense latent field.
  // All motion runs on the GPU. The CPU submits one draw per stream.
  function vortex(count, deep) {
    const geometry = new T.InstancedBufferGeometry()
    geometry.index = box.index
    geometry.setAttribute('position', box.attributes.position)
    geometry.setAttribute('normal', box.attributes.normal)
    const seeds = new Float32Array(count * 4)
    for (let i = 0; i < seeds.length; i++) seeds[i] = random()
    geometry.setAttribute('seed', new T.InstancedBufferAttribute(seeds, 4))
    geometry.instanceCount = count
    const stream = mesh(
      geometry,
      new T.ShaderMaterial({
        toneMapped: false,
        uniforms: { time: clock, pull, iris },
        defines: { DEEP: deep ? 1 : 0 },
        vertexShader: `
      uniform float time,pull,iris;
      attribute vec4 seed;
      varying vec3 tint;
      varying vec3 local;
      mat2 rotate(float a){return mat2(cos(a),sin(a),-sin(a),cos(a));}
      void main(){
        float t=time;
        vec3 n=normal,p=position;
        local=p;
        float u=fract(seed.x-t*(.235+.089*seed.z)-.147*pull);
        float a=seed.y*6.283185;
        vec3 center;
        float size,bright;
        #if DEEP
          float z=-7.-34.*fract(seed.x+.09*t);
          float d=max(.1,cameraPosition.z-z);
          float f=seed.y*6.283185;
          float r=.106+1.45*pow(seed.z,1.28);
          float turn=f+.82*sin(3.*r+t*1.78-.15*z)+.11*z+.59*t;
          r*=1.+.13*sin(6.*turn+3.*t-.5*z)+.071*cos(f*10.+.3*z-t*2.);
          center=vec3(cos(turn)*r,sin(turn)*r,z/d)*d;
          size=(.005+.026*seed.w*seed.w)*d*smoothstep(.2,2.,d)
            *(1.+smoothstep(7.3,8.1,time)*.81*seed.z);
          bright=.52+.60*smoothstep(-1.,1.,sin(f*7.+r*4.+z*.22+t*2.13));
          a+=z*2.+t;
        #else
          float strand=floor(seed.y*4.)*1.5708;
          float turn=strand+u*4.1+.35*(seed.z-.5)+time*1.94;
          float r=.35+u*(3.4+seed.w*1.2)+.23*sin(5.*turn+3.*u);
          center=vec3(r*cos(turn),r*sin(turn)*.78,-2.6+u*(6.8+5.55*pull));
          size=(.025+.137*seed.z*seed.z)*smoothstep(0.,.13,u)*(1.-smoothstep(.75,1.,u))
              *(.41+.68*pull)*iris;
          bright=.54+.53*seed.w;
          a+=u*4.+time*3.;
        #endif
        mat2 m=rotate(a);
        p.xy=m*p.xy;n.xy=m*n.xy;
        m=rotate(a*.48+seed.y*13.);
        p.xz=m*p.xz;n.xz=m*n.xz;
        float kind=fract(seed.z*581.225+seed.x*67.13);
        vec3 col=mix(vec3(.16,.07,.44),vec3(.69,.53,1.),seed.w*seed.w);
        if(kind>.82)col=kind>.92?vec3(.84,1.04,.24):vec3(1.17,.47,.086);
        tint=col*bright*(.62+.48*max(0.,n.z)+.31*max(0.,n.y)-.16*n.x);
        gl_Position=projectionMatrix*viewMatrix*vec4(center+p*size,1.);
      }`,
        fragmentShader: `
        varying vec3 tint,local;
        void main(){
          vec3 a=abs(local);
          float edge=max(min(a.x,a.y),min(a.z,max(a.x,a.y)));
          gl_FragColor=vec4(tint+.215*smoothstep(.435,.5,edge),1.);
        }`
      })
    )
    stream.frustumCulled = false
    return stream
  }
  const intake = vortex(890, false)
  const field = vortex(8500, true)
  // Aperture haze, edge falloff and longitudinal streaks at the two speed peaks.
  const veil = mesh(
    plane,
    new T.ShaderMaterial({
      transparent: true,
      depthTest: false,
      depthWrite: false,
      toneMapped: false,
      uniforms: { time: clock, aspect: { value: aspect }, display: { value: 0 } },
      vertexShader: `varying vec2 st;void main(){st=uv;gl_Position=vec4(position.xy*2.,0.,1.);}`,
      fragmentShader: `
    uniform float aspect,time,display;
    varying vec2 st;
    void main(){
      vec2 q=st-.5;
      vec2 p=q*vec2(aspect,1.)/min(aspect,1.);
      float r=length(q);
      float vignette=smoothstep(.22,.73,r)*.63;
      float lower=1.-smoothstep(.00,.235,st.y);
      float speed=.45*(1.-smoothstep(.1,2.65,time))
        +.72*smoothstep(5.97,7.0,time)*(1.-smoothstep(7.05,7.96,time));
      float angle=atan(p.y,p.x);
      float d=length(p);
      float lane=angle*68.+cos(angle*25.);
      float line=fract(lane);
      float key=fract(sin(floor(lane)*52.)*3870.);
      float streak=(1.-smoothstep(.007,.063,abs(line-.5)))
        *smoothstep(.265,.72,d)*max(0.,1.-5.*abs(fract(d*.64-time*1.21+key)-.5));
      float glass=display*.32*exp(-10.*max(0.,max(.5*abs(q.x)-.14,abs(q.y)-.071)));
      float a=min(.84,vignette+lower*.64+glass);
      vec3 c=vec3(.04,.017,.086)+vec3(.07,.03,.15)*speed;
      float b=streak*speed;
      gl_FragColor=vec4(mix(c,vec3(.78,.66,1.),b),max(a,b));
    }`
    })
  )
  veil.frustumCulled = false
  veil.renderOrder = 100
  const motes = new Float32Array(3600)
  for (let i = 0; i < motes.length; i += 3) {
    const angle = random() * tau,
      radius = 1 + random() * 6.7
    motes.set([cos(angle) * radius, sin(angle) * radius, random() * 45], i)
  }
  const dustGeometry = new T.BufferGeometry()
  dustGeometry.setAttribute('position', new T.BufferAttribute(motes, 3))
  const dust = new T.Points(
    dustGeometry,
    new T.PointsMaterial({ color: 0xffb361, size: 0.033, opacity: 0.93, ...add })
  )
  scene.add(dust)

  // Lay out the actual prompt on a stack of shallow, chamfered token bodies.
  // Text is measured in the loaded UI face before mapping it onto each face.
  const pencil = document.createElement('canvas').getContext('2d')
  const face = 'Memdex, Inter, Arial, sans-serif'
  const labels = {
    comic: 'Комикс',
    photo: 'Фотореализм',
    lowres: 'Низкое качество',
    random: 'Случайный',
    custom: 'Свой стиль'
  }
  const artistic = String(labels[style] || style || labels.comic)
  const shorten = (s, n) =>
    Array.from(s).length <= n
      ? s
      : Array.from(s)
          .slice(0, n - 1)
          .join('') + '…'
  const terms = String(prompt || '')
    .trim()
    .split(/\s+/u)
    .filter(Boolean)
  const wordScale = H > 1600 && terms.length < 13 ? 1.17 : 1
  const rowW = min(W * 0.874, 1620) / wordScale,
    gap = 21
  const maxRows = H > 1690 ? 5 : H > 1400 ? 4 : 3
  const rows = [{ width: 0, terms: [] }]
  pencil.font = '800 55px ' + face
  for (let i = 0; i < terms.length; i++) {
    let row = rows[rows.length - 1]
    const caption = shorten(terms[i], 28)
    const w = Math.min(rowW, Math.ceil(pencil.measureText(caption).width) + 78)
    if (row.width > 0 && row.width + gap + w > rowW) {
      if (rows.length === maxRows) {
        const last = row.terms[row.terms.length - 1]
        if (!last.caption.endsWith('…')) last.caption += '…'
        break
      }
      row = { width: 0, terms: [] }
      rows.push(row)
    }
    row.width += (row.width ? gap : 0) + w
    row.terms.push({ caption, w })
  }
  const items = []
  const faceColors = ['#d5ff48', '#f4f2ff', '#c19fff', '#d5ff48', '#c7afff']
  function plate(x, y, w, h, caption, kind) {
    const i = items.length,
      cartridge = kind !== 'word'
    const shape = new T.Shape(),
      bevel = cartridge ? 19 : 14
    shape.moveTo(-w / 2 + bevel, -h / 2)
    for (const [u, v] of [
      [w / 2 - bevel, -h / 2],
      [w / 2, -h / 2 + bevel],
      [w / 2, h / 2 - bevel],
      [w / 2 - bevel, h / 2],
      [-w / 2 + bevel, h / 2],
      [-w / 2, h / 2 - bevel],
      [-w / 2, -h / 2 + bevel],
      [-w / 2 + bevel, -h / 2]
    ])
      shape.lineTo(u, v)
    const body = group()
    const thick = cartridge ? 27 : 16
    const hull = new T.ExtrudeGeometry(shape, { depth: thick, bevelThickness: 3, bevelSize: 3, bevelSegments: 2 })
    mesh(hull, cartridge ? steel : graphite, 0, 0, -thick, body)
    const map = texture(w * 1.45, h * 1.45, (c, tw, th) => {
      c.scale(tw / w, th / h)
      const outline = cartridge ? '#c4a6ff' : faceColors[i % faceColors.length]
      function panel(pad, col) {
        c.fillStyle = col
        c.beginPath()
        c.moveTo(bevel, pad)
        for (const [u, v] of [
          [w - bevel, pad],
          [w - pad, bevel],
          [w - pad, h - bevel],
          [w - bevel, h - pad],
          [bevel, h - pad],
          [pad, h - bevel],
          [pad, bevel]
        ])
          c.lineTo(u, v)
        c.closePath()
        c.fill()
      }
      panel(0, outline)
      const gradient = c.createLinearGradient(0, 0, w * 0.15, h)
      gradient.addColorStop(0, cartridge ? '#5c428f' : '#ffffff77')
      gradient.addColorStop(0.45, cartridge ? '#21173d' : '#ffffff00')
      gradient.addColorStop(1, cartridge ? '#141129' : '#201c4914')
      panel(4, gradient)
      const ink = '#131024'
      if (kind === 'photo') {
        c.save()
        c.beginPath()
        c.roundRect(24, 9, w - 48, h - 18, 11)
        c.clip()
        const rw = reference.naturalWidth || reference.width,
          rh = reference.naturalHeight || reference.height
        const fit = max((w - 48) / rw, (h - 18) / rh)
        c.drawImage(reference, (w - rw * fit) / 2, (h - rh * fit) / 2, rw * fit, rh * fit)
        c.restore()
        for (const side of [10, w - 17]) for (let j = 19; j < h - 11; j += 19) rect(c, side, j, 7, 9, 2, '#e6deff')
      } else {
        const shift = cartridge ? 38 : 0
        if (cartridge) {
          // Three pigment wafers identify the style cartridge.
          for (let n = 0; n < 3; n++) {
            c.fillStyle = ['#f6f0ff', '#b087ff', '#d4ff40'][n]
            c.beginPath()
            c.arc(44 + n * 16, h / 2 - 7 + 12 * (n % 2), 17, 0, tau)
            c.fill()
          }
          rect(c, 99, 23, 2, h - 46, 1, '#d5b8ff70')
          for (let a = 0; a < 7; a++) rect(c, w - 86 + a * 8, h - 15, 5, 6, 1, a > 4 ? '#c9ff31' : '#8d72cf')
        } else {
          for (let a = 0; a < 3; a++) rect(c, 18 + a * 7, h - 14, 4, 5, 1, ink + '77')
          rect(c, w - 28, 12, 12, 4, 1, ink + '55')
        }
        c.fillStyle = cartridge ? '#ffffff' : ink
        c.font = (cartridge ? '740 50px ' : '800 55px ') + face
        c.letterSpacing = '-1.5px'
        c.textAlign = 'center'
        c.textBaseline = 'middle'
        c.fillText(caption, w / 2 + shift, h * 0.5 + 2, w - (cartridge ? 148 : 47))
      }
      c.save()
      c.globalCompositeOperation = 'source-atop'
      c.fillStyle = '#ffffff16'
      c.beginPath()
      c.moveTo(w * 0.48, 0)
      c.lineTo(w * 0.62, 0)
      c.lineTo(w * 0.43, h)
      c.lineTo(w * 0.31, h)
      c.fill()
      c.restore()
    })
    const tag = mesh(
      plane,
      basic(0xffffff, { map, alphaTest: 0.4, fog: false, transparent: true }),
      0,
      0,
      3.32,
      body
    )
    tag.renderOrder = 110
    tag.scale.set(w, h, 1)
    const shade = mesh(
      plane,
      basic(0x030014, { map: halo, opacity: 0.85, transparent: true, depthWrite: false }),
      0,
      0,
      -thick - 7,
      body
    )
    shade.scale.set(w * 1.66, h * 2.35, 1)
    items.push({ body, x, y, cartridge, phase: random() * tau })
  }
  const pitch = 119 * wordScale
  const centerY = H * (H < 1330 ? 0.431 : 0.456)
  rows.forEach((row, j) => {
    let x = -row.width / 2
    for (const { w, caption } of row.terms) {
      plate((x + w / 2) * wordScale, centerY + (j - (rows.length - 1) * 0.5) * pitch, w, 91, caption, 'word')
      x += w + gap
    }
  })
  pencil.font = '740 50px ' + face
  const styleTitle = shorten(artistic, 25)
  const styleW = min(rowW - (reference ? 231 : 0), max(376, pencil.measureText(styleTitle).width + 173))
  const styleY = centerY + ((rows.length - 1) * pitch) / 2 + min(190, H * 0.146)
  plate(reference ? -119 : 0, styleY, styleW, 123, styleTitle, 'style')
  if (reference) plate(styleW / 2 + 18, styleY, 202, 162, '', 'photo')

  const focus = new T.Vector3(),
    home = new T.Vector3(),
    end = new T.Vector3()
  const tilt = new T.Quaternion(),
    angles = new T.Euler()
  function render(t) {
    const s = (a, b) => smooth(t, a, b),
      u = (a, b) => lerp(t, a, b)
    const plunge = 1 - (1 - u(0, 3.17)) ** 2.06
    const approach = u(0, 6.02)
    const dive = u(5.72, 8.2) ** 2.03
    const align = s(5.57, 7.19)
    const close = s(2.3, 3.33) * (1 - s(4.79, 6.07))
    const opening = s(2.1, 5.46)
    clock.value = t
    pull.value = s(3.64, 5.43)
    iris.value = s(1.92, 3.01) * (1 - s(5.87, 6.68))
    const pos = 1 - plunge
    const x = (3.13 * sin(2.4 * t - 1.15) * pos + 0.82 * sin(t * 1.03)) * (1 - align)
    const y = (3.46 * pos + 0.61 * sin(1.67 * t + 0.44) - 0.56) * (1 - align)
    const z = 13.78 + 31.36 * pos - 2.18 * approach - 28.27 * dive
    const fov = 57 + 11 * pos + 2.8 * close + 12 * s(5.83, 7.57)
    const half = tan((PI * fov) / 360)
    const yCenter = 0.47 + (0.046 - 0.087 * sat((H - 1080) / 620)) * (1 - align)
    veil.material.uniforms.display.value = close
    camera.fov = (2 * atan((half * H) / 1080) * 180) / PI
    camera.setViewOffset(W, H, 0, H * (0.5 - yCenter), W, H)
    camera.position.set(x, y, z)
    focus.set(-x * 0.28, -0.38 * pos, z - 13.6)
    camera.lookAt(focus)
    camera.rotateZ(
      (-0.281 * cos(2.42 * t) * pos - 0.039 * sin(t * 1.32)) * (1 - align) + 0.53 * sin(PI * align) + 0.46 * align
    )
    camera.updateMatrixWorld()
    sweep.position.set(-x + 1.25 * sin(t * 2.4), 4.2, z - 4)
    const drive = s(4.25, 6.24)
    stator.rotation.z = 0.164 * t + 0.37 * drive
    teeth.rotation.z = -0.36 * t - 0.84 * drive - 2.2 * dive
    inner.rotation.z = 0.56 * t + 1.86 * drive + 3 * dive
    for (const { vane, a } of blades) {
      const angle = a + 0.62 * opening + 0.112 * t
      const radius = 1.45 + 3.61 * opening
      vane.position.x = sin(angle) * radius
      vane.position.y = cos(angle) * radius
      vane.rotation.z = -angle + 0.26 * opening
      vane.visible = opening < 0.94
    }
    const spark = sin(PI * s(5.37, 6.98))
    plasma.intensity = 7 + 3 * cos(t * 3) + 19 * opening + 32 * spark
    hot.material.opacity = (0.35 + 0.13 * sin(t * 3.1) + 0.19 * drive) * (1 - align)
    glint.material.opacity = 0.62 * spark
    burning.material.opacity = (0.08 + 0.43 * pull.value) * (1 - align)
    dust.rotation.z = 0.051 * t
    intake.visible = iris.value > 0.002
    field.visible = t > 1.6
    const depth = min(6.45, z - 1.92)
    const px = (2 * depth * half) / 1080
    const count = max(items.length - 1, 1)
    for (let i = 0; i < items.length; i++) {
      const { body, x, y, cartridge, phase } = items[i]
      const index = i / count
      const arrive = u(2.51 + index * 0.5, 3.22 + index * 0.5)
      const leave = u(4.13 + index * 0.93, 5.28 + index * 0.93)
      body.visible = arrive > 0 && leave < 1
      if (!body.visible) continue
      const slip = (1 - arrive) ** 3
      const fly = leave * leave * (2 - leave)
      const offsetX = x < 0 ? -1 : x > 0 ? 1 : i % 2 ? -1 : 1
      const turn = phase + leave * 3.9
      home
        .set(
          (x + offsetX * W * 0.86 * slip + 3 * sin(t * 2 + phase)) * px,
          (H * yCenter - y + H * 0.27 * slip + 3 * cos(t * 2.15 + phase)) * px,
          -depth + 0.059 * sin(phase + t * 1.82)
        )
        .applyQuaternion(camera.quaternion)
        .add(camera.position)
      const arc = sin(PI * leave)
      end.set(0.13 * cos(turn), 0.13 * sin(turn), -3.82)
      body.position.copy(home).lerp(end, fly)
      body.position.x += arc * (1.32 * cos(turn) + 0.63 * offsetX)
      body.position.y += arc * (1.21 * sin(turn) + 1.17)
      body.quaternion.copy(camera.quaternion)
      tilt.setFromEuler(
        angles.set(
          -0.11 + 0.067 * cos(phase + t * 2.4) + 0.59 * slip + 0.85 * arc,
          (-0.133 * x) / W + offsetX * 1.42 * slip + 0.093 * sin(t + phase) + 2.53 * fly,
          0.038 * sin(phase + t * 1.47) - offsetX * 0.57 * slip + 3.57 * fly,
          'YXZ'
        )
      )
      body.quaternion.multiply(tilt)
      const bounce = 1 + 0.055 * sin(PI * arrive * 3) * (1 - arrive)
      const scale = (cartridge ? 1.02 : wordScale) * bounce * (1 - 0.29 * slip) * (1 - 0.99 * fly)
      body.scale.setScalar(px * scale)
    }
    renderer.render(scene, camera)
  }
  return render
}

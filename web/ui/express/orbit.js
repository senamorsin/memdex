// Keep 38° on the short side so the globe and both parcel cuts match across shots.
// Earth maps credited in ./orbit_maps/sources.txt.
export function makeOrbit(T, renderer, parcel, portraitAspect = 0) {
  const portrait = portraitAspect > 0,
    aspect = portrait ? portraitAspect : 16 / 9,
    fov = portrait ? T.MathUtils.radToDeg(2 * Math.atan(Math.tan((19 * Math.PI) / 180) / aspect)) : 38
  const scene = new T.Scene(),
    cam = new T.PerspectiveCamera(fov, aspect, 0.015, 185),
    V = (...a) => new T.Vector3(...a),
    pi = Math.PI,
    cl = (x) => Math.max(0, Math.min(1, x)),
    sm = (x) => {
      x = cl(x)
      return x * x * (3 - 2 * x)
    },
    mix = (a, b, t) => a + (b - a) * t
  const group = new T.Group()
  scene.add(group, parcel)
  const mat = (o) => new T.ShaderMaterial({ toneMapped: false, ...o })
  const load = new T.TextureLoader(),
    pending = []
  function texture(name) {
    let tex
    pending.push(
      new Promise((ok, err) => {
        tex = load.load(new URL('./orbit_maps/' + name, import.meta.url).href, ok, undefined, err)
      })
    )
    tex.wrapS = T.RepeatWrapping
    tex.anisotropy = 2
    return tex
  }
  const sun = { value: V(-1, 0.5, 0.21).normalize() },
    time = { value: 0 },
    uvLight = { value: new T.Vector2() },
    uDir = { value: 1 },
    color = { value: V() },
    routeOpacity = { value: 1 }
  const u = {
    day: { value: texture('earth_atmos_2048.jpg') },
    lights: { value: texture('earth_lights_2048.png') },
    cloud: { value: texture('earth_clouds_1024.png') },
    spec: { value: texture('earth_specular_2048.jpg') },
    sun,
    time
  }
  const ready = Promise.all(pending)
  const basic = `varying vec2 st;varying vec3 w,n;void main(){st=uv;n=normalize(mat3(modelMatrix)*normal);vec4 q=modelMatrix*vec4(position,1.0);w=q.xyz;gl_Position=projectionMatrix*viewMatrix*q;}`
  function mesh(group, geo, material, order) {
    const m = new T.Mesh(geo, material)
    group.add(m)
    m.renderOrder = order
    return m
  }
  // Assemble the day, ocean specular, cloud shadows and city-light layers in screen colour space
  const sph = new T.SphereGeometry(3, 144, 96),
    earth = mesh(
      group,
      sph,
      mat({
        uniforms: u,
        vertexShader: basic,
        fragmentShader: `
 varying vec3 n,w; varying vec2 st;
 uniform sampler2D day,lights,spec,cloud;uniform vec3 sun;uniform float time;
 void main(){
 vec3 N=normalize(n),V=normalize(cameraPosition-w);
 float lit=dot(N,sun),nv=max(.0,dot(N,V)),f=1.-nv;
 vec3 land=texture2D(day,st).rgb;
 float ocean=texture2D(spec,st).r;
 float l=smoothstep(-.23,.68,lit),twil=smoothstep(-.35,.0,lit);
 vec2 uv=st+vec2(.001*time,0.);
 float cl=texture2D(cloud,uv).a;
 float shade=texture2D(cloud,uv+vec2(-.0013,.0008)).a;
 float light=clamp((texture2D(lights,st).r-.124)*1.35,0.,1.);
 vec3 base=mix(land*vec3(.82,.93,.97),vec3(.027,.128,.29)+land.b*vec3(.015,.14,.44),ocean*.93);
 vec3 dark=vec3(.016,.021,.074)+land*vec3(.037,.058,.14)+vec3(.023,.032,.1)*cl;
 vec3 dusk=vec3(.33,.19,.28)*pow(max(0.,1.-abs(lit+.04)),13.)*(.13+.75*f);
 vec3 col=mix(dark,base*(.47+.65*max(lit,.0))*(1.-shade*.5),l);
 col+=vec3(1.,.683,.304)*pow(light,.68)*(1.-smoothstep(-.19,.065,lit))*(1.-cl*.78);
 col=mix(col,vec3(.90,.954,1.)*(.47+.68*max(0.,lit)),clamp(1.35*cl,0.,1.)*twil);
 float specular=max(0.,dot(N,normalize(V+sun)));
 col+=vec3(1.,.91,.8)*ocean*(.22*pow(specular,45.)+.21*pow(specular,185.))*twil;
 col+=vec3(.097,.3,.725)*pow(f,2.6)*(.42+.8*l);
 col+=vec3(.42,.66,1.)*pow(f,7.)*(.46+.6*l)+dusk;
 col+=vec3(.61,.84,1.)*pow(f,24.)*(.31+.69*twil);
 gl_FragColor=vec4(col,1.);
 }`
      }),
      0
    )
  earth.rotation.set(1.3, -pi * 0.69, -0.18)
  const atmos = mesh(
    group,
    new T.SphereGeometry(3.39, 128, 80),
    mat({
      vertexShader: basic,
      uniforms: { sun },
      transparent: true,
      depthWrite: false,
      blending: T.AdditiveBlending,
      side: T.BackSide,
      fragmentShader: `
 varying vec3 w;uniform vec3 sun;void main(){
 vec3 v=normalize(w-cameraPosition); vec3 closest=cameraPosition-v*dot(cameraPosition,v);
 float h=max(0.,length(closest)-3.);float illum=smoothstep(-.5,.75,dot(normalize(closest),sun));
 vec3 col=vec3(.067,.143,.39)*exp(-10.*h)+vec3(.14,.39,1.)*exp(-42.*h)+vec3(.8,.9,1.)*exp(-180.*h);
 gl_FragColor=vec4(col*(.25+.83*illum)*(1.-smoothstep(.19,.38,h)),1.);
 }`
    }),
    1
  )
  const bg = mesh(
    scene,
    new T.PlaneGeometry(2, 2),
    mat({
      depthTest: false,
      depthWrite: false,
      uniforms: { time, uvLight, dir: uDir, screenAspect: { value: aspect } },
      vertexShader: `varying vec2 st;void main(){st=uv;gl_Position=vec4(position.xy,.999,1.);}`,
      fragmentShader: `varying vec2 st;uniform float time,dir,screenAspect;uniform vec2 uvLight;
 float hash(vec2 p){vec3 p3=fract(vec3(p.xyx)*.1031);p3+=dot(p3,p3.yzx+33.33);return fract((p3.x+p3.y)*p3.z);}
 float dust(vec2 p,float sz,float amt){p*=sz;vec2 cell=floor(p),r=fract(p)-.14-.72*vec2(hash(cell),hash(cell+512.));float h=hash(cell+781.);
 return step(.78,h)*exp(-dot(r,r)*amt)*(h-.78)*4.6;}
 void main(){vec2 uv=st*vec2(screenAspect,1.);
 float v=max(0.,1.-length(st-.5)*1.45);
 vec3 col=vec3(.014,.01,.044)+vec3(.06,.048,.115)*v;
 vec2 drift=vec2(time*.12*dir,time*.027);
 float roll=sin(time*3.14159)*.095*dir;
 mat2 turn=mat2(cos(roll),sin(roll),-sin(roll),cos(roll));
 vec2 sky=screenAspect<1. ? (st-.5)*vec2(screenAspect,1.)*1.35 : uv-vec2(.88889,.5);
 vec2 star=turn*sky+vec2(.88889,.5);
 float band=exp(-abs(star.y-.44-.45*(star.x-.9))*4.);
 col+=vec3(.05,.027,.122)*band;
 col+=vec3(.28,.25,.44)*band*dust(star+drift*.37,148.,80.);
 col+=vec3(.08,.028,.15)*pow(max(0.,1.-abs(st.x*.55+st.y-1.18)),4.);
 col+=vec3(.065,.19,.3)*exp(-length(uv-uvLight)*4.);
 col+=vec3(.71,.84,1.)*(dust(star+drift,44.,288.)*.86+dust(star+drift*1.44,89.,175.)*.54);
 col+=vec3(.76,.62,1.)*.86*dust(star+drift*.58,17.,424.);
 gl_FragColor=vec4(col,1.);
 }`
    }),
    -5
  )
  bg.frustumCulled = false
  const geometry = new T.BufferGeometry(),
    pos = [],
    tu = [],
    idx = []
  const raw = (t) => {
    const th = (t - 0.5) * 2.79,
      r = 3.016 + 1.06 * Math.pow(Math.max(0, Math.sin(t * pi)), 0.87)
    return V(Math.sin(th) * r, 0, Math.cos(th) * r)
  }
  for (let j = 0; j <= 240; j++) {
    const t = j / 240,
      v = raw(t)
    pos.push(...v, ...v)
    tu.push(t, -1, t, 1)
    const i = j * 2
    if (j > 0) idx.push(i - 2, i - 1, i, i, i - 1, i + 1)
  }
  geometry.setIndex(idx)
  geometry.setAttribute('position', new T.Float32BufferAttribute(pos, 3))
  geometry.setAttribute('uv', new T.Float32BufferAttribute(tu, 2))
  const offset = { value: V() },
    head = { value: 0 },
    sgn = { value: 1 },
    trail = mesh(
      group,
      geometry,
      mat({
        uniforms: { head, sgn, offset, color, routeOpacity },
        side: T.DoubleSide,
        transparent: true,
        depthWrite: false,
        blending: T.AdditiveBlending,
        vertexShader: `varying vec2 st;
 uniform vec3 offset;uniform float head; void main(){st=uv;vec4 q=modelViewMatrix*vec4(position,1.);vec3 N=mat3(modelViewMatrix)*vec3(0.,1.,0.);vec3 tangent=normalize(cross(N,q.xyz-mat3(viewMatrix)*vec3(0.,0.,-cameraPosition.z))); float f=uv.x-head,k=exp(-110.*f*f); q.xyz+=k*offset; tangent=tangent*10.-220.*f*k*offset;vec3 side=normalize(cross(tangent,q.xyz));q.xyz+=.151*side*uv.y;gl_Position=projectionMatrix*q;}`,
        fragmentShader: `varying vec2 st;uniform float head,sgn,routeOpacity;uniform vec3 color;
 void main(){float dist=(head-st.x)*sgn,y=abs(st.y);float line=exp(-y*y*130.),halo=exp(-y*4.);
 float bead=pow(abs(cos(dist*58.)),16.);
 float dotty=step(.54,fract(dist*66.));
 vec3 light=color*(.18+.67*bead)*exp(-y*2.)+mix(color,vec3(1.),.20)*(line+.51*halo);
 vec3 col=mix(vec3(.8,.95,1.)*line*dotty*.29,light,smoothstep(-.009,.001,dist));
 col*=routeOpacity;
 gl_FragColor=vec4(col*(1.-smoothstep(.69,1.,y))*smoothstep(0.,.041,min(st.x,1.-st.x)),1.);
 }`
      }),
      3
    )
  const halo = mesh(
    scene,
    new T.PlaneGeometry(2, 2),
    mat({
      uniforms: { color },
      transparent: true,
      depthWrite: false,
      blending: T.AdditiveBlending,
      vertexShader: basic,
      fragmentShader: `varying vec2 st;uniform vec3 color;void main(){vec2 d=st-.5;float a=length(d)*2.;gl_FragColor=vec4(color*pow(1.-min(1.,a),2.6)*smoothstep(.02,.29,a),.69);}`
    }),
    4
  )
  const flare = mesh(
    scene,
    new T.PlaneGeometry(2, 2),
    mat({
      transparent: true,
      depthWrite: false,
      blending: T.AdditiveBlending,
      vertexShader: basic,
      fragmentShader: `varying vec2 st;
 void main(){vec2 d=(st-.5)*2.;float a=length(d);
 vec3 col=vec3(.26,.47,1.)*(.44*exp(-a*4.)+.46*exp(-a*11.))+vec3(1.,.88,.7)*(exp(-a*31.)+exp(-a*a*3700.)*4.);
 col+=vec3(.44,.5,.89)*exp(-abs(d.y)*144.)*exp(-abs(d.x)*5.);
 gl_FragColor=vec4(col*(1.-smoothstep(.6,1.,a)),1.);}`
    }),
    5
  )
  // The parcel becomes subpixel in the wide shot. The glow tracks its exact
  // world position, independently of the parcel mesh and the camera distance.
  const beacon = mesh(
    scene,
    new T.PlaneGeometry(2, 2),
    mat({
      uniforms: { power: { value: 0 }, time, color },
      transparent: true,
      depthWrite: false,
      blending: T.AdditiveBlending,
      vertexShader: basic,
      fragmentShader: `
   varying vec2 st;
   uniform float power,time;uniform vec3 color;
   void main(){
    vec2 p=2.*st-1.;float r=length(p);
    float core=1.-smoothstep(.061,.115,r);
    float bloom=exp(-5.6*r);
    float pulse=fract(time*6.);
    float ring=(1.-pulse)*(1.-smoothstep(.008,.033,abs(r-.18-pulse*.56)));
    vec3 col=color*(bloom*1.9+ring*.68)+vec3(1.)*core;
    gl_FragColor=vec4(col*(1.-smoothstep(.78,1.,r)),power);
   }`
    }),
    6
  )
  const nodes = [0, 1].map((i) => {
    const o = new T.Group()
    o.position.copy(raw(i))
    o.lookAt(o.position.clone().multiplyScalar(2))
    group.add(o)
    const dot = mesh(
      o,
      new T.SphereGeometry(0.042, 16, 12),
      new T.MeshBasicMaterial({ color: 0xd2fa48, toneMapped: false }),
      1
    )
    for (let j = 0; j < 3; j++)
      mesh(
        o,
        new T.RingGeometry(0.189, 0.201, 64),
        new T.MeshBasicMaterial({
          color: 0xd2fa48,
          toneMapped: false,
          side: T.DoubleSide,
          transparent: true,
          depthWrite: false
        }),
        2
      )
    return o
  })
  const hemi = new T.HemisphereLight(0xe3eeff, 0xaebfff, 1.38),
    key = new T.DirectionalLight(0xfff9e1, 2.1),
    rim = new T.DirectionalLight(0xbdafff, 3.1)
  key.position.set(-5, 6, 7)
  rim.position.set(4, 3, -4)
  scene.add(hemi, key, rim)
  const F = Math.tan((cam.fov * pi) / 360)
  const shortF = portrait ? aspect * F : F
  const mist = cloudPass(T, renderer)
  const dFromSize = (diameter) => 3 * Math.sqrt(1 + 1 / (diameter * shortF) ** 2)
  function render(p, back = false, hideParcel = false) {
    p = cl(p)
    const sign = back ? -1 : 1
    time.value = p
    uDir.value = sgn.value = sign
    if (back) color.value.set(0.77, 0.54, 1)
    else color.value.set(0.78, 1, 0.1)
    sun.value.set(-0.85 * sign, 0.52, 0.19).normalize()

    // Start on a clean disc spanning 76% of the short side. Follow its
    // destination towards the lens, then fly down to the cloud deck.
    const enter = 1 - sm(p / 0.22)
    const exit = back ? sm((p - 0.76) / 0.24) : 0
    const close = back ? enter + exit : 0
    // On a narrow viewport hold the complete arc a little longer before diving.
    const dive = back ? 0 : portrait ? sm((p - 0.712) / 0.153) : sm((p - 0.641) / 0.232)
    const bend = back ? 0 : portrait ? sm((p - 0.68) / 0.16) : sm((p - 0.59) / 0.251)
    const fogStart = portrait ? 0.801 : 0.781
    const fog = back ? 0 : cl((p - fogStart) / (1 - fogStart))
    const q = back ? sm((p + 0.04) / 1.08) : sm((p - 0.025) / 0.793)
    const a = back ? 0.021 + 0.958 * q : q
    const t = back ? 1 - a : a
    head.value = t
    routeOpacity.value = back ? 1 - sm(close / 0.85) : sm((p - 0.012) / 0.105) * (1 - sm((p - 0.735) / 0.105))
    const diameter = back
      ? 0.701 + 0.15 * enter + 0.064 * exit
      : 0.675 + 0.085 * enter + (portrait ? -0.018 : 0.031) * sm(p / 0.58)
    const dist = mix(dFromSize(diameter), 3.12, dive)
    const center = back ? 1 - close : (1 - enter) * (1 - dive)
    let camX = 0.5 + center * sign * (portrait ? 0.018 : 0.045) * Math.cos(pi * q)
    let height = 0.5 + center * (portrait ? aspect * 0.055 : back ? 0.095 : 0.09)
    const tilt = mix(-0.741 + 0.18 * enter + 0.09 * exit, 0, bend)
    const yaw = back ? -0.17 * Math.cos(q * pi) : mix(mix(0.205, -0.16, q), -1.395, bend)
    const bank = back ? 0.32 - 0.28 * (q - 0.5) : -0.49 + 0.58 * q - 0.39 * bend
    earth.rotation.y = (back ? -pi * 0.58 : -pi * 0.69) - sign * (q - 0.5) * 0.96
    group.rotation.set(tilt, yaw, bank, 'ZXY')
    group.updateMatrixWorld(true)
    const src = raw(t).applyMatrix4(group.matrixWorld)
    if (!back) {
      const follow = portrait ? sm((p - 0.723) / 0.1) : sm((p - 0.69) / 0.13)
      const track = follow * (1 - sm((p - 0.892) / 0.075))
      camX = mix(camX, 0.5 - src.x / ((dist - src.z) * 2 * aspect * F), track)
      height = mix(height, 0.5 + src.y / ((dist - src.z) * 2 * F), track)
    }
    cam.position.set(0, 0, dist)
    cam.updateProjectionMatrix()
    cam.projectionMatrix.elements[8] = 1 - 2 * camX
    cam.projectionMatrix.elements[9] = 2 * height - 1
    cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert()
    cam.updateMatrixWorld()

    const z = mix(src.z, dist * 0.79, close)
    const depth = dist - z
    const box = src.clone()
    box.z = z
    if (close > 0) {
      const x = mix(camX + src.x / ((dist - src.z) * 2 * aspect * F), 0.5, close)
      const y = mix(height - src.y / ((dist - src.z) * 2 * F), 0.5, close)
      box.x = (x - camX) * depth * 2 * aspect * F
      box.y = (height - y) * depth * 2 * F
    }
    // Closed parcel spans 31% of the desktop width, or 55.1% on a phone.
    const detail = back ? 1 - sm(p / 0.187) + sm((p - 0.814) / 0.186) : 0
    const packScale = depth * 0.14520265 * mix(0.001, 1, detail * detail)
    parcel.visible = !hideParcel && fog < 0.55
    parcel.position.copy(box)
    parcel.scale.setScalar(packScale)
    const sway = p === 1 ? 0 : Math.sin(pi * 2 * p)
    parcel.rotation.set(-0.34 + 0.15 * sway, -0.52 - 0.26 * sway, 0.12 - 0.22 * sway, 'YXZ')
    offset.value.copy(box).sub(src)
    trail.visible = routeOpacity.value > 0.001
    beacon.position.copy(box)
    beacon.scale.setScalar((portrait ? 0.105 : 0.059) * depth * aspect * F)
    beacon.material.uniforms.power.value = back
      ? 1 - sm(detail / 0.38)
      : sm(p / 0.068) * (1 - sm((p - 0.8) / 0.06))
    halo.visible = back && detail > 0.001 && detail < 0.999 && !hideParcel
    halo.position.copy(box)
    halo.position.z += packScale * 0.21
    halo.scale.setScalar(packScale * 2.3 * Math.pow(Math.sin(pi * detail), 0.4))
    const angle = (back ? 0.57 : 2.55) + 0.215 * sway
    const flareRad = 3 * Math.sqrt(1 - 9 / (dist * dist)) * 1.009
    flare.position.set(flareRad * Math.cos(angle), flareRad * Math.sin(angle), 9 / dist + 0.03)
    flare.scale.setScalar(2.22)
    uvLight.value.set(
      camX * aspect + flare.position.x / ((dist - flare.position.z) * 2 * F),
      1 - height + flare.position.y / ((dist - flare.position.z) * 2 * F)
    )
    nodes.forEach((o) => {
      o.visible = trail.visible
      o.children[0].scale.setScalar(routeOpacity.value)
      o.children[0].material.color.setHex(back ? 0xc78eff : 0xd2fa48)
      o.children.slice(1).forEach((m, i) => {
        const k = (p * 4 + i / 3) % 1
        m.material.color.copy(o.children[0].material.color)
        m.scale.setScalar(0.22 + 1.25 * k)
        m.material.opacity = 0.9 * (1 - k) * routeOpacity.value
      })
    })
    renderer.setClearColor(0x040313, 1)
    renderer.render(scene, cam)
    if (fog > 0) mist(fog, portraitAspect)
  }
  return {
    ready,
    render,
    prepare(warmScene) {
      warmScene(scene, cam)
    }
  }
}

// A periodic density field shared between all the rays. Bake five octaves once,
// then sample the actual cloud volume along each camera ray during the dive.
function cloudField(T) {
  const n = 64,
    n2 = n * n,
    data = new Uint8Array(n2 * n)
  let seed = 349
  for (let k = 4; k <= n; k *= 2) {
    const layer = new Float32Array(k ** 3),
      weight = 123 * (4 / k) ** 0.91
    for (let i = 0; i < layer.length; i++) {
      seed = (Math.imul(1664525, seed) + 1013904223) >>> 0
      layer[i] = weight * (seed / 4294967296)
    }
    const cell = new Int32Array(n),
      next = new Int32Array(n),
      blend = new Float32Array(n)
    for (let i = 0; i < n; i++) {
      cell[i] = (i * k) / n
      next[i] = (cell[i] + 1) % k
      const d = (i * k) / n - cell[i]
      blend[i] = d * d * (3 - 2 * d)
    }
    const slice = new Float32Array(k)
    for (let z = 0; z < n; z++) {
      const z0 = cell[z] * k * k,
        z1 = next[z] * k * k
      for (let y = 0; y < n; y++) {
        const y0 = cell[y] * k,
          y1 = next[y] * k
        const row = n2 * z + n * y
        for (let i = 0; i < k; i++) {
          const a = layer[z0 + y0 + i] * (1 - blend[y]) + layer[z0 + y1 + i] * blend[y]
          const b = layer[z1 + y0 + i] * (1 - blend[y]) + layer[z1 + y1 + i] * blend[y]
          slice[i] = a * (1 - blend[z]) + b * blend[z]
        }
        for (let x = 0; x < n; x++) {
          const density = slice[cell[x]] * (1 - blend[x]) + slice[next[x]] * blend[x]
          data[row + x] = Math.min(255, data[row + x] + density)
        }
      }
    }
  }
  const field = new T.Data3DTexture(data, n, n, n)
  field.format = T.RedFormat
  field.wrapS = field.wrapT = field.wrapR = T.RepeatWrapping
  field.magFilter = field.minFilter = T.LinearFilter
  field.needsUpdate = true
  return field
}

const passes = new WeakMap()
function cloudPass(T, renderer) {
  if (passes.has(renderer)) return passes.get(renderer)
  const target = new T.WebGLRenderTarget(512, 288, { depthBuffer: false })
  const camera = new T.Camera()
  const quad = new T.PlaneGeometry(2, 2)
  const u = {
    volume: { value: cloudField(T) },
    travel: { value: 0 },
    mist: { value: target.texture },
    span: { value: new T.Vector2() },
    stepUV: { value: new T.Vector2() }
  }
  function pass(fragmentShader, transparent) {
    const scene = new T.Scene()
    const plane = new T.Mesh(
      quad,
      new T.ShaderMaterial({
        uniforms: u,
        depthTest: false,
        depthWrite: false,
        transparent,
        premultipliedAlpha: transparent,
        toneMapped: false,
        vertexShader: 'varying vec2 st;void main(){st=uv;gl_Position=vec4(position.xy,0.,1.);}',
        fragmentShader
      })
    )
    plane.frustumCulled = false
    scene.add(plane)
    return scene
  }
  const volume = pass(
    `
    varying vec2 st;
    uniform highp sampler3D volume;
    uniform float travel;
    uniform vec2 span;
    float density(vec3 p) {
      float bulk = texture(volume,p*.52).r;
      float detail = texture(volume,p.zxy*1.83).r;
      return bulk*.73+detail*.27;
    }
    void main() {
      vec2 screen = (2.*st-1.) * span;
      float roll = travel*0.52;
      vec2 ray = mat2(cos(roll),sin(roll),-sin(roll),cos(roll))*screen;
      vec3 eye = vec3(travel*.16, -.48+travel*.11, travel*2.4);
      vec4 sum = vec4(0.);
      vec3 k = fract(gl_FragCoord.xyx*.1031);
      k += dot(k,k.yzx+33.33);
      float jitter = fract((k.x+k.y)*k.z);
      for(int i=0;i<24;++i) {
        float dist = .13+(float(i)+jitter)*.104;
        vec3 p = eye+vec3(ray*.55,1.)*dist;
        // A gently curving opening between the cloud banks narrows as we descend.
        float edge = length(p.xy - vec2(.15*sin(p.z*2.7), -.46+.105*cos(p.z*3.)));
        float bank = smoothstep(.11,.64,edge+.36*travel);
        float d = density(p);
        float alpha = smoothstep(.535,.701,d+.235*bank-.235+.11*travel);
        alpha *= smoothstep(1.,1.55,p.z) * (.55+.21*travel);
        if (alpha>.002) {
          float skylight = texture(volume,(p+vec3(-.105,.146,-.111))*.52).r;
          float light = clamp(.44+2.2*(d-skylight)+.14*ray.y-.075*ray.x,0.,1.);
          vec3 col = mix(vec3(.32,.47,.72),vec3(.96,.981,1.),light);
          col = mix(col,vec3(.72,.838,1.),min(.57,.14*dist*dist));
          sum += (1.-sum.a)*alpha*vec4(col,1.);
          if (sum.a>.99) break;
        }
      }
      gl_FragColor = sum*smoothstep(0.,.25,travel);
    }
  `,
    false
  )
  const composite = pass(
    `
    varying vec2 st;
    uniform sampler2D mist;
    uniform float travel;
    uniform vec2 stepUV;
    void main() {
      vec4 cloud = .25*(texture2D(mist,st+stepUV) + texture2D(mist,st-stepUV)
        + texture2D(mist,st+vec2(stepUV.x,-stepUV.y)) + texture2D(mist,st-vec2(stepUV.x,-stepUV.y)));
      vec3 ice = vec3(198.,217.,247.)/255.;
      float cover = smoothstep(.012,.74,travel)*.73;
      vec4 air = vec4(ice*cover,cover);
      cloud += (1.-cloud.a)*air;
      gl_FragColor = mix(cloud,vec4(ice,1.),smoothstep(.55,.992,travel));
    }
  `,
    true
  )
  function draw(travel, portraitAspect) {
    u.travel.value = travel
    // Keep cloud pixels square while limiting the cost of the volume pass.
    const width = portraitAspect ? Math.round(512 * portraitAspect) : 512
    const height = portraitAspect ? 512 : 288
    target.setSize(width, height)
    if (portraitAspect) u.span.value.set(1, 1 / portraitAspect)
    else u.span.value.set(1.77778, 1)
    u.stepUV.value.set(0.76 / width, 0.76 / height)
    const output = renderer.getRenderTarget()
    const clear = renderer.autoClear
    renderer.setRenderTarget(target)
    renderer.render(volume, camera)
    renderer.setRenderTarget(output)
    renderer.autoClear = false
    renderer.render(composite, camera)
    renderer.autoClear = clear
  }
  passes.set(renderer, draw)
  return draw
}

// Globe imagery: three.js example planet maps. See orbit_maps/sources.txt.
export function makeOrbit(T, renderer, parcel, portraitAspect = 0) {
  // On a phone the width limits the orbit. Keep the field of view across
  // that axis constant, leaving the extra vertical space for the star field.
  const portrait = portraitAspect > 0,
    aspect = portrait ? portraitAspect : 16 / 9,
    fov = portrait ? T.MathUtils.radToDeg(2 * Math.atan(Math.tan(T.MathUtils.degToRad(19)) / aspect)) : 38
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
        tex = load.load(new URL('orbit_maps/' + name, import.meta.url).href, ok, undefined, err)
      })
    )
    tex.wrapS = T.RepeatWrapping
    tex.anisotropy = 2
    return tex
  }
  const sun = { value: V(-1, 0.5, 0.21).normalize() },
    time = { value: 0 },
    uvLight = { value: new T.Vector2() },
    uDir = { value: 1 }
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
      uniforms: { time, uvLight, dir: uDir, screenAspect: { value: portrait ? aspect : 1.77778 } },
      vertexShader: `varying vec2 st;void main(){st=uv;gl_Position=vec4(position.xy,.999,1.);}`,
      fragmentShader: `varying vec2 st;uniform float time,dir,screenAspect;uniform vec2 uvLight;
 float hash(vec2 p){vec3 p3=fract(vec3(p.xyx)*.1031);p3+=dot(p3,p3.yzx+33.33);return fract((p3.x+p3.y)*p3.z);}
 float dust(vec2 p,float sz,float amt){p*=sz;vec2 cell=floor(p),r=fract(p)-.14-.72*vec2(hash(cell),hash(cell+512.));float h=hash(cell+781.);
 return step(.78,h)*exp(-dot(r,r)*amt)*(h-.78)*4.6;}
 void main(){vec2 uv=st*vec2(screenAspect,1.);
 float v=max(0.,1.-length(st-.5)*1.45);
 vec3 col=vec3(.014,.01,.044)+vec3(.06,.048,.115)*v;
 vec2 drift=vec2(time*.097*dir,time*.027);
 col+=vec3(.08,.028,.15)*pow(max(0.,1.-abs(st.x*.55+st.y-1.18)),4.);
 col+=vec3(.065,.19,.3)*exp(-length(uv-uvLight)*4.);
 col+=vec3(.71,.84,1.)*(dust(uv+drift,44.,288.)*.86+dust(uv+drift*1.44,89.,175.)*.54);
 col+=vec3(.76,.62,1.)*.86*dust(uv+drift*.58,17.,424.);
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
    zoom = { value: 0 },
    trail = mesh(
      group,
      geometry,
      mat({
        uniforms: { head, sgn, offset, zoom },
        side: T.DoubleSide,
        transparent: true,
        depthWrite: false,
        blending: T.AdditiveBlending,
        vertexShader: `varying vec2 st;
 uniform vec3 offset;uniform float head; void main(){st=uv;vec4 q=modelViewMatrix*vec4(position,1.);vec3 N=mat3(modelViewMatrix)*vec3(0.,1.,0.);vec3 tangent=normalize(cross(N,q.xyz-mat3(viewMatrix)*vec3(0.,0.,-cameraPosition.z))); float f=uv.x-head,k=exp(-110.*f*f); q.xyz+=k*offset; tangent=tangent*10.-220.*f*k*offset;vec3 side=normalize(cross(tangent,q.xyz));q.xyz+=.106*side*uv.y;gl_Position=projectionMatrix*q;}`,
        fragmentShader: `varying vec2 st;uniform float head,sgn,zoom;
 void main(){float dist=(head-st.x)*sgn,y=abs(st.y);float line=exp(-y*y*130.),halo=exp(-y*4.);
 float bead=pow(abs(cos(dist*58.)),16.);
 float dotty=step(.54,fract(dist*66.));
 vec3 light=vec3(.78,1.,.10)*(.16+.59*bead)*exp(-y*2.)+vec3(.85,1.,.26)*(line+.47*halo);
 vec3 col=mix(vec3(.8,.95,1.)*line*dotty*.29,light,smoothstep(-.009,.001,dist));
 col*=1.-zoom*smoothstep(.12,.32,abs(dist));
 gl_FragColor=vec4(col*(1.-smoothstep(.69,1.,y))*smoothstep(0.,.041,min(st.x,1.-st.x)),1.);
 }`
      }),
      3
    )
  const halo = mesh(
    scene,
    new T.PlaneGeometry(2, 2),
    mat({
      uniforms: {},
      transparent: true,
      depthWrite: false,
      blending: T.AdditiveBlending,
      vertexShader: basic,
      fragmentShader: `varying vec2 st;void main(){vec2 d=st-.5;float a=length(d)*2.;gl_FragColor=vec4(vec3(.80,1.,.096)*pow(1.-min(1.,a),2.6)*smoothstep(.02,.29,a),.69);}`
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
      uniforms: { power: { value: 0 }, time },
      transparent: true,
      depthWrite: false,
      blending: T.AdditiveBlending,
      vertexShader: basic,
      fragmentShader: `
   varying vec2 st;
   uniform float power,time;
   void main(){
    vec2 p=2.*st-1.;float r=length(p);
    float core=1.-smoothstep(.061,.115,r);
    float bloom=exp(-5.6*r);
    float pulse=fract(time*6.);
    float ring=(1.-pulse)*(1.-smoothstep(.008,.033,abs(r-.18-pulse*.56)));
    vec3 col=vec3(.82,1.,.20)*(bloom*1.64+ring*.68)+vec3(1.)*core;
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
  function render(p, back = false) {
    const s = back ? -1 : 1
    tone(p, s)
    function tone(t, s) {
      time.value = t
      uDir.value = s
      sgn.value = s
      sun.value.set(-0.85 * s, 0.52, 0.19).normalize()
    }
    let phase = cl(p),
      q = p < 0.5 ? 0.5 * Math.pow(2 * p, 1.26) : 1 - 0.5 * Math.pow(2 * (1 - p), 1.26)
    let enter = 1 - sm(p / 0.26),
      leave = sm((p - 0.76) / 0.24),
      wide = 1 - enter - leave
    const mid = Math.sin(pi * p)
    // Keep the bright horizon clear of the captions on shorter phones.
    const planetH = portrait
      ? aspect * (0.657 + 0.09 * (1 - sm(mid)) + Math.min(1.06, 0.79 / aspect - 0.747) * (enter + leave))
      : 0.714 + 0.145 * (1 - sm(mid)) + 1.2 * enter + 1.42 * leave
    const dist = 3 * Math.sqrt(1 + 1 / (planetH * F) ** 2)
    const height = portrait
      ? 0.51 + aspect * (0.055 + 0.13 * enter + 0.115 * leave)
      : 0.592 + enter * 0.208 + leave * 0.11 + (back ? 0.012 : 0)
    const az = (q - 0.5) * 2.68 * s,
      tilt = -0.646 - 0.13 * mid + 0.192 * enter + 0.088 * leave
    const t = 0.05 + 0.9 * q,
      actual = back ? 1 - t : t
    head.value = actual
    zoom.value = portrait ? sm((enter + leave - 0.34) / 0.36) : 0
    earth.rotation.y = (back ? -pi * 0.58 : -pi * 0.69) - s * (q - 0.5) * 1.35
    group.rotation.order = 'ZXY'
    group.rotation.set(tilt, az - (actual - 0.5) * 2.79, (back ? 0.27 : -0.16) + s * (q - 0.5) * 0.37)
    group.updateMatrixWorld(true)
    const src = raw(actual).applyMatrix4(group.matrixWorld)
    const camX = 0.5 + s * (portrait ? 0.018 : 0.041) * Math.cos(q * pi)
    cam.position.set(0, 0, dist)
    cam.updateProjectionMatrix()
    cam.projectionMatrix.elements[8] = 1 - 2 * camX
    cam.projectionMatrix.elements[9] = 2 * height - 1
    cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert()
    cam.updateMatrixWorld()
    let box = src.clone()
    const z = mix(src.z, dist * 0.79, enter + leave)
    box.z = z
    if (!wide || wide < 1) {
      const startX = camX + src.x / ((dist - src.z) * 2 * aspect * F),
        startY = height - src.y / ((dist - src.z) * 2 * F)
      const center = portrait ? 1 - wide ** 1.54 : enter + leave
      const X = mix(startX, 0.5 - 0.019 * s * Math.sin(p * pi), center),
        Y = mix(startY, portrait ? 0.46 : 0.5, enter + leave)
      box.x = (X - camX) * (dist - z) * 2 * aspect * F
      box.y = (height - Y) * (dist - z) * 2 * F
    }
    const size = portrait
      ? 0.09 + 0.332 * (enter + leave)
      : 0.09 + 0.012 * Math.sin(p * 2 * pi) ** 2 + enter * (back ? 0.165 : 0.209) + leave * 0.215
    const close = 1 - sm(p / 0.206) + sm((p - 0.842) / 0.158)
    const packScale = size * (dist - box.z) * aspect * F * mix(0.001, 1, close * close)
    beacon.position.copy(box)
    beacon.scale.setScalar((portrait ? 0.106 : 0.048) * (dist - box.z) * aspect * F)
    beacon.material.uniforms.power.value = 1 - sm(close / 0.48)
    offset.value.copy(box).sub(src)
    parcel.position.copy(box)
    parcel.scale.setScalar(packScale)
    parcel.rotation.order = 'YXZ'
    parcel.rotation.set(
      -0.34 + 0.18 * Math.sin(phase * 2 * pi),
      -0.52 + s * (2 * pi * sm((phase - 0.21) / 0.49) + 0.19 * Math.sin(phase * 4 * pi)),
      s * (-0.12 + 0.22 * Math.sin(phase * 2 * pi))
    )
    halo.position.copy(box)
    halo.position.z += packScale * 0.21
    halo.scale.setScalar(packScale * 2.46)
    const a = (back ? 0.57 : 2.55) + 0.19 * Math.sin(2 * p * pi)
    const flareRad = 3 * Math.sqrt(1 - 9 / (dist * dist)) * 1.009
    flare.position.set(flareRad * Math.cos(a), flareRad * Math.sin(a), 9 / dist + 0.03)
    flare.scale.setScalar(2.22)
    uvLight.value.set(
      camX * aspect + flare.position.x / ((dist - flare.position.z) * 2 * F),
      1 - height + flare.position.y / ((dist - flare.position.z) * 2 * F)
    )
    nodes.forEach((o) =>
      o.children.slice(1).forEach((m, i) => {
        const k = (p * 4 + i / 3) % 1
        m.scale.setScalar(0.22 + 1.25 * k)
        m.material.opacity = 0.9 * (1 - k)
      })
    )
    renderer.setClearColor(0x040313, 1)
    renderer.render(scene, cam)
  }
  return { ready, render }
}

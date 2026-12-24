// Demonstration tile for the flow and final hand-off. This cat illustrates
// decoding, independently of the request and the user's actual result.
export const flowPixel = { x: 66, y: 62, size: 96, color: '#d4ff42' }

export function flowArt(backdropOnly = false) {
  const tile = document.createElement('canvas')
  tile.width = tile.height = flowPixel.size
  const c = tile.getContext('2d')
  const box = (x, y, w, h, color) => {
    c.fillStyle = color
    c.fillRect(x, y, w, h)
  }
  const dot = (x, y, color) => box(x, y, 1, 1, color)
  const ink = '#251630', cream = '#fff4d9', fur = '#ff963c'
  const shade = '#db572e', peach = '#ffb657', rose = '#ff8184'
  const lime = flowPixel.color
  const sky = c.createLinearGradient(0, 0, 0, 70)
  sky.addColorStop(0, '#5635c7')
  sky.addColorStop(.26, '#a06ee3')
  sky.addColorStop(.55, '#f895be')
  sky.addColorStop(.84, '#ffbd91')
  sky.addColorStop(1, '#ffdb89')
  box(0,0,96,96,sky)
  for(let i=0;i<42;i++) dot((i*37+9)%96,(i*i*7+9*i+2)%33,i%3?'#dab3ff':'#fffef4')
  function star(x,y,col) {
    box(x-2,y,5,1,col)
    box(x,y-2,1,5,col)
    dot(x,y,'#fff')
  }
  star(13,14,'#fff6d8'); star(85,23,'#fff0c7'); star(38,6,'#ffbcff')
  for(let i=0;i<7;i++) box(60+i*3,11-i,4,1,i<3?'#fee4d9':'#dda6fd')
  star(59,12,'#fffaad')
  // Striped sun and distant clouds, from the runner's sunset.
  for(let y=-17;y<=17;y++) {
    if([2,6,10,11,15].includes(y)) continue
    const r=Math.floor(Math.sqrt(17.25**2-y*y))
    box(27-r,34+y,r*2+1,1,y<0?'#fff6bc':'#ffe3a0')
  }
  for(const [x,y] of [[-9,29],[31,22],[75,33],[44,38]]) {
    box(x,y,27,1,'#ffc3cf')
    box(x+4,y-1,17,1,'#ffc3cf')
    box(x+7,y-2,5,1,'#ffe0cd')
    box(x+18,y+2,12,1,'#ffd4ca')
  }
  const tower = [9,15,7,11,5,4,13,11,8,15,11,17,9,14,18,11,13,8]
  for(let i=0;i<18;i++){
    const x=i*6-2, y=59-tower[i]
    box(x,y,6,82-y,'#ad67a8')
    if(i%3===1) box(x+1,y-4,2,5,'#ad67a8')
  }
  for(let i=0;i<13;i++){
    const x=i*8-3, y=70-tower[12-i]
    box(x,y,8,80-y,'#55418a')
    box(x,y,2,80-y,'#724e9b')
    if(i%3===0) {
      box(x+4,y-8,1,8,'#55418a')
      dot(x+4,y-9,'#fff3ba')
    }
    for(let k=0;k<6;k++) for(let j=0;j<2;j++) if((i+3*k+4*j)%7<4)
      box(x+2+3*j,y+3+k*4,2,2,k%2?'#ae8ce8':'#ffc682')
  }
  box(0,78,96,18,ink)
  box(0,80,96,2,'#d8bcff')
  box(0,82,96,3,'#805cc8')
  box(0,87,96,9,'#443272')
  for(let i=0;i<8;i++){
    box(i*14+5,80,1,5,ink)
    box(i*14+3,89,9,1,'#63458d')
    box(i*14+7,92,6,1,'#281d42')
  }
  if (backdropOnly) return tile
  // Pose follows the game's right-facing orange runner, with a fluttering scarf.
  box(25,78,57,2,ink);box(38,80,33,1,'#805cc8')
  function sprite(col, ...rects) {
    for(const [x,y,w,h] of rects) box(x,y,w,h,col)
  }
  sprite(ink,[9,53,10,12],[11,63,11,6],[15,66,21,7],[24,64,11,4])
  sprite(cream,[12,56,4,7],[14,62,5,3])
  sprite(fur,[15,64,4,3],[18,67,15,3],[25,66,6,2])
  box(19,69,9,1,shade)
  sprite(ink,[29,55,37,20],[32,52,27,7],[30,71,13,8],[55,71,13,8],[44,69,9,8])
  sprite(cream,[33,73,7,4],[58,73,7,4],[46,74,5,1])
  sprite(fur,[32,58,31,13],[35,55,21,12],[33,68,7,6],[58,68,6,6])
  sprite(shade,[33,63,6,3],[32,67,5,2],[39,70,5,2],[53,70,10,2])
  sprite(cream,[44,65,14,7],[40,68,17,4],[49,63,8,3])
  // Scarf, folds, rim light.
  sprite(ink,[42,51,15,14],[40,58,14,9],[32,47,15,13],[25,44,13,12],[15,41,15,12],[11,39,8,10],[19,51,12,7],[13,52,10,4])
  sprite(lime,[44,55,6,9],[42,60,4,4],[34,50,13,7],[27,47,10,7],[18,44,11,6],[14,43,7,4],[22,51,11,4])
  sprite('#97c63a',[42,55,4,3],[29,51,8,3],[22,52,8,2],[15,46,9,2])
  sprite('#efff8b',[19,44,10,1],[29,47,7,1],[36,50,5,1])
  // Ears and face.
  for(const x of [47,68]){
    const reflect=x===68
    for(let k=0;k<5;k++){
      const w=6+2*k
      box(reflect?x+14-w:x,33+k*2,w,14-k*2,ink)
      if(k<4)box(reflect?x+14-w+2:x+2,36+k*2,w-4,10-k*2,peach)
    }
    box(x+4,39,5,6,rose)
    box(reflect?x+7:x+4,38,2,3,rose)
  }
  sprite(ink,[45,43,37,19],[43,48,41,12],[48,41,31,26],[51,65,25,4])
  sprite(fur,[48,45,31,16],[46,49,35,10],[50,44,27,13],[50,49,26,15],[53,57,22,9])
  sprite(peach,[49,46,3,5],[51,44,25,2],[46,51,2,5])
  sprite(shade,[58,44,3,4],[63,44,3,6],[68,44,3,4],[46,52,6,2],[46,56,5,2],[77,52,4,2])
  sprite(cream,[54,59,22,6],[58,57,16,7],[61,56,10,10],[51,61,6,2])
  for(const eye of [55,72]){
    box(eye,50,5,7,ink)
    box(eye+1,50,2,2,cream)
  }
  sprite(rose,[51,57,6,2],[73,57,5,2])
  sprite(ink,[64,57,5,2],[65,59,3,1],[66,60,1,2],[63,61,7,2],[62,60,2,2],[69,60,2,2],
    [39,58,10,2],[41,62,7,2],[79,57,10,2],[80,61,7,2])
  dot(flowPixel.x,flowPixel.y,lime)
  return tile
}

export function makeFlow({ T, renderer, aspect, seed = 314159 }) {
  const scene = new T.Scene()
  const short = Math.min(aspect, 1)
  const distance = 2.28
  const fov = 360 / Math.PI * Math.atan(0.5 / (0.68 * short * distance))
  const camera = new T.PerspectiveCamera(fov, aspect, 0.018, 24)
  const frame = new T.Group()
  scene.add(frame)
  const { sin, cos } = Math
  const clamp = x => Math.max(0, Math.min(1, x))
  function smooth(a, b, t) {
    const u = clamp((t-a)/(b-a))
    return u*u*(3-2*u)
  }
  let state = (Number(seed) || 314159) >>> 0
  const rand = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0
    return state / 4294967296
  }
  const clock = {value: 0}
  const uniforms = { t: clock, ratio: {value: aspect} }
  const sky = new T.Mesh(new T.PlaneGeometry(2,2), new T.ShaderMaterial({
    uniforms, depthWrite:false, depthTest:false, toneMapped:false,
    vertexShader:`
      varying vec2 coord;
      void main(){
        coord=uv;
        gl_Position=vec4(position.xy,.9999,1.);
      }
    `,
    fragmentShader:`
      uniform float t,ratio;
      varying vec2 coord;
      float hash(vec2 v){return fract(sin(dot(v,vec2(107.11,311.57)))*41711.373);}
      void main(){
        vec2 p=(coord-vec2(.5,.53))*vec2(ratio,1.)/min(ratio,1.);
        float r=length(p);
        float end=smoothstep(6.41,7.76,t);
        float d=max(abs(p.x),abs(p.y));
        vec3 c=vec3(.028,.015,.078);
        c+=vec3(.115,.068,.21)*exp(-r*r*2.);
        c+=vec3(.195,.108,.28)*exp(-abs(d-.34)*10.)*end;
        c+=vec3(.08,.025,.14)*exp(-5.*length(p+vec2(.33,-.14)))*(1.-end);
        vec2 grid=p*48.;
        vec2 cell=floor(grid);
        float spot=max(0.,1.-length(fract(grid)-.5)*9.);
        c+=vec3(.72,.62,1.)*spot*step(.962,hash(cell))*(.55+.3*sin(hash(cell)*44.+min(t,7.76)*2.))*(1.-.8*end);
        gl_FragColor=vec4(c,1.);
      }
    `
  }))
  sky.renderOrder=-20
  sky.frustumCulled=false
  scene.add(sky)

  const art = flowArt()
  const texture = new T.CanvasTexture(art)
  texture.colorSpace=T.SRGBColorSpace
  texture.magFilter=texture.minFilter=T.NearestFilter
  texture.generateMipmaps=false
  const pixels=art.getContext('2d').getImageData(0,0,96,96).data
  const surface = new T.Mesh(new T.PlaneGeometry(1,1), new T.MeshBasicMaterial({
    map:texture, toneMapped:false, transparent:true, depthWrite:false
  }))
  frame.add(surface)

  // Four spatial resolutions depict successive velocity updates. The first
  // three layers are latent channels, not copies of the final RGB texture.
  const dim=48, layers=3, base=dim*dim, count=base*layers
  const block=new T.BoxGeometry(1,1,1)
  const volume=new T.InstancedBufferGeometry()
  volume.setIndex(block.index)
  for(const key of ['position','normal'])volume.setAttribute(key,block.getAttribute(key))
  function attr(name,size) {
    const a=new Float32Array(count*size)
    volume.setAttribute(name,new T.InstancedBufferAttribute(a,size))
    return a
  }
  const grid=attr('grid',3), noise=attr('noise',4), jit=attr('jit',4)
  const strides = [12,6,4,2]
  strides.forEach((stride,level)=>{
    const dst=attr('level'+level,3)
    const n=96/stride
    for(let row=0;row<n;row++) for(let col=0;col<n;col++){
      const rgb=[0,0,0]
      for(let y=0;y<stride;y++)for(let x=0;x<stride;x++){
        const ix=((row*stride+y)*96+col*stride+x)*4
        for(let c=0;c<3;c++)rgb[c]+=pixels[ix+c]
      }
      for(let c=0;c<3;c++)rgb[c]/=255*stride*stride
      for(let j=0;j<stride/2;j++) for(let i=0;i<stride/2;i++){
        const ix=(row*stride/2+j)*dim+col*stride/2+i
        for(let k=0;k<layers;k++)dst.set(rgb,(ix+base*k)*3)
      }
    }
  })
  for(let i=0;i<count;i++){
    grid[3*i]=(i%dim+.5)/dim-.5
    grid[3*i+1]=.5-(Math.floor(i/dim)%dim+.5)/dim
    grid[3*i+2]=Math.floor(i/base)
    for(let j=0;j<4;j++){
      noise[i*4+j]=rand()
      jit[i*4+j]=rand()
    }
  }
  volume.instanceCount=count
  const cubes = new T.Mesh(volume, new T.ShaderMaterial({
    uniforms,toneMapped:false,
    vertexShader:`
      uniform float t;
      attribute vec3 grid,level0,level1,level2,level3;
      attribute vec4 noise,jit;
      varying vec3 rgb,local;
      varying float rim;
      const float tau=6.283185307;
      mat2 rot(float a){return mat2(cos(a),sin(a),-sin(a),cos(a));}
      vec2 passAt(float when,float coord){
        float dt=t-when-.435*coord;
        return vec2(smoothstep(-.074,.179,dt),1.-smoothstep(.0,.106,abs(dt-.047)));
      }
      void main(){
        vec2 a=passAt(1.45,grid.x);
        vec2 b=passAt(2.84,-grid.x);
        vec2 c=passAt(4.22,-grid.y);
        vec2 d=passAt(5.57,-grid.x);
        float hit=a.y+b.y+c.y+d.y;
        float stage=(a.x+b.x+c.x+d.x)*.25;
        float cold=1.-stage;
        float assemble=smoothstep(.07+.34*noise.z,.99+.28*noise.w,t);
        float scatter=1.-assemble;
        float plane=grid.z;
        float scan=(t-6.53)*1.05-.54;
        float peel=scan-grid.x+.116*grid.y;
        float decode=smoothstep(-.052,.081,peel);
        float scanner=1.-smoothstep(0.,.05,abs(peel));
        float flatten=smoothstep(5.79,6.67,t);
        float twist=noise.x*tau+t*(.42+.5*noise.z)+noise.w*.92;
        float rad=.126+1.52*pow(noise.y,1.1);
        vec3 tunnel=vec3(cos(twist)*rad,sin(twist)*rad,-2.1+4.23*noise.z+t*1.13);
        vec3 p=grid;
        p.z=.08-plane*.133;
        p.z*=1.-flatten;
        p.z+=.014+(.09-.083*stage)*jit.z+.034*cold*sin(p.x*16.+t*4.)*sin(p.y*11.-t*3.);
        p.z+=hit*(.043+.067*jit.x)+scanner*(.026+.06*noise.x);
        p.z+=.047*plane*hit;
        p.xy+=(jit.xy-.5)*(.013*cold+.028*hit);
        p.x+=.024*(a.y-b.y-d.y);
        p.y-=.021*c.y;
        p=mix(tunnel,p,assemble);
        float jitter=scatter*2.3+hit*.41+.121*cold;
        vec3 q=position;
        vec3 N=normal;
        float xRot=jitter*(jit.y-.5)*4.32-scan*scatter;
        float yRot=jitter*(noise.x-.5)*4.+scanner*1.55;
        q.xz=rot(yRot)*q.xz; N.xz=rot(yRot)*N.xz;
        q.yz=rot(xRot)*q.yz; N.yz=rot(xRot)*N.yz;
        float w=mix(.016+.037*noise.y,.0177+.0025*stage,assemble);
        if(plane>.5)w*=1.-smoothstep(5.68,6.45,t);
        w*=(1.-decode)*(1.+.25*scanner+.25*hit);
        q.z*=1.+.48*scatter;
        gl_Position=projectionMatrix*modelViewMatrix*vec4(p+q*w,1.);
        if(w<.0002)gl_Position=vec4(2.,2.,2.,1.);
        vec3 base=mix(vec3(.103,.049,.208),vec3(.733,.557,1.),pow(jit.x,2.));
        if(jit.w>.904)base=vec3(.84,1.,.205);
        else if(jit.w>.795)base=vec3(1.,.523,.21);
        vec3 color=mix(base,mix(level0,base,.43),a.x);
        color=mix(color,mix(level1,base,.242),b.x);
        color=mix(color,mix(level2,base,.133),c.x);
        color=mix(color,mix(level3,base,.048),d.x);
        if(plane>.5)color=mix(color,vec3(.34,.17,.87)*(.55+jit.x),.53);
        color=mix(color,vec3(.87,1.,.31),hit*.34);
        color=mix(color,vec3(.91,1.,.45),scanner*.93);
        vec3 illum=normalize(mat3(modelViewMatrix)*N);
        float light=.6+.42*max(0.,illum.z)+.37*max(0.,illum.y)-.19*illum.x;
        float z=clamp(2.45/gl_Position.w,.35,1.);
        rgb=color*light*z;
        rim=(.12+.24*scatter+.18*hit+.42*scanner)*z;
        local=position;
      }
    `,
    fragmentShader:`
      varying vec3 rgb,local;
      varying float rim;
      void main(){
        vec3 d=abs(local);
        float edge=max(min(d.x,d.y),min(d.z,max(d.x,d.y)));
        gl_FragColor=vec4(rgb+rim*smoothstep(.416,.499,edge),1.);
      }
    `
  }))
  cubes.frustumCulled=false
  frame.add(cubes)
  // The same moving front drives both the arrows and the state change at a
  // cell. One ribbon draw covers all the velocity vectors for the active pass.
  const lanes=11, segments=22
  const arrows=new T.BufferGeometry()
  const arrSize=2*lanes*(segments*6+3)
  const point=new T.BufferAttribute(new Float32Array(3*arrSize),3)
  const tint=new T.BufferAttribute(new Float32Array(4*arrSize),4)
  point.setUsage(T.DynamicDrawUsage)
  tint.setUsage(T.DynamicDrawUsage)
  arrows.setAttribute('position',point)
  arrows.setAttribute('tint',tint)
  const ribbons=new T.Mesh(arrows,new T.ShaderMaterial({
    transparent:true,depthWrite:false,toneMapped:false,side:T.DoubleSide,
    vertexShader:`
      attribute vec4 tint;
      varying vec4 col;
      void main(){
        col=tint;
        gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
      }
    `,
    fragmentShader:`
      varying vec4 col;
      void main(){gl_FragColor=col;}
    `
  }))
  ribbons.frustumCulled=false
  ribbons.material.forceSinglePass=true
  frame.add(ribbons)
  const beats=[1.45,2.84,4.22,5.57]
  function drawFlow(time,pass) {
    const dt=time-beats[pass]
    const alpha=smooth(-.73,-.39,dt)*(1-smooth(.37,.73,dt))
    ribbons.visible=alpha>.001
    if (!ribbons.visible) return
    let vertex=0
    const vertical=pass===2
    const sign=pass===0 ? 1 : -1
    for(let i=0;i<lanes;i++){
      const phase=i*3.789+pass
      const lane=(i-5)*.081
      const u=dt/.435+.054*cos(phase)
      const len=.46+.25*(.5+.5*cos(3*i))
      const bold=i%3===0
      const size=bold ? .019 : .012
      const col=i%4===2?[1,.93,.82]:bold?[.93,1,.34]:[.77,1,.11]
      const side=x=>lane+(.016+.065*Math.abs(x))*sin(x*6+phase+dt*2.7)+lane*.13*x*x
      let active=col
      function emit(x,y,a){
        const z=.305+.029*sin(x*5+phase)+.018*Math.abs(x)
        if(vertical)point.setXYZ(vertex,y,-x,z)
        else point.setXYZ(vertex,sign*x,y,z)
        tint.setXYZW(vertex++,active[0],active[1],active[2],alpha*a)
      }
      const hollow=u-size*3.2
      for(let edge=1;edge>=0;edge--){
        active=edge?[.061,.03,.17]:col
        const lineWidth=size*.36+edge*.004
        for(let j=0;j<segments;j++){
          const p=j/segments,q=(j+1)/segments
          const a=hollow-(1-p)*len,b=hollow-(1-q)*len
          const h0=p*lineWidth,h1=q*lineWidth
          const y0=side(a),y1=side(b)
          emit(a,y0-h0,p);emit(a,y0+h0,p);emit(b,y1+h1,q)
          emit(a,y0-h0,p);emit(b,y1+h1,q);emit(b,y1-h1,q)
        }
        const y=side(hollow)
        emit(hollow-edge*.005,y-1.39*size-edge*.007,1)
        emit(hollow-edge*.005,y+1.39*size+edge*.007,1)
        emit(u+edge*.009,side(u),1)
      }
    }
    point.needsUpdate=tint.needsUpdate=true
  }

  return function renderFlow(t){
    const enter=smooth(0,1.24,t)
    const settle=smooth(5.51,6.62,t)
    const beat=t<2.145 ? 0 : t<3.53 ? 1 : t<4.895 ? 2 : 3
    const delta=t-beats[beat]
    const kick=Math.exp(-delta*delta*24)
    const drift=(1-settle)*enter
    const tilt=aspect<1 ? .69 : 1
    camera.position.z=distance+.127*drift-.74*(1-enter)+.058*kick
    camera.setViewOffset(aspect,1,0,.03+.029*drift,aspect,1)
    frame.rotation.order='YXZ'
    frame.rotation.y=drift*tilt*(.61*cos(t*1.25-1.49)+.08*sin(4*t))
    frame.rotation.x=drift*tilt*(.24+.17*sin(1.37*t))
    frame.rotation.z=(1-enter)*.39+drift*(.097*sin(1.6*t)-.064)
    clock.value=t
    volume.instanceCount=t<6.45 ? count : base
    cubes.visible=t<7.69
    surface.visible=t>6.20
    surface.material.opacity=smooth(6.20,6.60,t)
    drawFlow(t,beat)
    renderer.render(scene,camera)
  }
}

// The 96-cell picture on the decoding screen comes to life on the same grid.
import { flowArt, flowPixel } from './flow.js'

const ink = '#251630', cream = '#fff4d9', fur = '#ff963c', stripe = '#db572e'
const rose = '#ff8184', lime = flowPixel.color, night = '#120e26'
const { sin, cos, PI, round, min, max } = Math
const mix = (a,b,k) => a + (b-a)*k
const ramp = (t,a,b) => max(0,min(1,(t-a)/(b-a)))
const ease = (t,a,b) => {
  const k = ramp(t,a,b)
  return k*k*(3-2*k)
}
const arc = (t,a,b) => {
  const k = ramp(t,a,b)
  return 4*k*(1-k)
}
let skyline, wing, lane

function rect(c, color, x, y, w, h) {
  c.fillStyle = color
  c.fillRect(x,y,w,h)
}
function glow(c,x,y,r,color) {
  const g = c.createRadialGradient(x,y,0,x,y,r)
  g.addColorStop(0,color)
  g.addColorStop(1,color.slice(0,7)+'00')
  rect(c,g,x-r,y-r,2*r,2*r)
}

function jewel(c,x,y,size,twist=0) {
  if(size<.1) return
  glow(c,x,y,size*2.4,'#daff489e')
  c.save()
  c.translate(x,y)
  c.rotate(twist)
  c.scale(size/10,size/10)
  rect(c,ink,-6,-6,12,12)
  rect(c,lime,-5,-5,10,10)
  rect(c,'#fffecb',-4,-4,5,2)
  rect(c,'#9ac524',-5,3,10,2)
  c.restore()
}

// A few deliberate, stepped twinkles at the instant of each catch.
function sparks(c,x,y,age,radius) {
  if (age<=0 || age>=1) return
  const p = 1-(1-age)**3
  c.save()
  c.globalAlpha *= 1-ease(age,.42,1)
  glow(c,x,y,radius*.64,'#dbff4f70')
  for (let i=0;i<16;i++) {
    const a = i*PI/8+.22, d = radius*p*(.5+(i*13%9)/16)
    const u = radius*(i%2 ? .017 : .029)*(1-.55*p)
    const X = x+cos(a)*d-u/2, Y = y+sin(a)*d-u/2
    const color = i%3 ? lime : '#fffcde'
    rect(c,color,X-u,Y,3*u,u)
    rect(c,color,X,Y-u,u,3*u)
    rect(c,'#fff',X,Y,u,u)
  }
  c.restore()
}

// Body origin is the middle of the back. The bite point in this coordinate
// system is (+18.5,0). Paws, eyes, tail and scarf have independent poses.
function mascot(c,x,y,u,t,run,lift,blink,open,squash=0) {
  c.save()
  c.translate(x,y)
  c.scale(u*(1+.13*squash),u*(1-.21*squash))
  c.translate(-48,-62.5)
  const box = (col,X,Y,W,H) => rect(c,col,round(X),round(Y),W+.045,H+.045)
  const paint = (col,...rects) => {
    for (const r of rects) box(col,...r)
  }
  const phase = t*21
  // Tabby tail curls up at the tip; the scarf follows half a beat later.
  const wave = sin(t*7.4+.35)*5 + 6*sin(phase*.5)*run
  for (const border of [true,false]) {
    const b = border ? 2 : 0
    for (let i=0;i<13;i++) {
      const k = i/12
      const tx = 29-18*sin(k*1.68)+3*k*k*sin(phase*.45)
      const ty = 66+4*sin(PI*k)-13*k**3+wave*k*k
      const col = i>8 ? cream : i===7 ? stripe : fur
      box(border ? ink : col,tx-b,ty-b,6+2*b,6+2*b)
    }
  }
  function paw(front,far) {
    const k = sin(phase + (front ? PI : 0) + (far ? PI : 0))
    const stride = 8*k*run + lift*(far ? 5 : 10)
    const px = (front ? 55 : 30)+(front ? 1 : -1)*stride
    const py = 69-run*(1+k)*2-lift*3+(far ? -1 : 0)
    box(ink,px,py,13,10)
    box(far ? stripe : fur,px+3,py,7,6)
    box(far ? '#ffb66e' : cream,px+3,py+5,8,3)
  }
  paw(false,true)
  paw(true,true)
  paint(ink,[29,55,37,19],[32,52,27,7],[33,72,29,4])
  paint(fur,[32,58,31,13],[35,55,21,12])
  paint(stripe,[33,63,6,3],[32,67,5,2],[39,70,5,2],[53,70,10,2])
  paint(cream,[44,65,14,7],[40,68,17,4],[49,63,8,3])
  paw(false,false)
  paw(true,false)
  for (const border of [true,false]) {
    const b = border ? 2 : 0
    for (let i=0;i<18;i++) {
      const k = i/17, dx = 41-31*k-7*k*run
      const dy = 54-11*k + 6*sin(k*5+t*10)*k + 6*k*run
      box(border ? ink : lime,dx-b,dy-b,6+2*b,6+2*b)
      if (!border) {
        box('#97c63a',dx,dy+4,5,2)
        if(i<14) box('#f3ff9e',dx,dy,4,1)
      }
    }
  }
  paint(ink,[42,51,15,14],[40,58,14,9])
  paint(lime,[44,55,6,9],[42,60,4,4])
  box('#97c63a',42,55,4,3)
  const fold = round(3*squash+2*lift)
  for (const edge of [47,68]) {
    for (let i=0;i<5;i++) {
      const w=6+2*i, left=edge===47 ? edge : edge+14-w
      box(ink,left,33+2*i+fold,w,14-2*i)
      if (i<4) box('#ffb657',left+2,36+2*i+fold,w-4,10-2*i)
    }
    box(rose,edge+4,39+fold,5,6)
  }
  paint(ink,[45,43,37,19],[43,48,41,12],[48,41,31,26],[51,65,25,4])
  paint(fur,[48,45,31,16],[46,49,35,10],[50,44,27,13],[50,49,26,15],[53,57,22,9])
  paint('#ffb657',[49,46,3,5],[51,44,25,2],[46,51,2,5])
  paint(stripe,[58,44,3,4],[63,44,3,6],[68,44,3,4],[46,52,6,2],[46,56,5,2],[77,52,4,2])
  paint(cream,[54,59,22,6],[58,57,16,7],[61,56,10,10],[51,61,6,2])
  for(const eye of [55,72]) {
    if (blink) paint(ink,[eye-1,53,7,2],[eye,52,5,2],[eye+1,51,3,1])
    else {
      box(ink,eye,50,5+round(open*2),7)
      box(cream,eye+1,50,2,2)
      if (open>.2) box('#c99aff',eye+4,55,2,1)
    }
  }
  paint(rose,[51,57,6,2],[73,57,5,2])
  paint(ink,[64,57,5,2],[65,59,3,1],[66,60,1,2],
    [39,58,10,2],[41,62,7,2],[79,57,10,2],[80,61,7,2])
  if(open>.17) {
    box(ink,62,60,10,3+round(open*5))
    box(rose,64,61+round(open*3),6,round(open*3))
  } else paint(ink,[63,61,7,2],[62,60,2,2],[69,60,2,2])
  c.restore()
}

function sunset(c,w,h,left,top,tile,scroll) {
  if (!skyline) {
    skyline = flowArt(true)
    // Only one sun should appear even on a wide screen.
    wing = document.createElement('canvas')
    wing.width = wing.height = 96
    const g = wing.getContext('2d')
    g.drawImage(skyline,0,0)
    g.drawImage(skyline,50,16,40,37,8,16,40,37)
  }
  const unit = tile/96
  rect(c,'#5635c7',0,0,w,h)
  rect(c,'#443272',0,top+tile-1,w,h+tile)
  // Sky and platforms travel at different speeds. Mirror adjacent tiles at
  // the seams, keeping the central sunset aligned with the original frame.
  for (const [start,rows,shift] of [[0,53,scroll*.16],[53,25,scroll*.56],[78,18,scroll]]) {
    const x = left-shift
    const first = Math.floor(-x/tile), last = Math.ceil((w-x)/tile)
    for(let i=first;i<last;i++) {
      c.save()
      c.translate(x+(i+(i&1))*tile,top+start*unit)
      c.scale(i&1 ? -1 : 1,1)
      c.drawImage(i ? wing : skyline,0,start,96,rows,0,0,tile+.5,unit*rows+.5)
      c.restore()
    }
  }
  // Fade the extended sky and the space under the road into the theatre.
  const veil = c.createLinearGradient(0,0,0,h)
  veil.addColorStop(0,'#120e26df')
  veil.addColorStop(.36,'#120e2600')
  veil.addColorStop(.57,'#120e2600')
  veil.addColorStop(1,night)
  rect(c,veil,0,0,w,h)
}

function gameSurface(runner,alpha) {
  if (alpha<=0) return runner
  // Patch the cat's starting position on a copy, never on the live game.
  // This keeps the dissolve from revealing a second cat before touchdown.
  if (!lane) {
    lane=document.createElement('canvas')
    lane.width=runner.width
    lane.height=runner.height
  }
  const g=lane.getContext('2d'), u=runner.width/512
  g.drawImage(runner,0,0)
  g.globalAlpha=alpha
  g.drawImage(runner,160*u,156*u,95*u,60*u,32*u,156*u,95*u,60*u)
  g.globalAlpha=1
  return lane
}

function streaks(c,w,h,t,power) {
  if (power<=0) return
  c.save()
  const m = min(w,h)
  for (let i=0;i<46;i++) {
    const x = 1.25-((i*.618+t*(.72+(i%8)*.079))%1)*1.63
    const y = .5+(i%2 ? 1 : -1)*(.04+((i*29)%43)*.009)
    c.globalAlpha = power*(.10+.20*(i%4)/4)
    rect(c,i%3 ? '#fff1cb' : lime, x*w, y*h, m*(.05+.021*(i%8)), m*.005)
  }
  c.restore()
}

export function chase({c,w,h,t,still,runner}) {
  const m = min(w,h)
  const gameWidth = min(.90*w,1.40*h)
  const settle = ease(t,2.58,3.64)
  const play = ease(t,2.52,2.83)
  const reveal = ease(t,.21,.39)
  const launch = arc(t,.88,1.63)
  const duck = arc(t,.63,.93)+.49*arc(t,1.63,1.82)
  const gallop = ease(t,1.58,1.83)*(1-ease(t,2.79,3.06))
  const jump = arc(t,2.21,2.92)
  const zoom = .68+.46*ease(t,0,.62)-.17*ease(t,1.06,1.86)
  const tile = m*zoom
  const floor = .47*h + m*(.2125+.022*ease(t,0,.62)-.033*ease(t,1.51,1.86))
  const left = .5*w-tile/2-.094*m*ease(t,.12,.78)+.11*m*ease(t,.9,1.36)
  const top = floor-tile*78/96
  const land = ease(t,2.43,2.92)
  const gameScale = mix(.0105*m,gameWidth/512,settle)
  const gameX = mix(.555*w-82*.0105*m,(w-gameWidth)/2,settle)
  const gameY = mix(.49*h-199*.0105*m,(h-gameWidth/2)/2,settle)
  const alpha = 1-ease(t,3.044,3.132)
  c.save()
  c.imageSmoothingEnabled=false
  rect(c,night,0,0,w,h)
  if(t>=3.64) {
    if (runner) c.drawImage(runner,(w-gameWidth)/2,(h-gameWidth/2)/2,gameWidth,gameWidth/2)
    c.restore()
    return
  }
  if(reveal>0 && play<1) {
    c.save()
    const scroll = m*max(0,t-1.52)**1.5*2.8
    sunset(c,w,h,left,top,tile,scroll)
    streaks(c,w,h,t,gallop*.97)
    c.restore()
  }
  if(play>0 && runner) {
    c.save()
    c.globalAlpha = play
    rect(c,night,0,0,w,h)
    c.drawImage(gameSurface(runner,alpha),gameX,gameY,512*gameScale,256*gameScale)
    c.restore()
  }
  const unit = mix(tile/96,gameScale,land)
  const stride = gallop*2*Math.abs(sin(t*21))
  const cy = mix(floor-15.5*unit,gameY+199*gameScale,land)
    + unit*(duck*3-stride) - m*(.13*launch+.153*jump)
  const cx = mix(left+tile/2+.035*m*sin(t*11)*gallop,gameX+82*gameScale,land)
  const grab = ease(t,1.04,1.23)
  const mouthX = cx+18.5*unit*(1+.13*duck)
  const bite = ease(t,.62,.82)*(1-grab)
  const toss = arc(t,.31,1.23)
  const px = min(w*.92,mouthX + m*.288*toss)
  const py = cy - m*.155*toss**3.2
  const size = mix(1,7.8,ease(t,.03,.57))*unit
  if (alpha>0 && reveal>0) {
    c.save()
    c.globalAlpha=alpha
    mascot(c,cx,cy,unit,t,gallop,launch+jump,t>1.21&&t<1.42,bite,duck)
    c.restore()
  }
  if(reveal<1 && still) {
    const factor = zoom/.68
    c.globalAlpha=1-reveal
    c.drawImage(still,left+tile/2-w*factor/2,top+tile/2-h*.47*factor,w*factor,h*factor)
  }
  c.globalAlpha=alpha
  if(t>0) jewel(c,px,py,size,PI/2*arc(t,.31,1.23))
  sparks(c,px,py,ramp(t,1.21,1.63),m*.216)
  c.globalAlpha=1
  sparks(c,gameX+82*gameScale,gameY+199*gameScale,ramp(t,3.01,3.42),gameScale*53)
  c.restore()
}

export function returnPixel({c,w,h,t,x,y,side}) {
  if(t<0 || t>=1.65) return
  const u = min(side*.0066,min(w,h)*.0042)
  const enter = ease(t,0,.70), release = ease(t,.88,1.12), exit = ease(t,1.12,1.65)
  const jump = arc(t,.42,1.12), escape = arc(t,1.12,1.56)
  const cx = mix(mix(-48*u,x-44*u,enter),x-18.5*u,release) + exit*(w-x+70*u)
  const cy = y + (1-enter)*side*.14 - side*(.19*jump+.21*escape)
  const bow = arc(t,.96,1.12)
  c.save()
  mascot(c,cx,cy,u,t,1-release+exit,jump+escape,t>1.04&&t<1.24,0,bow*.5)
  const px = t<1.12 ? cx+18.5*u : x
  const py = t<1.12 ? cy : y
  // Match the 50-unit slot in the reveal at impact, then let the image through.
  const socket = 50*min(w,h)/1080
  jewel(c,px,py,mix(8*u,socket,ease(t,1.02,1.12))*(1-ease(t,1.12,1.43)))
  sparks(c,x,y,ramp(t,1.12,1.62),side*.28)
  c.restore()
}

'use strict'

// The generator owns the job. The game only borrows its preview while it waits.
;(() => {
 const root = document.getElementById('runner')
 const play = root.querySelector('#runner-play'), pause = root.querySelector('#runner-pause')
 const scoreLabel = root.querySelector('#runner-score'), bestLabel = root.querySelector('#runner-best')
 const ctx = play.querySelector('canvas').getContext('2d')
 if (!ctx) return
 const progress = document.createElement('span')
 progress.id = 'runner-progress'
 progress.textContent = 'Генерация продолжается'
 root.querySelector('#runner-message').after(progress)
 const width = 512, floor = 216, playerX = 82, ink = '#231936', lime = '#d1ff44'
 const reduced = matchMedia('(prefers-reduced-motion: reduce)')
 const recordKey = 'memdex:runner:best'
 let active = false, frame, lastTime, best = 0, score = 0
 let onScreen = true, idleTimer, clock = 0, landing = 0, recovery = 1
 let distance, bonus, speed, height, velocity, jumps, obstacles, sparks, bonusTime
 try { best = Math.max(0, parseInt(localStorage.getItem(recordKey), 10) || 0) } catch {}
 bestLabel.textContent = best
 ctx.scale(2, 2)

 function box(x, y, w, h, color) {
  ctx.fillStyle = color
  ctx.fillRect(Math.round(x), Math.round(y), w, h)
 }
 const sky = ctx.createLinearGradient(0, 0, 0, floor)
 sky.addColorStop(0, '#6750da')
 sky.addColorStop(.46, '#ec94cd')
 sky.addColorStop(.8, '#ffd39a')
 const towers = [39,51,46,74,60,35,38,53,70,44,31,37,62,54,30,48,36,73,55,43]
 function skyline(scroll, size, color, windows) {
  const offset = Math.floor(scroll / size)
  for (let i = 0; i <= width / size + 1; i++) {
   const n = (i + offset) % towers.length
   const x = i * size - scroll % size, y = floor - towers[n] + (windows ? 17 : -20)
   box(x,y,size,100,color)
   if (n % 3 === 0) {
    box(x+5,y-7,10,7,color)
    box(x+9,y-19,2,12,color)
    box(x+8,y-21,4,3,'#ffecb3')
   }
   if (!windows) continue
   for (let row=0; row<5; row++) {
    for (let col=0; col<4; col++) {
     if ((n+col*3+row*7)%5 < 2) box(x+5+col*8,y+7+row*9,4,5,row%2 ? '#9a82da' : '#fabb9d')
    }
   }
  }
 }
 function scene() {
  box(0,0,width,256,sky)
  ctx.fillStyle = '#fff2ae'
  ctx.beginPath()
  ctx.arc(394,106,58,0,Math.PI*2)
  ctx.fill()
  for (let i=0; i<5; i++) box(335,102+i*11,118,2+i,sky)
  for (let i=0; i<23; i++) {
   const x = (i*137+21)%512, y = (i*i*39+12)%87
   if (!reduced.matches) ctx.globalAlpha = .68 + .32*Math.cos(clock*3+i)
   box(x,y,2,2,'#fff')
   if (i%4 === 0) {
    box(x-3,y,8,2,'#fff')
    box(x,y-3,2,8,'#fff')
   }
  }
  ctx.globalAlpha = 1
  // A short pixel trail above the city, clear of the playable lane.
  const comet = clock % 5.5
  if (!reduced.matches && comet < 1) {
   const x = 324 - 232*comet, y = 8 + 79*comet
   for (let i=8; i>=0; i--) {
    ctx.globalAlpha = Math.sin(Math.PI*comet)*(1-i/9)
    box(x+i*7,y-i*2.4,8,3,i>3 ? '#ffb8ec' : '#fff1be')
   }
   ctx.globalAlpha = Math.sin(Math.PI*comet)
   box(x-5,y-1,12,4,'#fff')
   box(x-1,y-5,4,12,'#fff')
   ctx.globalAlpha = 1
  }
  const scroll = reduced.matches ? 0 : distance
  skyline(scroll*.08,26,'#a16cbc',false)
  skyline(scroll*.24,38,'#4c3b86',true)
  box(0,floor,width,40,ink)
  box(0,floor+3,width,5,'#c7a6ff')
  box(0,floor+10,width,5,'#6851a1')
  for (let x=-(scroll%52); x<width; x+=52) {
   box(x,floor+3,3,12,ink)
   box(x+8,floor+22,23,4,'#463873')
   box(x+35,floor+22,5,4,'#463873')
  }
 }
 const fur = '#ff973b', cream = '#fff6db'
 function carriedPixel(x,y,p) {
  ctx.save()
  if (p < 1) {
   // The pixel bounces off the pavement once. The cat ducks and catches it.
   const drop = Math.min(1,p/.54), bounce = Math.min(1,Math.max(0,(p-.54)/.29))
   x += 13*Math.sin(Math.PI*drop) + 6*Math.sin(Math.PI*bounce)
   y += (floor-8-y)*drop*(1-bounce)-52*4*drop*(1-drop)-10*4*bounce*(1-bounce)
   ctx.translate(Math.round(x),Math.round(y))
   ctx.rotate(Math.PI*2*(.75*drop+.25*bounce))
  } else ctx.translate(Math.round(x),Math.round(y))
  box(-9,-9,18,18,'#d4ff4240')
  box(-7,-7,14,14,ink)
  box(-5,-5,10,10,'#d4ff42')
  box(-4,-4,5,2,'#fffecb')
  box(-5,3,10,2,'#89c42d')
  ctx.restore()
 }
 // Pixel cat facing right. Legs and tail use the distance travelled as their gait.
 function cat() {
  const stride = Math.floor(distance/14)%4
  const ready = root.dataset.state === 'ready'
  const carrying = root.dataset.pixel === '1'
  const caught = carrying && root.dataset.state === 'over' && !reduced.matches
  const recoil = caught ? Math.min(1,recovery/.28) : 0
  const duck = caught && recovery<1 ? Math.sin(Math.PI*Math.max(0,(recovery-.54)/.46)) : 0
  const lift = reduced.matches || height ? 0 : ready ? Math.round(1+Math.sin(clock*4)) : stride%2*2
  const x = playerX-21-Math.round(recoil*(20-6*duck))
  const y = floor-38-Math.round((height+lift)*(1-recoil)+11*Math.sin(Math.PI*recoil))
  box(x+2,floor-3,38,3,'#23193666')
  ctx.save()
  // Compress around the paws on landing without changing the hitbox.
  if (!reduced.matches && (landing>0 || duck>0)) {
   const compression = caught ? duck*.23 : Math.sin(Math.PI*landing/.14)*.14
   ctx.translate(x+21,floor)
   ctx.scale(1+compression,1-compression)
   ctx.translate(-x-21,-floor)
  }
  const wave = reduced.matches ? 0 : Math.round(3*Math.sin(clock*(ready ? 5 : 20)))
  const tail = height ? 6 : 3+wave
  box(x-13,y+15+tail,18,10,ink)
  box(x-17,y+7+tail,10,12,ink)
  box(x-14,y+10+tail,4,10,cream)
  box(x-10,y+18+tail,13,4,fur)
  for (const leg of [0,1]) {
   const spread = height ? 6 : [4,0,-3,0][stride]
   const paw = x+(leg ? 27+spread : 6-spread)
   box(paw,y+28,12,10,ink)
   box(paw+3,y+30,6,5,cream)
  }
  box(x,y+12,36,21,ink)
  box(x+3,y+15,30,15,fur)
  box(x+12,y+23,19,7,cream)
  box(x+8,y+15,4,6,'#cf5530')
  box(x+15,y+15,4,6,'#cf5530')
  // Scarf, ears, cheeks and whiskers.
  box(x-4,y+11+wave,21,10,ink)
  box(x-12,y+11+wave*2,12,10,ink)
  box(x-9,y+14+wave*2,11,4,lime)
  box(x-2,y+14+wave,18,4,lime)
  box(x+16,y+11,8,19,ink)
  box(x+18,y+12,4,16,lime)
  for (const ear of [18,37]) {
   box(x+ear,y-5,10,13,ink)
   box(x+ear+3,y-2,4,10,'#ffadc1')
  }
  box(x+17,y+3,32,23,ink)
  box(x+20,y+6,26,17,fur)
  box(x+26,y+16,20,7,cream)
  const blink = (ready && !reduced.matches && clock%2.8>2.62) || duck>.7
  for (const eye of [26,40]) box(x+eye,y+(blink ? 13 : 10),4,blink ? 2 : 6,ink)
  box(x+34,y+16,4,3,ink)
  box(x+24,y+17,5,3,'#ff887c')
  box(x+14,y+19,7,2,ink)
  box(x+46,y+19,7,2,ink)
  ctx.restore()
  if (carrying) carriedPixel(x+43+duck*5,y+24+duck*3,caught ? recovery : 1)
 }
 function obstacle(item) {
  const x=item.x, y=floor-item.h, w=item.w
  box(x,y,w,item.h,ink)
  box(x+3,y+3,w-6,item.h-6,'#fe467d')
  box(x+3,y+3,w-6,5,'#ffacb9')
  box(x+3,floor-8,w-6,5,'#bc265b')
  for (const side of [0,1]) {
   const eye = x + (side ? w-13 : 7)
   box(eye,y+13,6,6,ink)
   box(eye+(side ? 3 : -2),y+10,5,4,ink)
  }
  box(x+w/2-4,y+22,8,3,ink)
  if (item.taken) return
  const cx = x+w/2, cy = y-53
  ctx.save()
  if (!reduced.matches) {
   ctx.translate(cx,cy)
   ctx.rotate(.21*Math.sin(clock*4))
   ctx.translate(-cx,-cy)
  }
  ctx.beginPath()
  ctx.arc(cx,cy,13,0,Math.PI*2)
  ctx.fillStyle=lime
  ctx.fill()
  ctx.strokeStyle=ink
  ctx.lineWidth=2.5
  ctx.stroke()
  box(cx-5,cy-5,3,5,ink)
  box(cx+2,cy-5,3,5,ink)
  ctx.beginPath()
  ctx.arc(cx,cy,7,.35,Math.PI-.35)
  ctx.stroke()
  ctx.restore()
 }
 function burst(x,y,color) {
  if (reduced.matches) return
  for (let i=0; i<7; i++) {
   sparks.push({x,y,vx:Math.random()*180-130,vy:-Math.random()*160,color,life:.32})
  }
 }
 function draw() {
  scene()
  obstacles.forEach(obstacle)
  cat()
  for (const p of sparks) box(p.x,p.y,4,4,p.color)
  if (bonusTime > 0) {
   const y = 55 + bonusTime * 45
   ctx.font = 'bold 19px monospace'
   ctx.lineWidth = 4
   ctx.strokeText('+10',playerX+18,y)
   ctx.fillStyle = lime
   ctx.fillText('+10',playerX+18,y)
  }
 }

 function storeBest() {
  if (score <= best) return
  best = score
  bestLabel.textContent = best
  try { localStorage.setItem(recordKey, String(best)) } catch {}
 }
 function updateIdle() {
  clearInterval(idleTimer)
  if (root.hidden || !onScreen || document.hidden || root.dataset.state !== 'ready') return
  if (reduced.matches) return draw()
  // Only the scenery moves before Play. No physics, obstacles or score updates.
  idleTimer = setInterval(() => {
   clock += .08
   draw()
  },80)
 }
 function setState(state) {
  cancelAnimationFrame(frame)
  recovery = 1
  root.dataset.state = state
  updateIdle()
  const playing = state === 'playing', paused = state === 'paused'
  const action = {ready:'Играть', playing:'Прыгнуть', paused:'Продолжить', over:'Ещё раз'}[state]
  play.setAttribute('aria-label',action)
  root.querySelector('#runner-cta').textContent = action
  root.querySelector('#runner-message').textContent = paused ? 'Пауза' : state === 'over' ? 'Счёт · ' + score : ''
  pause.disabled = !(playing || paused)
  pause.title = paused ? 'Продолжить' : 'Пауза'
  pause.setAttribute('aria-label', pause.title)
  if (playing) {
   lastTime = performance.now()
   frame = requestAnimationFrame(tick)
  } else {
   storeBest()
   if (state === 'over' && root.dataset.pixel === '1' && !reduced.matches) {
    const start = performance.now()
    recovery = 0
    function recover(now) {
     recovery = Math.max(0,Math.min(1,(now-start)/850))
     draw()
     if (recovery<1) frame = requestAnimationFrame(recover)
    }
    frame = requestAnimationFrame(recover)
   }
  }
 }
 function reset() {
  clock = landing = 0
  score = distance = bonus = height = velocity = jumps = bonusTime = 0
  speed = 190
  scoreLabel.textContent = 0
  obstacles = [{x:431,w:32,h:34}]
  sparks = []
  draw()
 }
 function step(dt) {
  clock += dt
  landing = Math.max(0,landing-dt)
  speed = Math.min(325,speed+dt*4)
  distance += speed*dt
  bonusTime -= dt
  velocity -= 1220*dt
  height = Math.max(0,height+velocity*dt)
  if (!height) {
   if (jumps) landing = .14
   jumps = velocity = 0
  }
  for (const p of sparks) {
   p.life -= dt
   p.x += p.vx*dt
   p.y += p.vy*dt
   p.vy += 460*dt
  }
  sparks = sparks.filter(p => p.life>0)
  for (const item of obstacles) {
   item.x -= speed*dt
   const gap = Math.abs(item.x+item.w/2-playerX)
   if (gap<item.w/2+15 && height<item.h-4) {
    setState('over')
    return
   }
   if (!item.taken && gap<26 && Math.abs(height+19-item.h-53)<27) {
    item.taken = true
    bonus += 10
    bonusTime = reduced.matches ? 0 : .45
    burst(item.x+item.w/2,floor-item.h-53,lime)
   }
  }
  if (obstacles[0].x < -50) obstacles.shift()
  // Space hazards by time, keeping a full jump plus a landing window at top speed.
  const last = obstacles[obstacles.length-1]
  if (last.x<width) {
   obstacles.push({x:last.x+speed*(1.12+Math.random()*.55),w:32+Math.floor(Math.random()*3)*6,h:32+Math.floor(Math.random()*3)*6})
  }
  const next = Math.floor(distance/18)+bonus
  if (next !== score) {
   score = next
   scoreLabel.textContent = score
  }
 }
 function tick(now) {
  // Substeps keep collisions consistent across refresh rates and slow mobile frames.
  const elapsed = Math.min(.08,Math.max(0,now-lastTime)/1000)
  lastTime = now
  const steps = Math.ceil(elapsed*120)
  for (let i=0; i<steps && root.dataset.state==='playing'; i++) step(elapsed/steps)
  draw()
  if (root.dataset.state==='playing') frame=requestAnimationFrame(tick)
 }
 function jump() {
  if (root.hidden || !active) return
  if (root.dataset.state === 'paused') return setState('playing')
  if (root.dataset.state !== 'playing') {
   if (root.dataset.state === 'over') reset()
   setState('playing')
  }
  if (jumps >= 2) return
  landing = 0
  velocity = 450
  jumps++
  burst(playerX-12,floor-height-4,jumps===1 ? '#fff' : lime)
 }
 function suspend() {
  if (root.dataset.state === 'playing') setState('paused')
  if (recovery<1) {
   cancelAnimationFrame(frame)
   recovery = 1
   draw()
  }
 }
 // The intro can hand off or finish while the runner is idle or paused.
 new MutationObserver(() => {
  if (distance === undefined) return
  if (recovery<1 && root.dataset.pixel !== '1') suspend()
  else draw()
 }).observe(root,{attributes:true,attributeFilter:['data-pixel']})
 play.onclick = jump
 document.addEventListener('keydown',event => {
  if (root.hidden || root.closest('[inert]') || event.altKey || event.ctrlKey || event.metaKey || event.isComposing) return
  if (event.target === document.body && event.code === 'Space') {
   // Start with Space after submitting, but leave typing and page navigation alone.
   const box = play.getBoundingClientRect()
   if (box.top<0 || box.bottom>innerHeight || document.querySelector('dialog[open]')) return
   play.focus({preventScroll:true})
  } else if (event.target !== play || !['Space','ArrowUp','Enter'].includes(event.code)) return
  event.preventDefault()
  if (!event.repeat) jump()
 })
 pause.onclick = () => {
  if (root.dataset.state === 'paused') {
   play.focus({preventScroll:true})
   setState('playing')
  } else suspend()
 }
 window.addEventListener('blur',suspend)
 if ('IntersectionObserver' in window) {
  new IntersectionObserver(entries => {
   onScreen = entries[entries.length-1].isIntersecting
   if (!onScreen) suspend()
   updateIdle()
  }).observe(play)
 }
 reduced.addEventListener('change',updateIdle)
 document.addEventListener('visibilitychange',() => {
  if (document.hidden) suspend()
  updateIdle()
 })
 document.addEventListener('toggle',event => {
  if (event.target instanceof HTMLDialogElement && event.target.open) suspend()
 },true)
 window.memdexRunner = {
  sync(waiting, visible) {
   if (waiting !== active) {
    suspend()
    active = waiting
    if (active) {
     reset()
     setState('ready')
    }
   }
   root.hidden = !active || !visible
   if (root.hidden) suspend()
   updateIdle()
  }
 }
})()

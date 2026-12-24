'use strict'
const $ = s => document.querySelector(s)
const main = $('main'), dlg = $('dialog')
let key = 'memdex-final-guest'
const token = n => Array.from(crypto.getRandomValues(new Uint8Array(n)), x=>x.toString(16).padStart(2,'0')).join('')
const fresh = () => ({visitor:token(16), consent:false, topics:[], answers:[], acts:{}, ready:false,playing:false})
function loadGuest(){
let state
try { state=JSON.parse(localStorage.getItem(key)) } catch {}
if(!state || !Array.isArray(state.answers) || !Array.isArray(state.topics) ||
   !state.acts || typeof state.acts!=='object') state=fresh()
return state
}
let state=loadGuest()
let data, items, base, byId, matrix, pair, round, queue=Promise.resolve(), timer
let mode='feed', order=[], shown=0, seen=new Set(), observer
const VIEW_LIMIT=300, VIEW_PENALTY=.28
const pendingViews=new Set()
let viewTimer
function readGuestViews(){
 try{return JSON.parse(localStorage.getItem(key+'-seen')||'[]')}catch{return []}
}
function restoreViews(ids){
 seen=new Set((Array.isArray(ids)?ids:[]).filter(id=>byId.has(id)).slice(-VIEW_LIMIT))
}
function flushViews(){
 clearTimeout(viewTimer)
 if(!user||!pendingViews.size)return
 const ids=[...pendingViews].slice(-VIEW_LIMIT)
 pendingViews.clear()
 queue=queue.then(()=>json('/api/recent-views','POST',{ids})).catch(e=>toast(e.message))
}
function rememberView(id){
 seen.delete(id)
 seen.add(id)
 if(seen.size>VIEW_LIMIT)seen.delete(seen.values().next().value)
 if(!user){
  localStorage.setItem(key+'-seen',JSON.stringify([...seen]))
  return
 }
 pendingViews.delete(id)
 pendingViews.add(id)
 clearTimeout(viewTimer)
 viewTimer=setTimeout(flushViews,150)
}
function viewPenalty(id){return seen.has(id)?VIEW_PENALTY:0}
const image = id => '/image/'+id
const shuffle = list => {
 for(let i=list.length-1;i>0;i--){
  const j=Math.floor(Math.random()*(i+1))
  ;[list[i],list[j]]=[list[j],list[i]]
 }
 return list
}
function toast(text){
 const el=dlg.open ? $('#message') : $('#toast')
 if(!el)return
 el.hidden=false;el.textContent=text
 clearTimeout(timer);timer=setTimeout(()=>el.hidden=true,3500)
}
let user=null,revision=0,snapshot,dirty=false,screenId=0
const rows=new Map()
async function api(url,method='GET',body){
 const h={'X-Memdex':'1'}
 if(data)h['X-Memdex-Adult']=data.adult?'1':'0'
 if(user)h['X-Memdex-User']=String(user.id)
 if(body && !(body instanceof Blob)){h['Content-Type']='application/json';body=JSON.stringify(body)}
 const r=await fetch(url,{headers:h,method,body,cache:'no-store',keepalive:url==='/api/recent-views'})
 if(!r.ok){
  const msg=(await r.json().catch(()=>({}))).detail
  if(r.status===409 && !url.endsWith('register')){alert('Профиль изменился. Загружаем свежие данные.');location.reload()}
  throw Error(typeof msg==='string'?msg:'Не удалось выполнить запрос')
 }
 return r
}
async function json(...params){return (await api(...params)).json()}
function save(){
 dirty=true
 if(mode==='search'&&$('#personal')){
  const p=profile()
  $('#personal').disabled=lockedSearch($('.search').value,$('#where').value)||!(p.total||p.hasTopics||seen.size)
  $('#explain').textContent='Профиль обновлён. Нажми «Найти», чтобы пересчитать выдачу.'
 }
 if(!user){localStorage.setItem(key,JSON.stringify(state));return}
 const copy=structuredClone(state)
 queue=queue.then(async()=>{
  const result=await json('/api/profile','PUT',{rev:revision,state:copy})
  revision=result.rev
 }).catch(e=>toast('Ошибка сохранения. '+e.message))
}
function log(action,item=''){
 if(action!=='erase'&&(!state.consent||!['view','open','save','remove','similar','copy','share','download'].includes(action)))return
 const body={action,item,visitor:state.visitor}
 queue=queue.then(()=>json('/api/event','POST',body)).catch(e=>toast(e.message))
 return queue
}
async function ensure(keys){
 const need=[...new Set(keys)].filter(k=>!rows.has(k))
 if(!need.length)return
 const buf=await (await api('/api/rows?snapshot='+snapshot,'POST',need)).arrayBuffer()
 if(buf.byteLength!==need.length*items.length)throw Error('Обнови каталог')
 need.forEach((k,i)=>rows.set(k,new Uint8Array(buf,i*items.length,items.length)))
 // Retain already cached examples needed for this calculation.
 if(rows.size>240){
  const active=new Set(keys)
  for(const id of rows.keys())if(!active.has(id))rows.delete(id)
 }
}
const privacy='Учитывать мои просмотры и реакции в общей популярности. Можно отключить и удалить вклад в профиле.'
const groups=['Отсылки и лор','Разговорный абсурд','Самоирония','Ирония и насмешка','Жизненные ситуации','Визуальные реакции']
const titles=['Знаток отсылок','Коллекционер абсурда','Мастер самоиронии','Ироничный наблюдатель','Летописец будней','Визуальный рассказчик']
const descriptions=[
 'Тебе чаще заходят шутки, где нужно узнать героя, игру или знакомый сюжет.',
 'Тебя цепляет момент, когда обычный разговор внезапно перестаёт подчиняться логике.',
 'Ты охотно смеёшься над ситуациями, в которых узнаёшь собственные привычки и промахи.',
 'Тебе нравится ловить разницу между тем, что сказано, и тем, что имелось в виду.',
 'Твой частый повод улыбнуться — точная деталь из повседневной жизни.',
 'Тебе часто хватает взгляда героя или странной детали в кадре, чтобы понять шутку.'
]
const colors=['#7351ce','#be5c13','#08745c','#bd426b','#335bbc','#776638']
const thumb=id=>'/thumbnail/'+id
const unique=xs=>[...new Set(xs)]
const sum=xs=>xs.reduce((x,y)=>x+y,0)
const pct=v=>Math.round(100*v)+'%'
const get=id=>byId.get(id)
const saved=id=>!!state.acts[id]?.includes('save')
const sem=(a,b)=>(rows.get(a)[get(b).index]-1)/254
const affinity=(id,v)=>1-sum(data.rows[id].map((x,j)=>Math.abs(x-v[j])))/12
const weights={open:.25,similar:1,copy:2,download:3,share:4,save:5}
function profile(){
 const likes=new Map(),shownInQuiz=[],rejects=[]
 let experience=0
 for(const [a,b,c] of state.answers){
  shownInQuiz.push(a,b)
  for(const [id,side] of [[a,'left'],[b,'right']]){
   if(c===side||c==='both')likes.set(id,c==='both'?2:3)
   else rejects.push(id)
  }
 }
 for(const [id,acts] of Object.entries(state.acts)){
  if(!byId.has(id))continue
  const w=Math.max(0,...acts.map(x=>weights[x]||0))
  if(w){experience+=w/5;likes.set(id,Math.max(w,likes.get(id)||0))}
 }
 const examples=[...likes].sort((a,b)=>b[1]-a[1]).slice(0,100)
 const total=sum(examples.map(e=>e[1]))
 const scores=data.traits.map((_,j)=>sum(examples.map(([id,w])=>data.rows[id][j]*w))/(total||1))
 const mix=experience/(10+experience)
 const topics={},clusters=groups.map(()=>0)
 for(const [id,w] of examples){
  const [,tags,k]=get(id);clusters[k]+=w
  for(const t of tags)topics[t]=(topics[t]||0)+w
 }
 const max=Math.max(1,...Object.values(topics))
 for(const t of unique([...Object.keys(topics),...state.topics])){
  const direct=state.topics.includes(t)?1:0
  topics[t]=state.topics.length&&total?direct*(.7-.4*mix)+(topics[t]||0)/max*(.3+.4*mix):direct||(topics[t]||0)/max
 }
 const hasTopics=Object.keys(topics).length>0
 const W=total?[.48-.10*mix,.22+.15*mix,.23-.05*mix,.07]:[0,0,hasTopics?.93:0,.07]
 if(!hasTopics&&total){W[0]+=W[2];W[2]=0}
 return {scores,topics,clusters,examples,total,W,hasTopics,rejects:rejects.filter(id=>!likes.has(id)),shownInQuiz}
}
function percentiles(values){
 const sorted=values.map((v,i)=>[v,i]).sort((a,b)=>a[0]-b[0]),r=[]
 for(let i=0,j;i<sorted.length;i=j){
  j=i+1;while(j<sorted.length&&sorted[j][0]===sorted[i][0])j++
  for(let k=i;k<j;k++)r[sorted[k][1]]=(i+j-1)/(2*(sorted.length-1))
 }
 return r
}
function similarItems(source){
 // Semantic rows already contain percentiles. Put humor on the same scale.
 const humor=percentiles(items.map(([id])=>affinity(id,data.rows[source])))
 return items.filter(x=>x[0]!==source&&!x[8])
  .map(x=>({id:x[0],score:.5*sem(source,x[0])+.5*humor[x.index]}))
  .sort((a,b)=>b.score-a.score).slice(0,60).map(x=>x.id)
}
function model(p){
 const {examples,total,scores,topics,W,rejects}=p
 const semantic=total?percentiles(items.map(([id])=>sum(examples.map(([ex,w])=>sem(ex,id)*w))/total-(rejects.length?.2*sum(rejects.map(ex=>sem(ex,id)))/rejects.length:0))):[]
 const style=total?percentiles(items.map(([id])=>affinity(id,scores))):[]
 return items.map((item,i)=>{
  const topic=item[1].length?Math.max(...item[1].map(t=>topics[t]||0)):.35
  const parts=[semantic[i]??.5,style[i]??.5,topic,item.popularity??item[4]??.4]
  const value=sum(parts.map((x,j)=>x*W[j]))
  return {id:item[0],value,parts}
 })
}
function ranked(p){
 const skip=new Set([...p.shownInQuiz,...Object.keys(state.acts).filter(saved)])
 const candidates=model(p).filter(o=>!skip.has(o.id)&&!get(o.id)[8])
 const cold=!p.total&&!p.hasTopics
 for(const x of candidates)x.rank=x.value+Math.random()*(cold?.93:.06)-(state.acts[x.id]?.length?.15:0)-viewPenalty(x.id)
 candidates.sort((a,b)=>b.rank-a.rank)
 // Space out topics in a rolling window, including discovery slots.
 const result=[],recent=new Map()
 const limit=2,windowSize=p.shownInQuiz.length&&Object.keys(state.acts).length<10?15:10
 const adjust=(id,delta)=>{
  for(const t of get(id)[1])recent.set(t,(recent.get(t)||0)+delta)
 }
 while(candidates.length&&result.length<240){
  const last=result.length?get(result.at(-1)):null
  const explore=[3,10,17].includes(result.length%20)
  const offset=explore?Math.floor(Math.random()*candidates.length):0
  let choice=offset,best=Infinity
  for(let j=0;j<candidates.length;j++){
   const i=(offset+j)%candidates.length
   const [,tags,k]=get(candidates[i].id)
   // Relax cluster, then adjacency, then quota only if the pool is exhausted.
   const penalty=4*Number(tags.some(t=>recent.get(t)>=limit))
    +2*Number(tags.some(t=>last?.[1].includes(t)))+Number(last?.[2]===k)
   if(penalty<best){choice=i;best=penalty}
   if(!penalty)break
  }
  const [next]=candidates.splice(choice,1)
  result.push(next.id)
  adjust(next.id,1)
  if(result.length>=windowSize)adjust(result.at(-windowSize),-1)
 }
 return result
}
function screen(section){
 cardSizes?.disconnect();screenId++;observer?.disconnect();$('nav').hidden=false
 document.querySelectorAll('nav button').forEach(b=>b.classList.toggle('on',b.id===section))
 scrollTo(0,0)
}
function enter(){
 screen('')
 main.innerHTML=`<section class="intro"><div class="tag">MEMDEX / ТЕСТ НА ЮМОР</div><h1>Что тебя<br>смешит<span>?</span></h1>
 <p>Выбери любимые темы и сыграй 10 раундов. Узнаешь свой стиль юмора и получишь личную ленту.</p>
 <div class="samples">${[0,2,5].map(k=>`<img alt="" src="${thumb(shuffle(base.filter(x=>x[2]===k))[0][0])}">`).join('')}</div>
 <div class="buttons"><button id="start" class="primary">Начать тест →</button><button id="skip">Сразу в ленту</button></div>
 <label class="privacy"><input id="consent" type="checkbox" ${state.consent?'checked':''}> ${privacy}</label>
 <small>Гостевой профиль хранится в этом браузере. Участвовать можно без отправки данных. Встречаются английский текст и грубые шутки.</small></section>`
 function begin(skip){
  state.consent=$('#consent').checked;state.ready=skip;state.playing=false;save();log(skip?'skip':'start')
  if(skip)feed();else choose()
 }
 $('#start').onclick=()=>begin(false);$('#skip').onclick=()=>begin(true)
}
const topicIcon={'Птицы':'🐦','Праздники':'🎉','Математика':'📐','Живопись':'🖼️','История':'🏛️','Космос':'🚀','Медицина':'🩺','Покупки':'🛒','Погода':'🌦️','Комиксы':'💥','Вывески':'🪧','Диаграммы':'📊','Одежда':'👕'}
const emoji='🐈 🐕 🐾 📚 🏠 🍕 🎮 🤝 ⚽ 💤 🎬 🍥 💻 📱 💌 🌿 🚗 🎧 🔬 💬 📖 🎨 💸 🌐'.split(' ')
function choose(editing=false){
 screen('')
 const pick=new Set(state.topics.filter(t=>Object.hasOwn(data.topics,t)))
 main.innerHTML=`<section><div class="tag">УРОВЕНЬ 1 / 2</div><h1>Твои темы</h1><p>Выбери минимум 3 темы. Можно отметить все и изменить выбор позже.</p><div class="topics">${Object.keys(data.topics).map((t,i)=>`<button data-t="${t}">${topicIcon[t]||emoji[i]||"•"} ${t}</button>`).join('')}</div><div class="row sticky"><button id="later">Пропустить</button><button class="primary" id="go"></button></div></section>`
 const update=()=>{
  $('#go').disabled=pick.size<3;$('#go').textContent=(editing?'Сохранить · ':'К игре · ')+pick.size+(editing?'':' →')
  for(const b of document.querySelectorAll('[data-t]')){
   const on=pick.has(b.dataset.t);b.setAttribute('aria-pressed',on)
  }
 }
 for(const b of document.querySelectorAll('[data-t]'))b.onclick=()=>{const t=b.dataset.t;pick.has(t)?pick.delete(t):pick.add(t);update()}
 if(pick.size<state.topics.length){
  const note=document.createElement('p')
  note.textContent='При сохранении новый выбор заменит прежние темы, включая скрытые из списка.'
  $('.topics').before(note)
 }
 function start(ts){
  state.ready=false;state.playing=true;state.answers=[];state.topics=ts;state.pair=null;save()
  ts.forEach(t=>log('topic',t));quiz()
 }
 $('#go').onclick=()=>start([...pick]);$('#later').onclick=()=>start([]);update()
}


async function quiz(){
 screen('')
 round=state.answers.length
 function finish(early){
  state.playing=false;state.ready=true;state.pair=null;save();log(early?'skip':'finish');showProfile()
 }
 if(round===10)return finish(false)
 const p=profile(),ticket=screenId
 await ensure(p.examples.map(([id])=>id))
 if(ticket!==screenId)return
 const used=new Set(p.shownInQuiz),covered=new Set([...used].map(id=>get(id)[2]))
 const first=round<3
 if(!state.pair){
  const frequency=new Map()
  for(const id of used)for(const t of get(id)[1])frequency.set(t,(frequency.get(t)||0)+1)
  const pool=base.filter(([id])=>!used.has(id)).map(([id,tags,k])=>{
   const repeats=Math.max(0,...tags.map(t=>frequency.get(t)||0))
   const inTopic=tags.some(t=>state.topics.includes(t))
   const fit=p.total?affinity(id,p.scores)+sum(p.examples.map(([e,w])=>w*sem(e,id)))/p.total:0
   return {id,tags,k,score:Math.random()*.8+(first&&!covered.has(k)?20:0)
    +(inTopic?.55:0)+(first?0:fit)-.16*repeats-(repeats>=3?6:0)}
  }).sort((a,b)=>b.score-a.score)
  const a=pool[0]
  const b=pool.filter(x=>x.k!==a.k).map(x=>[x.id,x.score-(x.tags.some(t=>a.tags.includes(t))?.65:0)+(round>=8?1-affinity(x.id,data.rows[a.id]):0)]).sort((x,y)=>y[1]-x[1])[0]
  state.pair=shuffle([a.id,b[0]]);save();log('pair',...state.pair,round+1)
 }
 pair=state.pair
 main.innerHTML=`<div class="row"><div class="tag">РАУНД ${round+1} / 10 · ${first?'РАЗНЫЕ СТИЛИ':round<8?'ТВОИ ИНТЕРЕСЫ':'НЕОЖИДАННЫЕ ПАРЫ'}</div><button id="end">Завершить</button></div>
 <progress value="${round+1}" max="10"></progress><h2>Что смешнее?</h2>
 <div class="pair">${pair.map((id,i)=>`<div><button class="choice" data-a="${i?'right':'left'}"><img src="${image(id)}" alt="Мем ${i+1}"><b>${i?'Правый →':'← Левый'}</b></button><button class="zoom" data-zoom="${id}">Увеличить ↗</button></div>`).join('')}</div>
 <div class="buttons center"><button data-a="both">Оба нравятся</button><button data-a="neither">Ни один</button></div>`
 document.querySelectorAll('[data-zoom]').forEach(b=>b.onclick=()=>zoom(b.dataset.zoom))
 const begin=performance.now()
 for(const b of document.querySelectorAll('[data-a]'))b.onclick=()=>{
  if(performance.now()-begin<250||ticket!==screenId)return
  state.answers.push([...pair,b.dataset.a]);state.pair=null;save()
  log(b.dataset.a,...pair,round+1);quiz()
 }
 $('#end').onclick=()=>finish(true)
}
function openMemeDialog(id){
 const img=$('#big')
 const [width,height]=get(id)[7]
 const events=new AbortController()
 const options={signal:events.signal}
 function fit(){
  if(!dlg.open||!img.isConnected)return
  const w=img.naturalWidth||width,h=img.naturalHeight||height
  const css=getComputedStyle(dlg)
  const padding=parseFloat(css.paddingLeft)+parseFloat(css.paddingRight)
  const limit=parseFloat(css.maxHeight)
  const maxWidth=Math.min(w,document.documentElement.clientWidth-24-padding)
  let target=maxWidth
  // Narrow windows can wrap controls onto a second line. Measure again after fitting.
  for(let pass=0;pass<4;pass++){
   dlg.style.setProperty('--meme-width',Math.ceil(Math.max(276,target)+padding)+'px')
   img.style.width=target+'px'
   img.style.height=target*h/w+'px'
   const details=dlg.querySelector('details')
   const expanded=details?.open?details.offsetHeight-details.querySelector('summary').offsetHeight:0
   const overflow=dlg.scrollHeight-expanded-limit
   if(overflow<=0)break
   const next=Math.max(Math.min(maxWidth,Math.min(140,limit*.35)*w/h),target-(overflow+2)*w/h)
   if(next>=target)break
   target=next
  }
 }
 dlg.addEventListener('close',()=>events.abort(),{once:true})
 window.addEventListener('resize',fit,options)
 img.addEventListener('load',fit,options)
 dlg.showModal()
 fit()
 dlg.scrollTop=0
}
function zoom(id){
 dlg.onclose=null;dlg.innerHTML=`<button id="close">Закрыть ×</button><img id="big" src="${image(id)}" alt="Мем крупно">`
 $('#close').onclick=()=>dlg.close();openMemeDialog(id)
}
const bars=xs=>data.traits.map((t,j)=>`<div class="bar"><span>${t}</span><i><em style="width:${pct(xs[j])}"></em></i><b>${pct(xs[j])}</b></div>`).join('')
const axes=['Абсурд','Ирония','Самоирония','Жизненность','Лор','Сюрреализм']
function radar(x,y){
 const point=(i,v)=>[180+98*v*Math.sin(i*Math.PI/3),144-98*v*Math.cos(i*Math.PI/3)]
 const poly=(v,c)=>`<polygon stroke="${c}" fill="${c}29" stroke-width="2" points="${[0,1,3,4,7,11].map((j,i)=>point(i,v[j]).join(',')).join(' ')}"/>`
 return `<svg viewBox="0 0 360 286" role="img" aria-label="Шесть черт юмора">${[1,.75,.5,.25].map(v=>poly(Array(12).fill(v),'#c5ccd4')).join('')}${poly(x,'#6245ce')}${y?poly(y,'#008069'):''}${axes.map((t,i)=>{const [a,b]=point(i,1.38);return `<text x="${a}" y="${b+4}" font-size="11" text-anchor="middle">${t}</text>`}).join('')}</svg>`
}
function map(p){
 const pos=([x,y])=>[180+98*x,111+82*y]
 const coords=[5,6].map(j=>sum(p.examples.map(([id,w])=>get(id)[j]*w))/p.total)
 return `<svg viewBox="0 0 360 222" aria-label="Карта юмора" role="img">${items.filter((_,i)=>i%12===0).map((x,i)=>{const [a,b]=pos(x.slice(5,7));return `<circle cx="${a+2*Math.sin(i)}" cy="${b+2*Math.cos(i)}" r="1.8" fill="${colors[x[2]]}" opacity=".45"/>`}).join('')}<circle cx="${pos(coords)[0]}" cy="${pos(coords)[1]}" r="8" fill="#152336" stroke="white" stroke-width="3"/></svg>`
}
function showProfile(){
 mode='profile'
 screen('profile')
 const p=profile(),{scores,clusters,total,W}=p
 const order=clusters.map((v,i)=>i).sort((a,b)=>clusters[b]-clusters[a]),k=order[0]
 const ts=Object.keys(p.topics).sort((a,b)=>p.topics[b]-p.topics[a]).slice(0,Math.max(5,state.topics.length))
 const top=scores.map((v,i)=>[v,i]).filter(([v,i])=>v>0&&![8,9,10].includes(i)).sort((a,b)=>b[0]-a[0]).slice(0,3)
 const signature=scores.map(x=>Math.round(x*100).toString(36).padStart(2,'0')).join('')
 const examples=p.examples.slice().sort((a,b)=>affinity(b[0],scores)-affinity(a[0],scores)).slice(0,3)
 let txt=total?descriptions[k]+(clusters[order[1]]>=.2*total?' Второй любимый стиль — '+groups[order[1]].toLowerCase()+'.':''):'Выбери мемы в тесте или сохрани понравившиеся в ленте, чтобы увидеть свой портрет.'
 if(total){
  const favorite=Object.keys(p.topics).sort((a,b)=>p.topics[b]-p.topics[a])[0]
  const emphasis=['Тебе близки шутки, которые нарушают привычную логику.','Ты ценишь контраст между словами и происходящим.','Иногда особенно интересно гадать, где шутка, а где искренность.','Узнавать себя в герое — часть удовольствия.','Узнаваемая сцена из жизни для тебя часто важнее неожиданной развязки.','В твоей подборке есть место острым подколам.','Тебе интересно соединять несколько подсказок в одну шутку.','Тебе нравятся знакомые персонажи и отсылки.','','','','Похоже, тебе нравятся невозможные сочетания в кадре.']
  const lead=top.find(([v,j])=>v>=.45&&j!==[7,0,3,1,4,11][k])
  if(lead)txt+=' '+emphasis[lead[1]]
  if(favorite)txt+=' В ленте сейчас больше места для темы «'+favorite+'».'
  if(p.examples.length<4)txt+=' Пока это первое впечатление — добавь ещё несколько мемов в избранное.'
 }
 main.innerHTML=`<section class="hero"><div class="row stats-head"><div class="tag"><span id="statsName"></span> · МЕМОВ В ПРОФИЛЕ — ${p.examples.length}</div></div><h1>${total?titles[k]:'Твой юмор'}</h1><p>${txt}</p>
 <div class="buttons">${ts.map(t=>`<span class="chip">${t}</span>`).join('')}</div>
 <button class="primary" id="back">В мою ленту →</button></section>
 ${total?`<div class="grid"><section><h3>Почерк юмора</h3><div id="radar">${radar(scores)}</div><small>Средние оценки признаков в выбранных мемах. Чем дальше от центра, тем сильнее выражен признак.</small></section>
 <section><h3>Что встречается чаще</h3>${top.map(([v,j])=>`<div class="trait"><b>${data.traits[j]}</b><strong>${pct(v)}</strong></div>`).join('')}<h3>Твоя подборка</h3><div class="examples">${examples.map(([id])=>`<button data-zoom="${id}"><img src="${thumb(id)}" alt="Открыть пример"></button>`).join('')}</div></section>
 <section><h3>Все 12 признаков</h3>${bars(scores)}</section><section><h3>Ты на карте юмора</h3>${map(p)}<small>Чёрная точка — центр твоих выборов. Остальные — мемы на двух осях PCA. Близость на плоскости приблизительна.</small></section></div>
 <section><h3>Состав твоего профиля</h3>${order.map(i=>`<div class="bar"><span>${groups[i]}</span><i><em style="background:${colors[i]};width:${pct(clusters[i]/total)}"></em></i><b>${pct(clusters[i]/total)}</b></div>`).join('')}<small>Учитываем силу взаимодействий. Это описание текущего выбора, а не психологический тест.</small></section>
 <section><h3>Сравни с другом</h3><p>Передай другу свой код. В нём только 12 округлённых оценок. Введи его код, чтобы наложить диаграммы.</p><input id="code" readonly value="${signature}" aria-label="Мой код"><div class="buttons"><input id="friend" maxlength="24" placeholder="Код друга"><button id="compare">Сравнить</button></div><div id="comparison"></div></section>`:''}
 <section><h3>Как строится лента</h3><p>${p.total||p.hasTopics?['Содержание','Юмор','Темы','Популярность'].map((s,j)=>s+' '+(W[j]*100).toLocaleString('ru-RU',{maximumFractionDigits:1})+'%').join(' · '):'Пока 93% случайности и 7% популярности.'}</p><small>Чередуем темы и оставляем около 15% мест для открытий. Стартовая оценка популярности весит столько же, сколько один зритель.</small>
 <div class="buttons"><button id="again">Пройти заново</button><button id="edit">Изменить темы</button></div>
 <details><summary>Данные · ${state.consent?'сбор включён':'сбор выключен'}</summary><p>${privacy}</p><button id="change">${state.consent?'Отключить':'Включить'}</button> <button id="erase">Удалить мои данные</button></details></section>`
 if(total){
  $('#code').onclick=e=>e.target.select()
  $('#compare').onclick=()=>{
   const s=$('#friend').value.trim()
   const v=s.match(/.{2}/g)?.map(z=>parseInt(z,36)/100)
   if(!/^[0-9a-z]{24}$/i.test(s)||v.some(x=>x>1))return toast('Проверь код из 24 знаков')
   $('#comparison').innerHTML='<p>Сходство по 12 признакам · '+pct(1-sum(v.map((x,i)=>Math.abs(x-scores[i])))/12)+'</p>'+radar(scores,v)+'<small>Фиолетовый — ты, зелёный — друг.</small>'
  }
 }
 document.querySelectorAll('[data-zoom]').forEach(b=>b.onclick=()=>showItem(b.dataset.zoom,0))
 $('#statsName').textContent=user?.username||'МОЙ MEMDEX'
 $('#back').onclick=()=>feed()
 main.insertAdjacentHTML('beforeend',milestones())
 if(user){
  main.insertAdjacentHTML('beforeend','<button id="out">Выйти из профиля</button>')
  $('#out').onclick=async()=>{flushViews();await queue;await json('/api/account/logout','POST');location.reload()}
 }
 $('#again').onclick=enter
 $('#edit').onclick=()=>{choose(true);$('#go').onclick=()=>{state.topics=[...document.querySelectorAll('[data-t][aria-pressed=true]')].map(b=>b.dataset.t);save();showProfile()};$('#later').textContent='Отмена';$('#later').onclick=showProfile}
 $('#change').onclick=()=>{state.consent=!state.consent;save();if(!state.consent)log('erase');showProfile()}
 $('#erase').onclick=async()=>{
  if(confirm('Удалить события этого браузера, профиль и избранное?')&&await log('erase','','',0,'profile')){clearTimeout(viewTimer);pendingViews.clear()
   if(user)await json('/api/recent-views','POST',{ids:[]})
   else localStorage.removeItem(key+'-seen')
   state=fresh();save();seen.clear();enter()}
 }
}


function act(action,id,slot){
 if(action==='open')state.history=[id,...(state.history||[]).filter(x=>x!==id)]
 const list=state.acts[id] ||= []
 if(action==='remove')state.acts[id]=list.filter(x=>x!=='save')
 else if(!list.includes(action))list.push(action)
 if(!state.acts[id].length)delete state.acts[id]
 save();log(action,id,'',slot,mode)
}
function toggle(id,slot){
 act(saved(id)?'remove':'save',id,slot)
 for(const b of document.querySelectorAll('[data-save="'+id+'"]')){
  b.setAttribute('aria-pressed',String(saved(id)))
  if(b.classList.contains('mark')){labelMark(b,id);continue}
  b.textContent=saved(id)?'♥ Сохранено':'♡ Сохранить'
 }
 if(mode==='saved'&&!saved(id)&&!dlg.open)feed('saved')
}
const heart=id=>`<button data-save="${id}" aria-pressed="${saved(id)}">${saved(id)?'♥ Сохранено':'♡ Сохранить'}</button>`
function showItem(id,slot){
 const topic=get(id)[1].map(t=>`<button class="topic-link">${t}</button>`).join(' ')
 rememberView(id)
 act('open',id,slot)
 dlg.innerHTML=`<div class="line"><b>${topic||'Мем'}</b><button id="close">Закрыть ✕</button></div>
 <img id="big" src="${image(id)}" alt="Выбранный мем">
 <div class="buttons">${heart(id)}<a class="pill" href="${image(id)}" download="memdex-${id}">Скачать</a>
 ${navigator.clipboard?.write&&window.ClipboardItem?'<button id="copyImage">Копировать</button>':''}
 ${navigator.share?'<button id="send">Поделиться</button>':''}</div>
 <button id="related"><svg aria-hidden="true"><use href="#idea"/></svg>Найти похожее</button>
 <p id="message" hidden></p>
 <details><summary>Портрет мема</summary>${bars(data.rows[id])}${[data.estimated?.[id]].flat().includes('colloquial')?'<small>Разговорность подписи не определена. Для расчёта использована медиана по каталогу (50%).</small>':''}</details>`
 $('#close').onclick=()=>dlg.close()
 dlg.querySelectorAll('.topic-link').forEach(b=>b.onclick=()=>{
  dlg.onclose=null;dlg.close();feed('find',null,b.textContent)
 })
 dlg.querySelector('a').onclick=()=>act('download',id,slot)
 dlg.querySelector('[data-save]').onclick=()=>toggle(id,slot)
 $('#related').onclick=()=>{
  act('similar',id,slot);dlg.onclose=null;dlg.close();feed('similar',id)
 }
 if($('#copyImage'))$('#copyImage').onclick=async()=>{
  try{
   const canvas=document.createElement('canvas'),img=$('#big')
   canvas.width=img.naturalWidth;canvas.height=img.naturalHeight
   canvas.getContext('2d').drawImage(img,0,0)
   const png=new Promise(resolve=>canvas.toBlob(resolve))
   await navigator.clipboard.write([new ClipboardItem({'image/png':png})])
   act('copy',id,slot);toast('Скопировано')
  }catch{toast('Не удалось скопировать. Можно скачать файл.')}
 }
 if($('#send'))$('#send').onclick=async()=>{
  try{await navigator.share({url:location.origin+image(id)});act('share',id,slot)}
  catch(e){if(e.name!=='AbortError')toast('Не удалось поделиться')}
 }
 dlg.onclose=()=>{if(mode==='profile')showProfile();if(mode==='saved'&&!saved(id))feed('saved')}
 openMemeDialog(id)
}
let cardSizes
function labelMark(button,id){
 button.title=saved(id)?'Убрать из избранного':'В избранное'
 button.setAttribute('aria-label',button.title)
}
function more(){
 const end=Math.min(order.length,shown+20)
 while(shown<end){
  const id=order[shown++],slot=shown
  const tile=document.createElement('article')
  tile.className='tile'
  tile.innerHTML=`<button class="photo" aria-haspopup="dialog"><img loading="lazy" src="${thumb(id)}" width="${get(id)[7][0]}" height="${get(id)[7][1]}" alt="Открыть мем ${slot}"></button><button class="mark" data-save="${id}" aria-pressed="${saved(id)}"><svg aria-hidden="true"><use href="#heart"/></svg></button>`
  labelMark(tile.querySelector('.mark'),id)
  const tags=document.createElement('div')
  tags.className='facet-list'
  for(const name of get(id)[1]){
   const tag=document.createElement('button')
   tag.textContent=name
   tag.onclick=()=>feed('find',null,name)
   tags.append(tag)
  }
  if(tags.childElementCount)tile.append(tags)
  tile.querySelector('.photo').onclick=()=>showItem(id,slot)
  tile.querySelector('[data-save]').onclick=()=>toggle(id,slot)
  const img=tile.querySelector('img')
  img.dataset.id=id;img.dataset.slot=slot
  img.onload=()=>{if(img.isConnected)observer?.observe(img)}
  $('.feed').append(tile)
  cardSizes.observe(tile)
  if(img.complete&&img.naturalWidth)observer.observe(img)
 }
 $('#more').hidden=shown>=order.length
 $('#total').textContent=order.length?'Мемов в подборке — '+order.length.toLocaleString('ru'):'Здесь пока пусто'
}
function list(ids){
 observer?.disconnect()
 order=ids;shown=0
 const grid=$('.feed')
 cardSizes?.disconnect()
 grid.replaceChildren()
 cardSizes=new ResizeObserver(entries=>{
  if(!grid.isConnected)return
  const gap=parseFloat(getComputedStyle(grid).columnGap)
  for(const {target,contentRect} of entries){
   if(target.parentElement===grid)target.style.gridRowEnd='span '+Math.ceil((contentRect.height+gap)/4)
  }
 })
 observer=new IntersectionObserver(entries=>{
  for(const e of entries){
   const img=e.target
   clearTimeout(img.trigger)
   if(e.intersectionRatio>=.5){
    img.trigger=setTimeout(()=>{
     if(!img.isConnected||document.hidden||dlg.open)return
     const rect=img.getBoundingClientRect()
     if(Math.min(innerHeight,rect.bottom)-Math.max(0,rect.top)<rect.height*.5)return
     rememberView(img.dataset.id)
     log('view',img.dataset.id,'',Number(img.dataset.slot),mode)
    },1000)
   }
  }
 },{threshold:[0,.5]})
 more()
}

const lockedSearch=(q,field)=>['ocr','bm25','rrf'].includes(field)||/["«»“”]/.test(q)
async function search(query,personal,p,filter,emotion){
 if(!/[\p{L}\p{N}]/u.test(query))return {ids:[],personal:false}
 const path='/api/search?'+new URLSearchParams({q:query,mode:filter,emotion,compact:true})
 // Guests keep their preferences in the browser. Account searches wait for
 // pending changes so that the server always ranks using the latest profile.
 if(personal){flushViews();await queue}
 const result=await json(path,personal&&user?'POST':'GET')
 if(result.version!==snapshot)throw Error('Каталог обновился. Перезагрузи страницу.')
 const indices=result.indices
 let applied=result.personal
 if(personal&&!user&&indices.length>1){
  const values=p.total||p.hasTopics?await score(p):null
  const head=indices.slice(0,30)
  const tastes=percentiles(head.map(i=>(values?values[i].value:0)-viewPenalty(items[i][0])))
  const ranked=head.map((index,i)=>({index,value:.8*(1-i/(head.length-1))+.2*tastes[i]}))
  ranked.sort((a,b)=>b.value-a.value)
  indices.splice(0,head.length,...ranked.map(o=>o.index))
  applied=true
 }
 return {ids:indices.map(i=>items[i][0]),personal:applied}
}

async function score(p,feedMode=false,extra=[]){
 const stats=await json('/api/popularity')
 for(const x of items){
  const [n,s]=stats[x[0]]||[0,0]
  x.popularity=(x[4]+s)/(1+n)
 }
 await ensure([...p.examples.map(x=>x[0]),...p.rejects,...extra])
 return feedMode?ranked(p):model(p)
}
function milestones(){
 const opened=state.history?.length||0,n=Object.keys(state.acts).filter(saved).length
 const tasks=[['Первый взгляд',opened,1],['Знаток юмора',state.answers.length,10],['Коллекционер',n,10],['Исследователь',opened,50]]
 return '<section><h3>Достижения</h3><div class="badges">'+tasks.map(([name,count,goal])=>'<div class="'+(count>=goal?'won':'')+'"><b>'+name+'</b><progress value="'+Math.min(count,goal)+'" max="'+goal+'"></progress><small>'+count+' / '+goal+'</small></div>').join('')+'</div></section>'
}
const prompts = {
 meaning: ['О чём шутка?', 'снова не выспался', 'сдача лаб', 'дедлайн завтра', 'пришла зарплата'],
 image: ['Что на картинке?', 'кот в шоке', 'собака за столом', 'два кота на диване', 'утка спит'],
 text: ['Слова с мема', 'как высыпаться', 'не будите во мне зверя', 'я не могу слушать', 'всё хорошо']
}

const searchKinds={meaning:['По смыслу','idea','auto'],image:['По картинке','picture','desc'],text:['По тексту','letters','bm25']}
const modeBar=`<div class="modes" role="radiogroup" aria-label="Как искать мем">${Object.entries(searchKinds).map(([key,[title,icon]])=>`<label><input type="radio" name="mode" value="${key}"><span><svg aria-hidden="true"><use href="#${icon}"/></svg>${title}</span></label>`).join('')}</div>`
function bindModes(input,initial,onChange){
 const controls=[...document.querySelectorAll('.modes input')]
 function select(kind){
  for(const radio of controls)radio.checked=radio.value===kind
  input.placeholder=prompts[kind][0]
  document.querySelectorAll('.suggest button').forEach((b,i)=>b.textContent=prompts[kind][i+1])
 }
 for(const radio of controls)radio.onchange=()=>{select(radio.value);onChange(radio.value)}
 select(initial)
 return select
}
function glide(top){
 window.scrollTo({top:Math.max(0,top),behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth'})
}
function landing(toFeed=false){
 if($('#recommendations')){
  if(toFeed)scrollFeed()
  else glide(0)
  return
 }
 screen('find');mode='feed'
 const ticket=screenId
 function scrollFeed(){
  const target=$('#recommendations')
  if(target)glide(scrollY+target.getBoundingClientRect().top-$('header').offsetHeight-12)
 }
 main.innerHTML=`<div class="splash">
 <div class="poster"><img class="left" src="/ui/six-seven.webp" alt=""><h1>Найди тот<br>самый <span>мем</span></h1><img class="right" src="/ui/vozduhany.webp" alt=""></div>
 <form id="lookup">${modeBar}<div class="finder"><input type="search" required maxlength="160" placeholder="Опиши мем или введи фразу" aria-label="Поиск"><button type="button" class="camera" title="Загрузить картинку" aria-label="Загрузить картинку"><svg><use href="#camera"/></svg></button><button class="primary">Найти</button></div></form>
 <div class="suggest">${['Кот за компьютером','Когда завтра экзамен','Хочу спать','Программист'].map(q=>'<button>'+q+'</button>').join('')}</div>
 <small>В каталоге — ${items.length.toLocaleString('ru')} · поиск по тексту и смыслу</small></div>
 <div id="recommendations" role="region" aria-label="Рекомендации">
 <div class="row feed-head"><div class="feed-title"><svg aria-hidden="true"><use href="#spark"/></svg><h2>Для тебя</h2></div>
 <div class="feed-actions">${state.answers.length?'':'<button id="test">Пройти тест →</button>'}<button id="refresh" aria-label="Обновить ленту" title="Обновить ленту">↻</button></div></div>
 <small id="total" role="status">Подбираем мемы…</small>
 <div class="feed"></div><button id="more" hidden>Показать ещё ↓</button></div>`
 let kind='meaning'
 bindModes($('#lookup input[type=search]'),kind,value=>{kind=value})
 $('#lookup').onsubmit=e=>{e.preventDefault();feed('find',null,$('#lookup input[type=search]').value,kind)}
 document.querySelectorAll('.suggest button').forEach(b=>b.onclick=()=>feed('find',null,b.textContent,kind))
 if($('#test'))$('#test').onclick=enter
 $('.camera').onclick=upload
 const refresh=$('#refresh')
 const moreButton=$('#more')
 async function load(append=false){
  if(refresh.disabled)return
  refresh.disabled=moreButton.disabled=true
  try{
   if(!append||dirty){
    const prev=append?order.slice(0,shown):[],used=new Set(prev)
    const next=await score(profile(),true)
    if(ticket!==screenId)return
    if(append)order=prev.concat(next.filter(x=>!used.has(x)))
    else list(next)
    dirty=false
   }
   if(append)more()
  }catch(e){
   if(ticket===screenId)$('#total').textContent='Не удалось загрузить ленту. Нажми ↻, чтобы повторить.'
  }finally{refresh.disabled=moreButton.disabled=false}
 }
 refresh.onclick=()=>load()
 moreButton.onclick=()=>load(true)
 load()
 if(toFeed)scrollFeed()
}
async function upload(){
 const file=document.createElement('input')
 file.type='file';file.accept='image/*'
 file.onchange=async()=>{
  if(!file.files.length)return
  try{
   const ids=await json('/api/search/image','POST',file.files[0])
   feed('photo',ids)
  }catch(e){toast(e.message)}
 }
 file.click()
}
function feed(kind='feed',source=null,query='',initial='meaning'){
 if(kind==='feed')return landing(true)
 screen(({saved:'favs',recent:'recent'})[kind]||'find');mode=kind
 const ticket=screenId
 const title={saved:'Избранное',recent:'Недавние',feed:'Для тебя',find:'Поиск',photo:'По картинке',similar:'Похожие мемы'}[kind]
 main.innerHTML=`<div class="row"><h2>${title}</h2>${kind==='recent'?'':'<button id="refresh">Обновить ↻</button>'}</div>
 <div class="searchbox">${modeBar}<div class="finder"><input class="search" type="search" placeholder="Поиск по всем мемам" aria-label="Поиск" maxlength="160"><button class="camera" title="Загрузить картинку" aria-label="Загрузить картинку"><svg><use href="#camera"/></svg></button><button class="primary" id="submit">Найти</button></div>
 <div class="row"><small id="total"></small><div class="filters"><select id="where" aria-label="Где искать"><option value="auto">Везде</option><option value="semantic">Семантический поиск</option><option value="ocr">Точная надпись</option><option value="desc">Описание и темы</option><option value="bm25">Слова на меме</option><option value="rrf">Слияние рангов</option></select><select id="emotion" aria-label="Эмоция"><option value="">Все эмоции</option></select><label><input type="checkbox" id="personal" checked> Под мой вкус</label></div></div>
 <small id="explain"></small></div><div class="feed"></div><button id="more" hidden>Показать ещё ↓</button>`
 const field=$('.search'),toggle=$('#personal')
 for(const t of emotions)$('#emotion').add(new Option(t,t))
 const where=$('#where')
 where.value=searchKinds[initial][2]
 const selectKind=bindModes(field,initial,k=>{where.value=searchKinds[k][2];update()})
 field.value=query
 let seq=0,delay
 async function update(){
  clearTimeout(delay)
  if(ticket!==screenId)return
  const turn=++seq,p=profile(),q=field.value.trim(),filter=$('#where').value,emotion=$('#emotion').value
  const fixed=lockedSearch(q,filter),has=!!(p.total||p.hasTopics||seen.size)
  toggle.disabled=fixed||!has
  toggle.checked=!toggle.disabled&&localStorage.getItem('memdex-personal-search')!=='off'
  let personal=toggle.checked
  mode=q?'search':kind
  $('.filters').hidden=!q
  $('#total').textContent='Подбираем мемы…'
  let result
  if(q){
   $('#more').hidden=true
   $('#explain').textContent=''
   try{
    const reply=await search(q,personal,p,filter,emotion)
    result=reply.ids;personal=reply.personal
   }catch(e){
    if(ticket!==screenId||turn!==seq)return
    list([]);$('#total').textContent='Ошибка поиска'
    $('#explain').textContent=e.message+' Нажми «Найти», чтобы повторить.'
    return
   }
  }
  else if(kind==='saved')result=Object.keys(state.acts).filter(saved).reverse()
  else if(kind==='recent')result=state.history||[]
  else if(kind==='photo')result=source
  else if(kind==='similar'){
   await ensure([source])
   result=similarItems(source)
  }else result=[]
  if(ticket!==screenId||turn!==seq)return
  list(result);dirty=false
  if(q){
   const note=filter==='ocr'||/["«»“”]/.test(q)?'Точное совпадение без изменения порядка.':fixed?'Сортировка по совпадениям без персонализации.':personal?'80% — соответствие запросу, 20% — твой вкус. Меняется только порядок первых '+Math.min(30,result.length)+'.':!has?'Пройди тест или сохрани мем, чтобы включить персональный поиск.':'Обычный поиск. Включи «Под мой вкус», чтобы сравнить порядок.'
   $('#explain').textContent=result.length?note:'Попробуй другую фразу или сними фильтр.'
  }else $('#explain').textContent=kind==='photo'?'По яркости и композиции':kind==='similar'?'Учитываем и смысл мема, и стиль юмора.':''
 }
 field.oninput=()=>{seq++;clearTimeout(delay);delay=setTimeout(update,180)}
 field.onkeydown=e=>{if(e.key==='Enter')update()}
 toggle.onchange=()=>{localStorage.setItem('memdex-personal-search',toggle.checked?'on':'off');update()}
 $('#submit').onclick=$('#emotion').onchange=update
 where.onchange=()=>{
  selectKind(where.value==='desc'?'image':['ocr','bm25','rrf'].includes(where.value)?'text':'meaning')
  update()
 }
 $('.camera').onclick=upload
 if($('#refresh'))$('#refresh').onclick=update
 $('#more').onclick=more
 update()
}
let emotions=[]
function account(){
 dlg.onclose=null
 if(user)return showProfile()
  dlg.innerHTML=`<div class="line"><h2>Аккаунт Memdex</h2><button id="close">Закрыть</button></div><form id="auth"><p>Сохраняй свой профиль и коллекцию на разных устройствах.</p>
  <input name="username" required minlength="3" maxlength="32" placeholder="Имя пользователя" autocomplete="username">
  <input name="password" type="password" required minlength="8" maxlength="128" placeholder="Пароль · от 8 символов" autocomplete="current-password">
  <p id="message" hidden></p><div class="buttons"><button class="primary" value="login">Войти</button><button value="register">Зарегистрироваться</button></div></form>`
  if(location.protocol==='http:'&&!['127.0.0.1','localhost'].includes(location.hostname))
   $('#auth p').textContent='Тестовая сеть Sirius без HTTPS. Используй отдельный тестовый пароль или продолжай как гость.'
  $('#auth').onsubmit=async e=>{
   e.preventDefault()
   try{
    await queue
    const a=await json('/api/account/'+e.submitter.value,'POST',Object.fromEntries(new FormData(e.target)))
    user=a.user
    const remote=await json('/api/profile')
    if((state.topics.length||state.answers.length||Object.keys(state.acts).length)&&confirm('Перенести гостевые предпочтения и избранное в этот аккаунт?')){
     const guest=state
     state=remote.state||fresh()
     revision=remote.rev
     for(const [id,acts] of Object.entries(guest.acts))state.acts[id]=unique([...(state.acts[id]||[]),...acts])
    if(!state.answers.length&&!state.playing){
     state.answers=guest.answers
     state.pair=guest.pair
     state.playing=guest.playing
    }
     state.ready=true
     state.topics=unique([...state.topics,...guest.topics])
     state.history=unique([...(guest.history||[]),...(state.history||[])])
     const result=await json('/api/profile','PUT',{rev:revision,state})
     if(result.rev){
      if(seen.size)await json('/api/recent-views','POST',{ids:[...seen]})
      localStorage.removeItem(key+'-seen')
      localStorage.removeItem(key)
     }
    }
    location.reload()
   }catch(err){toast(err.message)}
  }
 const settings=document.createElement('a')
 settings.href='#preferences'
 settings.textContent='Настройки рекомендаций'
 settings.style.cssText='display:block;text-align:center;margin:16px 0 6px;color:inherit'
 settings.onclick=e=>{e.preventDefault();dlg.close();showProfile()}
 dlg.append(settings)
 $('#close').onclick=()=>dlg.close()
 dlg.showModal()
}
async function chooseMode(adult){
  flushViews();await queue
  await json('/api/age','POST',{adult})
  localStorage.setItem('memdex-age-change',token(8))
  location.reload()
 }
function ageDialog(){
 dlg.onclose=null
 dlg.innerHTML=`<div class="line"><h2>Возрастной режим</h2><button id="close">Закрыть</button></div>
 <p>${data.adult?'Сейчас включён каталог 18+.':'Сейчас открыт обычный каталог.'} Тебе уже исполнилось 18 лет?</p>
 <p>Если тебе есть 18, можно включить взрослый контент в поиске, тесте и ленте. В каждом режиме свои предпочтения, история и избранное.</p>
 <small>Доступ 18+ действует до 8 часов в этом браузере. Чтобы вернуться к обычному каталогу, нажми 18+ в шапке.</small>
 <div class="buttons"><button id="safeMode" class="primary">Остаться в 18−</button><button id="adultMode">Да, мне есть 18 лет</button></div>`
 $('#close').onclick=()=>dlg.close()
 $('#safeMode').onclick=()=>dlg.close()
 $('#adultMode').onclick=()=>chooseMode(true)
 dlg.showModal()
}
async function init(){
 const [response,a,remote]=await Promise.all([api('/api/index?compact=true'),json('/api/account'),json('/api/profile')])
 snapshot=response.headers.get('X-Snapshot')
 if(remote.owner!==(a.user?.id??null)||remote.snapshot!==snapshot){
  throw Error('Во время загрузки изменился аккаунт или каталог')
 }
 data=await response.json()
 if(data.adult){key='memdex-final-adult-guest';state=loadGuest()}
 if(remote.age_enabled){
  const badge=$('#age')
  badge.textContent=data.adult?'18+':'18−'
  badge.title=data.adult?'Вернуться к обычному каталогу':'Включить каталог 18+'
  badge.setAttribute('aria-label',badge.textContent+'. '+badge.title)
  badge.onclick=data.adult?()=>chooseMode(false):ageDialog
  badge.hidden=false
 }
 items=data.items
 byId=new Map(items.map((x,i)=>{
  x.index=i
  x[1]=x[1].map(t=>t.replace(/[<>&"']/g,''))
  return [x[0],x]
 }))
 emotions=unique(items.flatMap(x=>x[10].split(' '))).filter(Boolean).sort()
 base=items.filter(x=>!x[8]&&data.rows[x[0]].some(v=>v>=.5))
 user=a.user
 if(user){
  revision=remote.rev;state=remote.state||fresh()
  $('#account span').textContent=user.username
  $('#account').classList.add('signed-in')
  $('#account').title='Статистика · '+user.username
  $('#account').setAttribute('aria-label',$('#account').title)
  for(const id of a.favorites)if(!saved(id))(state.acts[id]||=[]).push('save')
 }
 state.answers=state.answers.filter(([a,b])=>byId.has(a)&&byId.has(b))
 state.history=(state.history||[]).filter(k=>byId.has(k))
 state.topics=state.topics.filter(t=>Object.hasOwn(data.topics,t)||data.legacyTopics?.includes(t))
 for(const id of Object.keys(state.acts))if(!byId.has(id))delete state.acts[id]
 restoreViews(user?remote.seen:readGuestViews())
 window.addEventListener('pagehide',flushViews)
 document.addEventListener('visibilitychange',()=>{if(document.hidden)flushViews()})
 if(state.pair?.some(k=>!byId.has(k)))state.pair=null
 $('#find').onclick=()=>landing()
 $('#account').onclick=account
 $('#recent').onclick=()=>feed('recent')
 $('#favs').onclick=()=>feed('saved')
 if(state.playing)quiz();else landing()
 if(data.adult){
  window.addEventListener('pageshow',e=>{if(e.persisted)location.reload()})
  setInterval(async()=>{if(!document.hidden)await json('/api/profile')},60000)
 }
 window.addEventListener('focus',async()=>{
  flushViews();await queue
  const p=await json('/api/profile')
  if(p.snapshot!==snapshot||p.owner!==(user?.id??null)||p.rev!==revision)location.reload()
  else if(user&&!pendingViews.size)restoreViews(p.seen)
 })
 window.addEventListener('storage',e=>{if(!user&&e.key===key+'-seen')restoreViews(readGuestViews());if(e.key==='memdex-age-change'||(!user&&e.key===key))location.reload()})
}
window.addEventListener('unhandledrejection',e=>{console.error(e.reason);toast('Не удалось обновить данные. Попробуй ещё раз.')})
init().catch(e=>{console.error(e);main.textContent='Не удалось загрузить подборку. Обнови страницу.'})

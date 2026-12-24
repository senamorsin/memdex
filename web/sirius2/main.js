'use strict'
const $ = s => document.querySelector(s)
const main = $('main'), dlg = $('dialog')
const key = 'memdex-sirius-2'
const token = n => Array.from(crypto.getRandomValues(new Uint8Array(n)), x=>x.toString(16).padStart(2,'0')).join('')
const fresh = () => ({visitor:token(16), consent:false, topics:[], answers:[], acts:{}, ready:false,playing:false})
let state = JSON.parse(localStorage.getItem(key) || 'null') || fresh()
let data, items, base, byId, matrix, pair, round, queue=Promise.resolve(), timer
let mode='feed', order=[], shown=0, seen=new Set(), observer
const save = () => localStorage.setItem(key,JSON.stringify(state))
const image = id => '/full/'+id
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
function log(action,item='',other='',slot=0,origin='quiz'){
 if(!state.consent && action!=='erase')return
 const body=JSON.stringify({visitor:state.visitor,nonce:token(12),action,item,other,slot,origin})
 queue=queue.then(async()=>{
  const r=await fetch('/pilot/event',{method:'POST',headers:{'Content-Type':'application/json'},body,keepalive:true})
  if(!r.ok)throw Error()
  return true
 }).catch(()=>{toast('Не удалось отправить действие');return false})
 return queue
}
const privacy='Участвовать в исследовании. Сервер сохранит случайный код браузера, время, выбранные темы, пары, позиции, показы и действия в тестовой ленте. Текст запросов, имя и IP в базу не записываются. Удалить записи можно в профиле этого браузера.'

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
const thumb=id=>'/pilot/image/'+id
const unique=xs=>[...new Set(xs)]
const sum=xs=>xs.reduce((x,y)=>x+y,0)
const pct=v=>Math.round(100*v)+'%'
const get=id=>byId.get(id)
const saved=id=>!!state.acts[id]?.includes('save')
const sem=(a,b)=>(matrix[get(a).index*items.length+get(b).index]-1)/254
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
 const W=total?[.50-.10*mix,.20+.15*mix,.25-.05*mix,.05]:[0,0,hasTopics?.95:0,.05]
 if(!hasTopics&&total){W[0]+=W[2];W[2]=0}
 return {scores,topics,clusters,examples,total,W,hasTopics,rejects,shownInQuiz}
}
function percentiles(values){
 const sorted=values.map((v,i)=>[v,i]).sort((a,b)=>a[0]-b[0]),r=[]
 for(let i=0,j;i<sorted.length;i=j){
  j=i+1;while(j<sorted.length&&sorted[j][0]===sorted[i][0])j++
  for(let k=i;k<j;k++)r[sorted[k][1]]=(i+j-1)/(2*(sorted.length-1))
 }
 return r
}
function model(p){
 const {examples,total,scores,topics,W,rejects}=p
 const semantic=total?percentiles(items.map(([id])=>sum(examples.map(([ex,w])=>sem(ex,id)*w))/total-(rejects.length?.2*sum(rejects.map(ex=>sem(ex,id)))/rejects.length:0))):[]
 const style=total?percentiles(items.map(([id])=>affinity(id,scores))):[]
 return items.map((item,i)=>{
  const topic=item[1].length?Math.max(...item[1].map(t=>topics[t]||0)):.35
  const parts=[semantic[i]??.5,style[i]??.5,topic,item[4]??.5]
  const value=sum(parts.map((x,j)=>x*W[j]))
  return {id:item[0],value,parts}
 })
}
function ranked(p){
 const skip=new Set([...p.shownInQuiz,...Object.keys(state.acts).filter(saved)])
 const candidates=model(p).filter(o=>!skip.has(o.id)&&!get(o.id)[8])
 const cold=!p.total&&!p.hasTopics
 for(const x of candidates)x.rank=x.value+Math.random()*(cold?.95:.06)-(state.acts[x.id]?.length?.15:0)-(seen.has(x.id)?.28:0)
 candidates.sort((a,b)=>b.rank-a.rank)
 // Space out topics in a rolling window, including discovery slots.
 const result=[],recent=new Map()
 const limit=2,windowSize=p.shownInQuiz.length&&Object.keys(state.acts).length<10?15:10
 const adjust=(id,delta)=>{
  for(const t of get(id)[1])recent.set(t,(recent.get(t)||0)+delta)
 }
 while(candidates.length){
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
 observer?.disconnect();$('nav').hidden=!state.ready
 document.querySelectorAll('nav button').forEach(b=>b.classList.toggle('on',b.id===section))
 scrollTo(0,0)
}
function enter(){
 screen('')
 main.innerHTML=`<section class="intro"><div class="tag">SIRIUS / 01 • 1 601 МЕМ</div><h1>Что тебя<br>смешит<span>?</span></h1>
 <p>Выбери любимые темы и сыграй 10 раундов. Узнаешь свой стиль юмора и получишь личную ленту.</p>
 <div class="samples">${[0,2,5].map(k=>`<img alt="" src="${thumb(shuffle(base.filter(x=>x[2]===k))[0][0])}">`).join('')}</div>
 <div class="buttons"><button id="start" class="primary">Начать тест →</button><button id="skip">Сразу в ленту</button></div>
 <label class="privacy"><input id="consent" type="checkbox" ${state.consent?'checked':''}> ${privacy}</label>
 <small>Профиль хранится в этом браузере. Участвовать можно без отправки данных. Встречаются английский текст и грубые шутки.</small></section>`
 function begin(skip){
  state.consent=$('#consent').checked;state.ready=skip;state.playing=false;save();log(skip?'skip':'start')
  if(skip)feed();else choose()
 }
 $('#start').onclick=()=>begin(false);$('#skip').onclick=()=>begin(true)
}
const emoji='🐈 🐕 🐾 📚 🏠 🍕 🎮 🤝 ⚽ 💤 🎬 🍥 💻 📱 💌 🌿 🚗 🎧 🔬 💬 📖 🎨 💸 🌐'.split(' ')
function choose(editing=false){
 screen('')
 const pick=new Set(state.topics)
 main.innerHTML=`<section><div class="tag">УРОВЕНЬ 1 / 2</div><h1>Твои темы</h1><p>Выбери минимум 3 темы. Можно отметить все и изменить выбор позже.</p><div class="topics">${Object.keys(data.topics).map((t,i)=>`<button data-t="${t}">${emoji[i]} ${t}</button>`).join('')}</div><div class="row sticky"><button id="later">Пропустить</button><button class="primary" id="go"></button></div></section>`
 const update=()=>{
  $('#go').disabled=pick.size<3;$('#go').textContent=(editing?'Сохранить · ':'К игре · ')+pick.size+(editing?'':' →')
  for(const b of document.querySelectorAll('[data-t]')){
   const on=pick.has(b.dataset.t);b.setAttribute('aria-pressed',on)
  }
 }
 for(const b of document.querySelectorAll('[data-t]'))b.onclick=()=>{const t=b.dataset.t;pick.has(t)?pick.delete(t):pick.add(t);update()}
 function start(ts){
  state.ready=false;state.playing=true;state.answers=[];state.topics=ts;state.pair=null;save()
  ts.forEach(t=>log('topic',t));quiz()
 }
 $('#go').onclick=()=>start([...pick]);$('#later').onclick=()=>start([]);update()
}


function quiz(){
 screen('')
 round=state.answers.length
 function finish(early){
  state.playing=false;state.ready=true;state.pair=null;save();log(early?'skip':'finish');showProfile()
 }
 if(round===10)return finish(false)
 const p=profile(),used=new Set(p.shownInQuiz),covered=new Set([...used].map(id=>get(id)[2]))
 const first=round<3
 if(!state.pair){
  const frequency=new Map()
  for(const id of used)for(const t of get(id)[1])frequency.set(t,(frequency.get(t)||0)+1)
  const pool=base.filter(([id])=>!used.has(id)).map(([id,tags,k])=>{
   const repeats=Math.max(0,...tags.map(t=>frequency.get(t)||0))
   const inTopic=tags.some(t=>state.topics.includes(t))
   const fit=p.total?affinity(id,p.scores)+sum(p.examples.map(([e,w])=>w*sem(id,e)))/p.total:0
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
  if(performance.now()-begin<250)return
  state.answers.push([...pair,b.dataset.a]);state.pair=null;save()
  log(b.dataset.a,...pair,round+1);quiz()
 }
 $('#end').onclick=()=>finish(true)
}
function zoom(id){
 dlg.onclose=null;dlg.innerHTML=`<button id="close">Закрыть ×</button><img id="big" src="${image(id)}" alt="Мем крупно">`
 $('#close').onclick=()=>dlg.close();dlg.showModal()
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
 return `<svg viewBox="0 0 360 222" aria-label="Карта юмора" role="img">${items.map((x,i)=>{const [a,b]=pos(x.slice(5,7));return `<circle cx="${a+2*Math.sin(i)}" cy="${b+2*Math.cos(i)}" r="1.8" fill="${colors[x[2]]}" opacity=".45"/>`}).join('')}<circle cx="${pos(coords)[0]}" cy="${pos(coords)[1]}" r="8" fill="#152336" stroke="white" stroke-width="3"/></svg>`
}
function showProfile(){
 screen('profile')
 const p=profile(),{scores,clusters,total,W}=p
 const order=clusters.map((v,i)=>i).sort((a,b)=>clusters[b]-clusters[a]),k=order[0]
 const ts=unique([...state.topics,...Object.keys(p.topics).sort((a,b)=>p.topics[b]-p.topics[a])]).slice(0,Math.max(5,state.topics.length))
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
 main.innerHTML=`<section class="hero"><div class="tag">МОЙ MEMDEX · ${p.examples.length} МЕМОВ В ПРОФИЛЕ</div><h1>${total?titles[k]:'Твой юмор'}</h1><p>${txt}</p>
 <div class="buttons">${ts.map(t=>`<span class="chip">${t}</span>`).join('')}</div>
 <button class="primary" id="back">В мою ленту →</button></section>
 ${total?`<div class="grid"><section><h3>Почерк юмора</h3><div id="radar">${radar(scores)}</div><small>Средние оценки признаков в выбранных мемах. Чем дальше от центра, тем сильнее выражен признак.</small></section>
 <section><h3>Что встречается чаще</h3>${top.map(([v,j])=>`<div class="trait"><b>${data.traits[j]}</b><strong>${pct(v)}</strong></div>`).join('')}<h3>Твоя подборка</h3><div class="examples">${examples.map(([id])=>`<button data-zoom="${id}"><img src="${thumb(id)}" alt="Открыть пример"></button>`).join('')}</div></section>
 <section><h3>Все 12 признаков</h3>${bars(scores)}</section><section><h3>Ты на карте юмора</h3>${map(p)}<small>Чёрная точка — центр твоих выборов. Остальные — мемы на двух осях PCA. Близость на плоскости приблизительна.</small></section></div>
 <section><h3>Состав твоего профиля</h3>${order.map(i=>`<div class="bar"><span>${groups[i]}</span><i><em style="background:${colors[i]};width:${pct(clusters[i]/total)}"></em></i><b>${pct(clusters[i]/total)}</b></div>`).join('')}<small>Учитываем силу взаимодействий. Это описание текущего выбора, а не психологический тест.</small></section>
 <section><h3>Сравни с другом</h3><p>Передай другу свой код. В нём только 12 округлённых оценок. Введи его код, чтобы наложить диаграммы.</p><input id="code" readonly value="${signature}" aria-label="Мой код"><div class="buttons"><input id="friend" maxlength="24" placeholder="Код друга"><button id="compare">Сравнить</button></div><div id="comparison"></div></section>`:''}
 <section><h3>Как строится лента</h3><p>${p.total||p.hasTopics?['Содержание','Юмор','Темы','Популярность'].map((s,j)=>s+' '+pct(W[j])).join(' · '):'Пока 95% случайности и 5% популярности.'}</p><small>Чередуем темы и оставляем около 15% мест для открытий. Для мемов без данных о реакциях используется нейтральный балл.</small>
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
 document.querySelectorAll('[data-zoom]').forEach(b=>b.onclick=()=>zoom(b.dataset.zoom))
 $('#back').onclick=()=>feed()
 $('#again').onclick=enter
 $('#edit').onclick=()=>{choose(true);$('#go').onclick=()=>{state.topics=[...document.querySelectorAll('[data-t][aria-pressed=true]')].map(b=>b.dataset.t);save();showProfile()};$('#later').textContent='Отмена';$('#later').onclick=showProfile}
 $('#change').onclick=()=>{state.consent=!state.consent;save();showProfile()}
 $('#erase').onclick=async()=>{
  if(confirm('Удалить события этого браузера, профиль и избранное?')&&await log('erase','','',0,'profile')){state=fresh();save();enter()}
 }
}


function act(action,id,slot){
 const list=state.acts[id] ||= []
 if(action==='remove')state.acts[id]=list.filter(x=>x!=='save')
 else if(!list.includes(action))list.push(action)
 save();log(action,id,'',slot,mode)
}
function toggle(id,slot){
 act(saved(id)?'remove':'save',id,slot)
 for(const b of document.querySelectorAll('[data-save="'+id+'"]')){
  b.setAttribute('aria-pressed',String(saved(id)))
  b.textContent=saved(id)?'♥ Сохранено':'♡ Сохранить'
 }
 if(mode==='saved'&&!saved(id)&&!dlg.open)feed('saved')
}
const heart=id=>`<button data-save="${id}" aria-pressed="${saved(id)}">${saved(id)?'♥ Сохранено':'♡ Сохранить'}</button>`
function showItem(id,slot){
 const topic=get(id)[1].join(' · ')
 act('open',id,slot)
 dlg.innerHTML=`<div class="line"><b>${topic||'Мем'}</b><button id="close">Закрыть ✕</button></div>
 <img id="big" src="${image(id)}" alt="Выбранный мем">
 <div class="buttons">${heart(id)}<a class="pill" href="${image(id)}" download="memdex-${id}.jpg">Скачать</a>
 <button id="related">По смыслу</button><button id="style">По юмору</button>
 ${navigator.clipboard?.write&&window.ClipboardItem?'<button id="copyImage">Копировать</button>':''}
 ${navigator.share?'<button id="send">Поделиться</button>':''}</div>
 <p id="message" hidden></p>
 <details><summary>Портрет мема</summary>${bars(data.rows[id])}</details>`
 $('#close').onclick=()=>dlg.close()
 dlg.querySelector('a').onclick=()=>act('download',id,slot)
 dlg.querySelector('[data-save]').onclick=()=>toggle(id,slot)
 $('#related').onclick=()=>{
  act('similar',id,slot);dlg.close();feed('similar',id)
 }
 $('#style').onclick=()=>{act('similar',id,slot);dlg.close();feed('similar',id,true)}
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
 dlg.onclose=()=>{if(mode==='saved'&&!saved(id))feed('saved')}
 dlg.showModal()
}
function more(){
 const end=Math.min(order.length,shown+18)
 while(shown<end){
  const id=order[shown++],slot=shown
  const tile=document.createElement('article')
  tile.className='tile'
  tile.innerHTML=`<button class="photo"><img loading="lazy" src="${thumb(id)}" width="${get(id)[7][0]}" height="${get(id)[7][1]}" alt="Открыть мем ${slot}"></button><div class="line"><small>${get(id)[1][0]||groups[get(id)[2]]}</small>${heart(id)}</div>`
  tile.querySelector('.photo').onclick=()=>showItem(id,slot)
  tile.querySelector('[data-save]').onclick=()=>toggle(id,slot)
  const img=tile.querySelector('img')
  img.dataset.id=id;img.dataset.slot=slot
  img.onload=()=>{if(img.isConnected)observer?.observe(img)}
  $('.feed').append(tile)
  if(img.complete&&img.naturalWidth)observer.observe(img)
 }
 $('#more').hidden=shown>=order.length
 $('#total').textContent=order.length?'Мемов в подборке — '+order.length.toLocaleString('ru'):'Здесь пока пусто'
}
function list(ids){
 observer?.disconnect()
 order=ids;shown=0
 $('.feed').replaceChildren()
 observer=new IntersectionObserver(entries=>{
  for(const e of entries){
   const img=e.target
   clearTimeout(img.trigger)
   if(e.intersectionRatio>=.5&&!seen.has(img.dataset.id)){
    img.trigger=setTimeout(()=>{
     if(!img.isConnected||document.hidden||dlg.open||seen.has(img.dataset.id))return
     const rect=img.getBoundingClientRect()
     if(Math.min(innerHeight,rect.bottom)-Math.max(0,rect.top)<rect.height*.5)return
     seen.add(img.dataset.id)
     log('view',img.dataset.id,'',Number(img.dataset.slot),mode)
    },1000)
   }
  }
 },{threshold:[0,.5]})
 more()
}

const normalize=s=>s.toLowerCase().replaceAll('ё','е').replace(/[^а-яa-z0-9]+/gu,' ').trim()
const aliases=[['кот','кош','котен','cat','kitty'],['пес','собак','щен','dog'],['учеб','учеба','школ','экзамен','студент','универ','school'],['работ','офис','work','job'],['спать','сон','sleep','устал'],['программ','код','python','code'],['игр','гейм','gaming','game'],['отношен','любов','влюбл','love'],['друг','друз','friend'],['денег','деньг','money']]
function search(query,personal,personalScores){
 const q=normalize(query)
 if(!q)return []
 const terms=q.split(' ').filter(t=>t.length>1).slice(0,10)
 if(!terms.length)terms.push(q)
 const variants=terms.map(t=>aliases.find(xs=>xs.some(x=>t.startsWith(x)&&!t.startsWith('котор')))||[t.length>5?t.slice(0,-1):t])
 const hits=[]
 for(const x of items){
  const words=x.words,exact=x.text.includes(' '+q+' ')
  const count=variants.filter(set=>set.some(key=>words.some(w=>key.length<3?w===key:w.startsWith(key)))).length
  if(count)hits.push({id:x[0],match:count/terms.length+(exact?.6:0)+(x[1].some(t=>normalize(t)===q)?.25:0),exact})
 }
 hits.sort((a,b)=>b.match-a.match)
 if(!hits.length)return []
 const seeds=hits.slice(0,6)
 const related=id=>sum(seeds.map(x=>sem(id,x.id)))/seeds.length
 for(const x of hits)x.rel=x.match+.25*related(x.id)
 hits.sort((a,b)=>b.rel-a.rel)
 const top=hits.slice(0,30)
 if(personal&&top.length>1){
  const tastes=top.map(o=>personalScores[get(o.id).index].value)
  const ranks=percentiles(tastes)
  top.forEach((o,i)=>o.rank=.8*(1-i/(top.length-1))+.2*ranks[i])
  top.sort((a,b)=>b.rank-a.rank)
 }
 return top.concat(hits.slice(30)).map(x=>x.id)
}
function feed(kind='feed',source=null,style=false){
 screen(kind==='saved'?'favs':'home');mode=kind
 const p=profile()
 main.innerHTML=`<div class="row"><h2>${kind==='saved'?'Избранное':kind==='similar'?style?'Похожий юмор':'Похожий смысл':'Для тебя'}</h2><button id="refresh">Обновить ↻</button></div>
 <div class="searchbox"><input class="search" type="search" placeholder="Коты, учёба, работа…" aria-label="Поиск по всем мемам" maxlength="120">
 <div class="row"><small id="total"></small><label><input type="checkbox" id="personal" checked> Под мой вкус</label></div>
 <small id="explain"></small></div><div class="feed"></div><button id="more">Показать ещё ↓</button>`
 $('#refresh').onclick=()=>feed(kind,source,style)
 $('#more').onclick=more
 const initial=kind==='feed'?ranked(p):kind==='saved'?items.map(x=>x[0]).filter(saved):items.filter(x=>x[0]!==source&&!x[8]).map(([id])=>[id,style?affinity(id,data.rows[source]):sem(source,id)]).sort((a,b)=>b[1]-a[1]).slice(0,60).map(x=>x[0])
 const toggle=$('#personal'),field=$('.search')
 let timerId,personalScores
 function update(){
  if(!field.isConnected)return
  const q=field.value.trim()
  mode=q?'search':kind
  toggle.parentElement.hidden=!q
  if(!q){list(initial);$('#explain').textContent=kind==='similar'?'Первые 60 совпадений':kind==='feed'?'Открывай и сохраняй мемы, затем обнови ленту.':'';return}
  const has=p.total||p.hasTopics
  if(!personalScores)personalScores=model(p)
  const result=search(q,toggle.checked&&has,personalScores)
  list(result)
  $('#explain').textContent=!result.length?'Попробуй другое слово.':!toggle.checked?'По тексту, темам и смысловой близости к совпадениям.':!has?'Пройди тест или сохрани мемы для персонализации.':'В первых 30 результатах учитывается твой профиль. Вес персонализации — 20%.'
 }
 field.oninput=()=>{clearTimeout(timerId);timerId=setTimeout(update,180)}
 toggle.onchange=update;update()
}
$('#home').onclick=()=>feed();$('#favs').onclick=()=>feed('saved');$('#profile').onclick=showProfile
async function init(){
 const load=async path=>{const r=await fetch(path,{cache:'no-store'});if(!r.ok)throw Error();return r}
 ;[data,matrix]=await Promise.all([load('/pilot/index').then(x=>x.json()),load('/matrix').then(async x=>new Uint8Array(await x.arrayBuffer()))])
 items=data.items
 if(matrix.length!==items.length**2)throw Error('matrix')
 byId=new Map(items.map((x,i)=>{
  x.index=i;x.text=' '+normalize(x[1].join(' ')+' '+x[3]+' '+groups[x[2]])+' ';x.words=x.text.trim().split(' ')
  return [x[0],x]
 }))
 base=items.filter(x=>!x[8]&&data.rows[x[0]].some(v=>v>=.5))
 if(state.ready)feed();else if(state.playing)quiz();else enter()
}
init().catch(e=>{console.error(e);main.textContent='Не удалось загрузить подборку. Обнови страницу.'})

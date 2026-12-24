'use strict'
const $ = s => document.querySelector(s)
const main = $('main'), dlg = $('dialog')
const key = 'memdex-pilot-1'
const token = n => Array.from(crypto.getRandomValues(new Uint8Array(n)), x=>x.toString(16).padStart(2,'0')).join('')
const fresh = () => ({visitor:token(16), consent:false, topics:[], answers:[], acts:{}, ready:false})
let state = JSON.parse(localStorage.getItem(key) || 'null') || fresh()
let data, items, base, byId, pair, round, queue=Promise.resolve(), timer
let mode='feed', order=[], shown=0, seen=new Set(), observer
const save = () => localStorage.setItem(key,JSON.stringify(state))
const image = id => id.startsWith('x') ? '/pilot/image/'+id : '/image/'+id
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
function enter(){
 observer?.disconnect()
 $('#profile').hidden=true
 main.innerHTML=`<section class="panel"><div class="tag">Memdex • Тест рекомендаций</div><h1>Что тебя смешит?</h1>
 <p>Выбери несколько тем и сравни 10 пар мемов. В конце увидишь свой портрет юмора и ленту из ${items.length.toLocaleString('ru')} мемов.</p>
 <p>В подборке есть английский текст и грубые шутки. Новые изображения прошли автоматическую фильтрацию, возможны ошибки.</p>
 <div class="notice"><label><input id="consent" type="checkbox" ${state.consent?'checked':''}> ${privacy}</label></div>
 <div class="buttons"><button class="primary" id="start">Выбрать темы →</button><button id="skip">Сразу в ленту</button></div>
 <p style="margin:14px 0 0"><small>Можно играть без отправки данных. Профиль хранится в этом браузере.</small></p></section>`
 function begin(skip){
  state.consent=$('#consent').checked
  state.topics=[];state.answers=[];state.ready=skip
  save();log(skip?'skip':'start')
  if(skip)feed();else choose()
 }
 $('#start').onclick=()=>begin(false)
 $('#skip').onclick=()=>begin(true)
}
function choose(){
 main.innerHTML=`<section class="panel"><div class="tag">01 / 02 · Интересы</div><h1>Выбери 3–5 тем</h1>
 <div class="topics">${Object.entries(data.topics).map(([k,v])=>`<button data-t="${k}" aria-pressed="${state.topics.includes(k)}">${v}</button>`).join('')}</div>
 <div class="line"><button id="later">Пропустить темы</button><button class="primary" id="go">Дальше</button></div></section>`
 const go=$('#go')
 function update(){
  go.disabled=state.topics.length<3
  go.textContent='Дальше · '+state.topics.length+' / 5'
  for(const b of document.querySelectorAll('[data-t]')){
   const on=state.topics.includes(b.dataset.t)
   b.setAttribute('aria-pressed',String(on));b.disabled=!on&&state.topics.length>=5
  }
 }
 for(const b of document.querySelectorAll('[data-t]'))b.onclick=()=>{
  const t=b.dataset.t
  state.topics=state.topics.includes(t)?state.topics.filter(x=>x!==t):state.topics.concat(t)
  update()
 }
 update()
 $('#later').onclick=()=>{state.topics=[];quiz()}
 go.onclick=()=>{state.topics.forEach(t=>log('topic',t));quiz()}
}
const actionWeights={open:.25,similar:1,copy:2,download:3,share:4,save:5}
function profile(){
 const signals=new Map(),counts={},topics={}
 let experience=0
 for(const [id,actions] of Object.entries(state.acts)){
  if(!byId.has(id))continue
  const w=Math.max(0,...actions.map(x=>actionWeights[x]||0))
  if(!w)continue
  experience+=w/5
  signals.set(id,w)
  const t=byId.get(id)[1]
  if(t)counts[t]=(counts[t]||0)+w
 }
 const blend=experience/(experience+10)
 for(const t in data.topics){
  const selected=state.topics.length?Number(state.topics.includes(t)):.5
  topics[t]=(1-blend)*selected+blend*(counts[t]||0)/Math.max(1,...Object.values(counts))
 }
 for(const [a,b,choice] of state.answers){
  for(const [id,side] of [[a,'left'],[b,'right']]){
   const w=choice==='both'?2:choice===side?3:0
   if(w)signals.set(id,Math.max(signals.get(id)||0,w))
  }
 }
 const scores=data.traits.map((_,i)=>{
  let sum=0,total=0
  for(const [id,w] of signals){
   const v=data.rows[id]?.[i]
   if(v!=null){sum+=w*v;total+=w}
  }
  return total?sum/total:null
 })
 const H=scores.some(x=>x!=null)?(state.answers.length ? 0.15 :0)+(state.answers.length ? 0.30 :.45)*blend:0
 const T=state.topics.length ? 0.10 +.15*blend:Object.keys(counts).length ? 0.25 *blend:0
 // Preserve the relative weight of the available personal signals.
 const total=H+T
 return {scores,topics,H:total?H/total:0,T:total?T/total:0}
}
function affinity(id,scores){
 const row=data.rows[id]
 if(!row)return .5
 let sum=0,n=0
 scores.forEach((x,i)=>{if(x!=null&&row[i]!=null){sum+=Math.abs(row[i]-x);n++}})
 return n?1-sum/n:.5
}
function quiz(){
 save();scrollTo(0,0)
 round=state.answers.length
 if(round===10){
  state.ready=true;save();log('finish');return showProfile()
 }
 const used=new Set(state.answers.flatMap(([a,b])=>[a,b]))
 const left=base.filter(([id])=>!used.has(id)&&data.rows[id].slice(0,6).some(v=>v>=.25))
 const clusters=new Set(base.filter(([id])=>used.has(id)).map(x=>x[2]))
 const {scores}=profile()
 const first=round<4
 const pool=shuffle(left).map(x=>[x,(state.topics.includes(x[1]) ? 0.45 :0)+
   (first&&!clusters.has(x[2])?3:0)+(first?0:affinity(x[0],scores))+Math.random()*.42])
 pool.sort((a,b)=>b[1]-a[1])
 const a=pool[0][0]
 const options=pool.slice(1).filter(([x])=>x[2]!==a[2])
 const rate=([x,s])=>s+(first&&!clusters.has(x[2])?2:0)+(x[1]===a[1]&&round<8 ? 0.85 :0)
 options.sort((x,y)=>rate(y)-rate(x))
 pair=shuffle([a[0],options[0][0][0]])
 main.innerHTML=`<div class="line"><div class="tag">02 / 02 · Пара ${round+1} из 10</div><button id="end">Закончить</button></div>
 <progress value="${round+1}" max="10"></progress><h2>Какой мем нравится больше?</h2>
 <div class="pair">${pair.map((id,i)=>`<button class="choice" data-a="${i?'right':'left'}"><img src="${image(id)}" alt="Мем ${i+1}"><span>${i?'Правый →':'← Левый'}</span></button>`).join('')}</div>
 <div class="buttons" style="justify-content:center;margin-bottom:16px"><button id="zoomL">Увеличить левый</button><button id="zoomR">Увеличить правый</button></div>
 <div class="buttons" style="justify-content:center"><button data-a="both">Оба нравятся</button><button data-a="neither">Ни один</button></div>`
 for(const [i,selector] of ['#zoomL','#zoomR'].entries())$(selector).onclick=()=>{
  dlg.onclose=null
  dlg.innerHTML=`<button id="close">Закрыть ✕</button><img src="${image(pair[i])}" alt="Мем ${i+1}">`
  $('#close').onclick=()=>dlg.close()
  dlg.showModal()
 }
 log('pair',...pair,round+1)
 for(const b of document.querySelectorAll('[data-a]'))b.onclick=()=>{
  log(b.dataset.a,...pair,round+1)
  state.answers.push([...pair,b.dataset.a]);quiz()
 }
 $('#end').onclick=()=>{state.ready=true;save();log('skip');showProfile()}
}
function bars(scores){
 return scores.map((v,i)=>`<div class="bar"><span>${data.traits[i]}</span><i><em style="width:${100*(v||0)}%"></em></i><b>${v==null?'?':Math.round(v*100)+'%'}</b></div>`).join('')
}
function showProfile(){
 observer?.disconnect()
 scrollTo(0,0)
 const {scores,H,T}=profile()
 const top=scores.slice(0,6).map((v,i)=>[v,i]).filter(([v])=>v!=null).sort((a,b)=>b[0]-a[0])[0]
 const titles=['Любитель абсурда','Знаток иронии','Ценитель постиронии','Мастер самоиронии','Знаток жизненных ситуаций','Любитель острых шуток']
 main.innerHTML=`<section class="panel"><div class="tag">Твой портрет · ${state.answers.length} пар</div>
 <h1>${top&&top[0]>0?titles[top[1]]:'Твой юмор'}</h1>
 <p>${state.topics.map(t=>data.topics[t]).join(' · ')}</p>
 <button class="primary" id="back">В мою ленту →</button>
 <div class="notice"><b>Веса рекомендаций</b><br>${H+T ? `Юмор ${Math.round(100*H)}% · Темы ${100-Math.round(100*H)}%` : 'Пока нет предпочтений. Лента перемешана случайно.'}</div>
 ${top?bars(scores):'<p>Для портрета нужны понравившиеся мемы с разметкой юмора.</p>'}
 <p><small>Проценты показывают выраженность признаков в выбранных мемах. У 256 мемов есть разметка юмора, у остальных этот сигнал нейтральный. Примерно 15% мест в ленте отданы случайным находкам.</small></p>
 <div class="buttons"><button id="again">Пройти заново</button><button id="favs">Избранное</button></div>
 <details><summary>Данные · ${state.consent?'сбор включён':'сбор выключен'}</summary>
 <p>${privacy}</p><div class="buttons"><button id="change">${state.consent?'Отключить':'Включить'}</button><button id="erase">Удалить мои данные</button></div></details></section>`
 $('#profile').hidden=true
 $('#back').onclick=()=>feed()
 $('#favs').onclick=()=>feed('saved')
 $('#again').onclick=enter
 $('#change').onclick=()=>{state.consent=!state.consent;save();showProfile()}
 $('#erase').onclick=async()=>{
  if(!confirm('Удалить профиль, избранное и отправленные события этого браузера?'))return
  $('#erase').disabled=true
  if(await log('erase','','',0,'profile')){
   state=fresh();save();enter()
  }else $('#erase').disabled=false
 }
}
function ranked(){
 const {scores,topics,H,T}=profile()
 const excluded=new Set(state.answers.flatMap(([a,b])=>[a,b]))
 const sorted=base.map(([id])=>[id,affinity(id,scores)]).sort((a,b)=>a[1]-b[1])
 const ranks=new Map()
 for(let i=0,j;i<sorted.length;i=j){
  j=i+1
  while(j<sorted.length&&sorted[j][1]===sorted[i][1])j++
  for(let k=i;k<j;k++)ranks.set(sorted[k][0],(i+j-1)/(2*(sorted.length-1)))
 }
 const pools=[[],[]]
 for(const [id,t] of items){
  if(excluded.has(id)||saved(id))continue
  const score=T*(topics[t] ?? 0.5 )+H*(ranks.get(id) ?? 0.5 )
  pools[Number(id.startsWith('x'))].push([id,score+Math.random()*.035-(state.acts[id]?.length ? 0.2 :0)])
 }
 // Interleave the annotated collection and new arrivals to prevent sparse tags
 // or a large batch of equal initial scores from hiding either catalogue.
 for(const pool of pools)pool.sort((a,b)=>a[1]-b[1])
 const result=[]
 while(pools[0].length+pools[1].length){
  const k=result.length%3===0?0:1
  const pool=pools[k].length?pools[k]:pools[1-k]
  if(result.length%20===3||result.length%20===10||result.length%20===17){
   const j=Math.floor(Math.random()*pool.length)
   ;[pool[j],pool[pool.length-1]]=[pool[pool.length-1],pool[j]]
  }
  result.push(pool.pop()[0])
 }
 return result
}
function saved(id){return !!state.acts[id]?.includes('save')}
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
 const [,topic,cluster]=byId.get(id)
 act('open',id,slot)
 dlg.innerHTML=`<div class="line"><b>${data.topics[topic]||'Новые мемы'}</b><button id="close">Закрыть ✕</button></div>
 <img id="big" src="${image(id)}" alt="Выбранный мем">
 <div class="buttons">${heart(id)}<a class="pill" href="${image(id)}" download="memdex-${id}.jpg">Скачать</a>
 ${topic?'<button id="related">Похожие</button>':''}
 ${navigator.clipboard?.write&&window.ClipboardItem?'<button id="copyImage">Копировать</button>':''}
 ${navigator.share?'<button id="send">Поделиться</button>':''}</div>
 <p id="message" hidden></p>
 ${cluster>=0?'<details><summary>Портрет мема</summary>'+bars(data.rows[id])+'</details>':'<p><small>Случайная выборка из 100k · без разметки юмора</small></p>'}`
 $('#close').onclick=()=>dlg.close()
 dlg.querySelector('a').onclick=()=>act('download',id,slot)
 dlg.querySelector('[data-save]').onclick=()=>toggle(id,slot)
 if(topic)$('#related').onclick=()=>{
  act('similar',id,slot);dlg.close();feed('similar',id)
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
 dlg.onclose=()=>{if(mode==='saved'&&!saved(id))feed('saved')}
 dlg.showModal()
}
function more(){
 const end=Math.min(order.length,shown+18)
 while(shown<end){
  const id=order[shown++],slot=shown
  const tile=document.createElement('article')
  tile.className='tile'
  tile.innerHTML=`<button class="photo"><img loading="lazy" src="${image(id)}" alt="Открыть мем ${slot}"></button><div class="line"><small>${data.topics[byId.get(id)[1]]||'100k'}</small>${heart(id)}</div>`
  tile.querySelector('.photo').onclick=()=>showItem(id,slot)
  tile.querySelector('[data-save]').onclick=()=>toggle(id,slot)
  const img=tile.querySelector('img')
  img.dataset.id=id;img.dataset.slot=slot
  img.onload=()=>{if(img.isConnected)observer?.observe(img)}
  $('.feed').append(tile)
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
function feed(kind='feed',source=null){
 scrollTo(0,0);mode=kind;$('#profile').hidden=false
 main.innerHTML=`<div class="line"><h2>${({feed:'Моя лента',new:'Из 100k',similar:'Похожие по теме',saved:'Избранное'})[kind]}</h2>
 <div class="buttons"><button id="home">Обновить ленту</button><button id="new">Из 100k</button><button id="saved">Избранное</button></div></div>
 <small id="total"></small>
 <input class="search" type="search" placeholder="Поиск по тексту мемов и темам" aria-label="Поиск">
 <div class="feed"></div><button id="more">Показать ещё</button>`
 $('#home').onclick=()=>feed()
 $('#saved').onclick=()=>feed('saved')
 $('#new').onclick=()=>feed('new')
 $('#more').onclick=more
 const initial=kind==='feed'?ranked():shuffle(items.filter(([id,t])=>kind==='saved'?saved(id):kind==='similar'?t===byId.get(source)[1]&&id!==source:id.startsWith('x')).map(x=>x[0]))
 list(initial)
 $('.search').oninput=e=>{
  const query=e.target.value.toLowerCase().trim()
  mode=query?'search':kind
  list(query?items.filter(([,t,,text])=>(text+' '+(data.topics[t]||'')).toLowerCase().includes(query)).map(x=>x[0]):initial)
 }
}
$('#profile').onclick=()=>showProfile()
async function init(){
 const fetchData=async path=>{const r=await fetch('/pilot/'+path,{cache:'no-store'});if(!r.ok)throw Error();return r.json()}
 data=await fetchData('index')
 items=data.items;base=items.filter(x=>x[2]>=0);byId=new Map(items.map(x=>[x[0],x]))
 if(state.ready)feed();else enter()
}
init().catch(()=>main.textContent='Не удалось загрузить подборку. Обновите страницу.')

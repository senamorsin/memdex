const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert')
const src=fs.readFileSync('web/sirius2/main.js','utf8')
const api=vm.runInNewContext(src.slice(0,src.indexOf("$('#home').onclick="))+`
data=idx;matrix=bin
`+src.slice(src.lastIndexOf(' items=data.items'),src.lastIndexOf(' if(state.ready)'))+`
;({items,model,profile,search,ranked,get,setup:(topics,answers)=>{state={...fresh(),topics,answers}},seed:n=>{Math.random=()=>((n=Math.imul(1664525,n)+1013904223>>>0)/4294967296)}})`,{
 idx:JSON.parse(fs.readFileSync('run/sirius2/index.json')),bin:fs.readFileSync('run/sirius2/sim.bin'),document:{querySelector:()=>({})},localStorage:{getItem:()=>null},crypto:require('node:crypto').webcrypto})
const {get,setup,model,profile,ranked,search,items}=api
const input=JSON.parse(fs.readFileSync(0,'utf8'))
const mean=a=>a.length?a.reduce((x,y)=>x+y,0)/a.length:null
const result={pairs:[],feed:[],search:[],positions:[],profiles:0,complete:0}
const grouped=new Map()
for(const sess of input.sessions){
 const {topics,answers,visitor}=sess
 if(!answers.length)continue
 const prev=[]
 for(const [a,b,c] of answers){
  if(prev.length&&['left','right'].includes(c)){
   setup(topics,prev)
   const p=profile(),m=model(p)
   const [win,lose]=c==='left'?[a,b]:[b,a]
   const accuracy=f=>(Math.sign(f(win)-f(lose))+1)/2
   result.pairs.push({personal:accuracy(id=>m[get(id).index].value),popular:accuracy(id=>get(id)[4]??.5),random:.5})
  }
  prev.push([a,b,c])
 }
 if(sess.complete && answers.length===10)grouped.set(visitor,sess)
}
for(const sess of grouped.values()){
 const {topics,answers,actions}=sess
 result.profiles++;if(sess.complete)result.complete++
 setup(topics,answers)
 const p=profile(),modelScores=model(p)
 const matches=(id,q)=>get(id)[1].some(t=>t!==q&&topics.includes(t))
 const metrics=(ids,q)=>({
  interest:mean(ids.map(id=>+matches(id,q))),
  topic:mean(ids.map(id=>+get(id)[1].includes(q))),
  clusters:new Set(ids.map(id=>get(id)[2])).size,
  diversity:new Set(ids.flatMap(id=>get(id)[1])).size,
  tagged:mean(ids.map(id=>+(get(id)[1].length>0)))
 })
 const qset=input.queries
 for(const q of qset){
  const a=search(q,false,modelScores),b=search(q,true,modelScores)
  assert.deepEqual([...a.slice(0,30)].sort(),[...b.slice(0,30)].sort())
  assert.deepEqual(a.slice(30),b.slice(30))
  if(a.length<10)continue
  const at=k=>({base:metrics(a.slice(0,k),q),personal:metrics(b.slice(0,k),q),overlap:a.slice(0,k).filter(id=>b.slice(0,k).includes(id)).length/k})
  result.search.push({q,k5:at(5),k10:at(10),change:+(a[0]!==b[0]),size:a.length})
 }
 const cold={...p,examples:[],total:0,W:[0,0,0,.05],topics:{},hasTopics:false,rejects:[]}
 const saved=actions.filter(x=>x[0]==='save').map(x=>x[1])
 const series=[]
 const pop=items.filter(x=>!p.shownInQuiz.includes(x[0])&&!x[8]).sort((a,b)=>(b[4]??.5)-(a[4]??.5)).map(x=>x[0])
 for(let i=1;i<=30;i++){
  api.seed(i);const a=ranked(cold)
  api.seed(i);const b=ranked(p)
  assert(a.length===b.length&&b.every(id=>!p.shownInQuiz.includes(id)))
  series.push({pop:metrics(pop.slice(0,10)),pop30:metrics(pop.slice(0,30)),base:metrics(a.slice(0,10)),personal:metrics(b.slice(0,10)),base30:metrics(a.slice(0,30)),personal30:metrics(b.slice(0,30))})
  for(const id of new Set(saved))if(a.includes(id)&&b.includes(id))result.positions.push([a.indexOf(id)+1,b.indexOf(id)+1])
 }
 result.feed.push(series)
}
console.log(JSON.stringify(result))

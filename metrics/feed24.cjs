const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict')
const src=fs.readFileSync('web/final/main.js','utf8')
const profiles=JSON.parse(fs.readFileSync(0,'utf8'))
const idx=JSON.parse(fs.readFileSync('run/'+(process.env.MEMDEX_SNAPSHOT||'family')+'/index.json','utf8'))
const api=vm.runInNewContext(src.slice(0,src.indexOf("window.addEventListener('unhandledrejection'"))+`
data=idx
items=data.items
byId=new Map(items.map((x,i)=>{x.index=i;return [x[0],x]}))
;({ranked,profile,model,get,seen,rows,ensure,score,
setup:s=>{state=s},seed:n=>{Math.random=()=>((n=Math.imul(1664525,n)+1013904223>>>0)/4294967296)},
cache:values=>{model=()=>values},mock:f=>{api=f}})
`,{idx,document:{querySelector:()=>({})},localStorage:{getItem:()=>null},crypto:require('node:crypto').webcrypto})
async function run(){
 const first=idx.items[0][0],second=idx.items[1][0]
 for(let i=0;i<241;i++)api.rows.set(idx.items[i][0],true)
 api.mock(async()=>({arrayBuffer:()=>new ArrayBuffer(idx.items.length)}))
 await api.ensure([first,idx.items[245][0]])
 assert(api.rows.has(first)&&api.rows.has(idx.items[245][0]))
 api.setup({topics:[],answers:[[first,second,'right']],acts:{[first]:['save']}})
 assert.equal(api.profile().rejects.length,0)
 api.mock(async()=>({json:()=>({})}))

 const totals={},topics=Object.keys(idx.topics),byTopic={},positions={both:0,cold:0,personal:0,denom:0,rankCold:0,rankPersonal:0}
 for(const t of topics)byTopic[t]={chosen:0,cold:0,personal:0,coldSelected:0,personalSelected:0}
 function add(key,value){
  const pair=totals[key]??=[0,0]
  pair[0]+=value;pair[1]++
 }
 function measure(arm,list,state){
  for(const k of [10,20,30]){
   const top=list.slice(0,k).map(api.get)
   const prefix=arm+'_'+k+'_'
   add(prefix+'interest',top.filter(x=>x[1].some(t=>state.topics.includes(t))).length/k)
   add(prefix+'clusters',new Set(top.map(x=>x[2])).size)
   add(prefix+'diversity',new Set(top.flatMap(x=>x[1])).size)
   add(prefix+'tagged',top.filter(x=>x[1].length).length/k)
   if(k===20&&arm!=='pop')for(const t of topics){
    const hits=top.filter(x=>x[1].includes(t)).length/k
    byTopic[t][arm]+=hits
    if(state.topics.includes(t))byTopic[t][arm+'Selected']+=hits
   }
  }
 }
 const seeds=30
 for(const {state,rows,saved=[]} of profiles){
  api.rows.clear()
  for(const [k,v] of Object.entries(rows))api.rows.set(k,Buffer.from(v,'base64'))
  for(const t of topics)if(state.topics.includes(t))byTopic[t].chosen++
  const quiz=state.answers.flatMap(([a,b])=>[a,b])
  const excluded=new Set(quiz)
  measure('pop',idx.items.filter(x=>!x[8]&&!excluded.has(x[0])).sort((x,y)=>y[4]-x[4]).map(x=>x[0]),state)
  const cold=[]
  for(const arm of ['cold','personal']){
   api.setup(arm==='personal'?state:{answers:[],topics:[],acts:{}})
   const p=api.profile()
   p.shownInQuiz=quiz
   // Cache only deterministic model outputs, keeping production sampling and quotas.
   const calc=api.model(p)
   assert(calc.every(x=>Number.isFinite(x.value)))
   api.cache(calc)
   for(let seed=1;seed<=seeds;seed++){
    api.seed(seed)
    const list=api.ranked(p)
    assert.equal(new Set(list).size,240)
    assert(list.every(k=>!api.get(k)[8]&&!excluded.has(k)))
    measure(arm,list,state)
    if(arm==='cold')cold[seed]=list
    else for(const id of saved){
     const a=cold[seed].indexOf(id)+1,b=list.indexOf(id)+1
     positions.denom++;positions.cold+=Number(a>0);positions.personal+=Number(b>0)
     if(a&&b){positions.both++;positions.rankCold+=a;positions.rankPersonal+=b}
    }
   }
  }
 }
 for(const v of Object.values(byTopic))for(const arm of ['cold','personal']){
  v[arm]/=profiles.length*seeds
  v[arm+'Selected']=v.chosen?v[arm+'Selected']/(v.chosen*seeds):null
 }
 console.log(JSON.stringify({seeds,positions,byTopic,means:Object.fromEntries(Object.entries(totals).map(([k,[v,n]])=>[k,v/n]))}))
}
run().catch(e=>{console.error(e);process.exitCode=1})

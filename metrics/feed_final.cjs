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
mock:f=>{api=f}})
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
 const result=[]
 for(const {state,rows} of profiles){
  api.rows.clear()
  for(const [k,v] of Object.entries(rows))api.rows.set(k,Buffer.from(v,'base64'))
  for(const personal of [false,true]){
   api.setup(personal?state:{answers:[],topics:[],acts:{}})
   const p=api.profile()
   assert(api.model(p).every(x=>Number.isFinite(x.value)))
   // Match exclusions for the two arms.
   p.shownInQuiz=state.answers.flatMap(([a,b])=>[a,b])
   const runs=[]
   for(let seed=1;seed<=10;seed++){
    api.seed(seed)
    const list=await api.score(p,true)
    assert.equal(new Set(list).size,240)
    assert(list.every(k=>!api.get(k)[8]&&!p.shownInQuiz.includes(k)))
    const top=list.slice(0,20).map(api.get)
    runs.push([top.filter(x=>x[1].some(t=>state.topics.includes(t))).length/20,new Set(top.map(x=>x[2])).size])
   }
   result.push({personal,runs})
  }
 }
 const summary={}
 for(const arm of [false,true]){
  const runs=result.filter(x=>x.personal===arm).flatMap(x=>x.runs)
  summary[arm?'personal':'cold']=[0,1].map(i=>runs.reduce((a,x)=>a+x[i],0)/runs.length)
 }
 console.log(JSON.stringify(summary))
}
run().catch(e=>{console.error(e);process.exitCode=1})

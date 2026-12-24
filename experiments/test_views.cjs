const fs=require('fs'),vm=require('vm'),assert=require('assert/strict')
const code=fs.readFileSync('web/final/main.js','utf8').split("window.addEventListener('unhandledrejection'")[0]
const db=new Map()
const context={clearTimeout,URLSearchParams,assert,console,crypto:require('crypto').webcrypto,document:{querySelector:()=>({})},localStorage:{getItem:k=>db.get(k),setItem:(k,v)=>db.set(k,v)}}
const start="items=Array.from({length:301},(_,i)=>['id'+i]);byId=new Map(items.map(x=>[x[0],x]));"
vm.runInNewContext(code+start+"items.slice(0,300).forEach(([id])=>rememberView(id));rememberView('id0');rememberView('id300')",{...context})
vm.runInNewContext(code+start+`
restoreViews(readGuestViews());assert.equal(seen.size,300);assert.equal(viewPenalty('id1'),0);assert.equal(viewPenalty('id0'),.28)
restoreViews(['id0']);json=async()=>({indices:items.map((_,i)=>i),version:snapshot})
search('кот',true,{},'auto','').then(r=>{assert(r.ids.indexOf('id0')>0);assert.equal(r.ids[30],'id30');console.log('PASS guest reload + search')})
`,{...context})

"""Run from project root with python -m metrics.audit_final. Read-only pilot replay."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import base64,csv,hashlib,json,sqlite3,subprocess
from contextlib import closing
from pathlib import Path
import numpy as np
os.environ.setdefault('MEMDEX_SNAPSHOT','family')
from src.snapshot import CATALOG
from src.final_search import Search,combine


raw=(CATALOG/'index.json').read_bytes()
version=hashlib.sha256(raw).hexdigest()[:16]
catalog=json.loads(raw)
manifest=json.loads((CATALOG/'manifest.json').read_bytes())
lookup={v[0]:k for k,v in manifest.items()}
with open('../Humor2048/research/map.csv',encoding='utf-8-sig') as f:
    ids={'x'+str(i):lookup.get(r['sha256']) for i,r in enumerate(csv.DictReader(f))}
with closing(sqlite3.connect('file:run/sirius2/interactions.sqlite3?mode=ro',uri=True)) as db:
    events=db.execute('select visitor,action,item,other,origin from events order by rowid').fetchall()
sessions=[]
for u in dict.fromkeys(e[0] for e in events):
    s=None
    for v,a,i,j,o in events:
        if v!=u:continue
        if a in ('start','skip'):
            s=dict(topics=[],answers=[],shown=set(),saved=set(),visitor=u,done=False)
            sessions.append(s)
        if not s:continue
        if a=='topic' and i in catalog['topics']:s['topics'].append(i)
        if a in ('both','neither','left','right') and ids.get(i) and ids.get(j):
            s['answers'].append([ids[i],ids[j],a])
        if a=='finish':s['done']=True
        if s['done'] and o=='feed' and ids.get(i):
            if a=='view':s['shown'].add(ids[i])
            if a=='save':s['saved'].add(ids[i])
sessions=[s for s in sessions if s['done'] and len(s['answers'])==10]
assert sessions
# Import the production row builder with an isolated account store.
import tempfile
tmp=tempfile.TemporaryDirectory()
os.environ['MEMDEX_ACCOUNTS_DB']=str(Path(tmp.name)/'test.sqlite3')
from src.final_app import row
engine=Search(catalog,version,row)
idx=engine.where
pop=np.array([x[4] for x in engine.items])
mean=lambda xs:float(np.mean(xs))
def auc(scores,pos,neg):
    d=scores[pos,None]-scores[neg]
    return mean((d>0)+.5*(d==0))
def relevance(xs,target):
    return mean([bool(set(engine.items[i][1]) & target) for i in xs[:10]])
pairs=[]
feed=[]
queries=[]
profiles=[]
for s in sessions:
    state=dict(topics=s['topics'],answers=[],acts={})
    for a,b,c in s['answers']:
        if state['answers'] and c in ('left','right'):
            win,lose=(idx[a],idx[b]) if c=='left' else (idx[b],idx[a])
            scores=engine.taste(state,{})
            pairs.append([auc(x,[win],[lose]) for x in (pop,scores if scores is not None else pop)])
        state['answers'].append([a,b,c])
    taste=engine.taste(state,{})
    quiz={k for a,b,_ in state['answers'] for k in (a,b)}
    pool={k for k in s['shown']-quiz if engine.eligible[idx[k]]}
    pos=[idx[k] for k in pool & s['saved']]
    neg=[idx[k] for k in pool - s['saved']]
    if pos and neg:
        feed.append([len(pos),len(neg),auc(pop,pos,neg),auc(taste,pos,neg)])
    profiles.append(dict(state=state,rows={k:base64.b64encode(row(idx[k])).decode() for k in quiz}))
    for q in catalog['topics']:
        base=engine.retrieve(q,'auto','')
        ranked=combine(base,taste)
        assert set(base[:30])==set(ranked[:30]) and np.array_equal(base[30:],ranked[30:])
        if len(base)<10:continue
        other=set(state['topics'])-{q}
        queries.append([q,*[relevance(xs,t) for t in ({q},other) for xs in (base,ranked)],
                        len(set(base[:10]) & set(ranked[:10]))/10,int(base[0]!=ranked[0])])
    print('Completed profile',len(profiles),flush=True)
js=json.loads(subprocess.check_output(['node','metrics/feed_final.cjs'],input=json.dumps(profiles).encode()))
summary=dict(snapshot=version,events=len(events),visitors=len({s['visitor'] for s in sessions}),
    sessions=len(sessions),pairs=len(pairs),pair_pop_personal=np.mean(pairs,axis=0).tolist(),
    groups=len(feed),saved_other=np.sum(np.array(feed)[:,:2],axis=0).tolist(),
    auc_pop_personal=np.mean(np.array(feed)[:,2:],axis=0).tolist(),
    cases=len(queries),search=np.mean([r[1:] for r in queries],axis=0).tolist(),feed=js)
out=Path('metrics')
with (out/'audit_queries.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f)
    w.writerow(['query','query_base','query_personal','interest_base','interest_personal','overlap10','leader_changed'])
    for q in catalog['topics']:
        rows=[r[1:] for r in queries if r[0]==q]
        if rows:w.writerow([q,*np.mean(rows,axis=0)])
text=json.dumps(summary,indent=2)
(out/'audit_final.json').write_text(text,encoding='utf8')
print(text)

"""Run from project root with python -m metrics.audit24. Read-only pilot replay."""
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
from src.similarity_rows import build_rows
row=build_rows(np.load(CATALOG/'desc.npy',mmap_mode='r'))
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
per_topic={t:dict(cards=sum(t in x[1] for x in engine.items),eligible=sum(t in x[1] and not x[8] for x in engine.items),shown=0,saved=0,auc=[],pairs=[]) for t in catalog['topics']}

for s in sessions:
    state=dict(topics=s['topics'],answers=[],acts={})
    for a,b,c in s['answers']:
        if state['answers'] and c in ('left','right'):
            win,lose=(idx[a],idx[b]) if c=='left' else (idx[b],idx[a])
            scores=engine.taste(state,{})
            pairs.append([auc(x,[win],[lose]) for x in (pop,scores if scores is not None else pop)])
            for t in set(engine.items[win][1]+engine.items[lose][1]) & per_topic.keys():
                per_topic[t]['pairs'].append(pairs[-1])
        state['answers'].append([a,b,c])
    taste=engine.taste(state,{})
    quiz={k for a,b,_ in state['answers'] for k in (a,b)}
    pool={k for k in s['shown']-quiz if engine.eligible[idx[k]]}
    pos=[idx[k] for k in pool & s['saved']]
    neg=[idx[k] for k in pool - s['saved']]
    if pos and neg:
        feed.append([len(pos),len(neg),auc(pop,pos,neg),auc(taste,pos,neg)])
    for t,stats in per_topic.items():
        p=[i for i in pos if t in engine.items[i][1]]
        n=[i for i in neg if t in engine.items[i][1]]
        stats['shown']+=len(p)+len(n)
        stats['saved']+=len(p)
        if p and n:stats['auc'].append([auc(x,p,n) for x in (pop,taste)])
    profiles.append(dict(state=state,saved=[engine.items[i][0] for i in pos],rows={k:base64.b64encode(row(idx[k])).decode() for k in quiz}))
    for q in catalog['topics']:
        base=engine.retrieve(q,'auto','')
        ranked=combine(base,taste)
        assert set(base[:30])==set(ranked[:30]) and np.array_equal(base[30:],ranked[30:])
        if len(base)<10:continue
        other=set(state['topics'])-{q}
        rec=dict(size=len(base),leader_changed=int(base[0]!=ranked[0]))
        for k in (5,10):
            rec[f'overlap{k}']=len(set(base[:k])&set(ranked[:k]))/k
            for arm,xs in [('base',base),('personal',ranked)]:
                tags=[engine.items[i][1] for i in xs[:k]]
                rec[f'query_{arm}{k}']=mean([q in rowtags for rowtags in tags])
                rec[f'interest_{arm}{k}']=mean([bool(set(rowtags)&other) for rowtags in tags])
                rec[f'clusters_{arm}{k}']=len({engine.items[i][2] for i in xs[:k]})
                rec[f'diversity_{arm}{k}']=len(set().union(*tags))
                rec[f'tagged_{arm}{k}']=mean([bool(v) for v in tags])
        queries.append((q,rec))
    print('Completed profile',len(profiles),flush=True)
assert len(queries)==24*len(sessions)
js=json.loads(subprocess.check_output(['node','metrics/feed24.cjs'],input=json.dumps(profiles).encode()))
def avg(rows):
    return {k:mean([r[k] for r in rows]) for k in rows[0]}
out=Path('metrics')/'topics24'
out.mkdir(exist_ok=True)
records=[]
for q,stats in per_topic.items():
    record=dict(topic=q,**avg([r for t,r in queries if t==q]),**js['byTopic'][q])
    for key in ['auc','pairs']:
        vals=stats.pop(key)
        record[key+'_n']=len(vals)
        for i,arm in enumerate(['pop','personal']):
            record[key+'_'+arm]=mean([v[i] for v in vals]) if vals else None
    records.append(record|stats)
with (out/(CATALOG.name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
js.pop('byTopic')
logs={o:{a:sum(origin==o and action==a for _,action,_,_,origin in events) for a in ('view','open','save')} for o in ('feed','search')}
summary=dict(snapshot=version,events=len(events),logs=logs,visitors=len({s['visitor'] for s in sessions}),
    sessions=len(sessions),pairs=len(pairs),pair_pop_personal=np.mean(pairs,axis=0).tolist(),
    groups=len(feed),saved_other=np.sum(np.array(feed)[:,:2],axis=0).tolist(),
    auc_pop_personal=np.mean(np.array(feed)[:,2:],axis=0).tolist(),
    cases=len(queries),search=avg([r for _,r in queries]),feed=js)
(out/(CATALOG.name+'.json')).write_text(json.dumps(summary,indent=2),encoding='utf8')
print(version,len(records),len(queries),'PASS')

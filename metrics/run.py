from pathlib import Path
import sys
import sqlite3,json,subprocess
import pandas as pd,numpy as np
from contextlib import closing
root=Path('metrics')
with closing(sqlite3.connect('file:run/sirius2/interactions.sqlite3?mode=ro',uri=True)) as db:
 f=pd.read_sql('SELECT rowid,visitor,action,origin,item,other,slot,stamp FROM events ORDER BY rowid',db)
if len(sys.argv)>1:f=f[f.rowid<=int(sys.argv[1])].copy()
f.visitor=pd.factorize(f.visitor)[0]
print('snapshot',f.rowid.max(),f.visitor.nunique(),f.action.value_counts().to_dict())
sessions=[]
for user,df in f.groupby('visitor'):
 s=None
 for x in df.itertuples():
  if x.action in ('start','skip') and (s is None or x.action=='start'):
   s=dict(visitor=int(user),answers=[],topics=[],complete=False,actions=[])
   sessions.append(s)
  if s is None:continue
  if x.action=='topic':s['topics'].append(x.item)
  if x.action in ('left','right','both','neither'):s['answers'].append([x.item,x.other,x.action])
  if x.action=='finish':s['complete']=True
  if x.origin=='feed':s['actions'].append([x.action,x.item])
print([(len(s['answers']),len(s['topics'])) for s in sessions])
q=list(json.loads(Path('run/sirius2/index.json').read_text(encoding='utf8'))['topics'])
r=json.loads(subprocess.check_output(['node','metrics/replay.cjs'],input=json.dumps(dict(sessions=sessions,queries=q)).encode()))
print('profiles',r['profiles'],r['complete'])
pairs=pd.DataFrame(r['pairs'])
print('pairs',len(pairs),pairs.mean(),pairs.sum())
feed=pd.json_normalize([y for s in r['feed'] for y in s])
search=pd.json_normalize(r['search'])
print(feed.mean().round(4).to_string(),search.drop(columns='q').mean().round(4).to_string(),sep='\n')
print(len(search),len(r['positions']),np.mean(r['positions'],axis=0))
log=[]
for origin in ('feed','search'):
 t=f[f.origin==origin]
 log.append([origin,t.visitor.nunique(),*[sum(t.action==a) for a in ['view','open','save']],t[t.action=='view'].drop_duplicates(['visitor','item']).shape[0]])
print(log)
for i,x in enumerate(r['feed']):
 t=pd.json_normalize(x).mean();u=search.iloc[24*i:24*(i+1)]
 print('profile',i,t['base.interest'],t['personal.interest'],(u['k10.personal.interest']-u['k10.base.interest']).sum())
agg=search.groupby('q').mean().reset_index()
agg.to_csv(root/'queries.csv',encoding='utf-8-sig',index=False)
pd.DataFrame([feed.mean()]).to_csv(root/'feed.csv',index=False)
stats=dict(n=int(f.rowid.max()),profiles=r['profiles'],complete=r['complete'],events=len(f),logs=log,feed=feed.mean().to_dict(),search=search.drop(columns='q').mean().to_dict(),pairs=pairs.mean().to_dict(),pair_count=len(pairs),ties=int(sum(pairs.personal==.5)),positions=np.mean(r['positions'],axis=0).tolist(),cases=len(search),queries=len(q),save_count=len(r['positions'])//30)
(root/'summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2,default=int),encoding='utf8')

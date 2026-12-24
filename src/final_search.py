"""Hybrid retrieval and deterministic, bounded taste reranking for Sirius."""
import json
import re
import threading
from functools import lru_cache
from typing import Literal
import numpy as np
from fastapi import APIRouter, HTTPException, Request, Response, Query
from src import accounts
from src.normalize import normalize,lemma
from src.search_encoder import ROOT,Encoder

Mode=Literal['auto','desc','ocr','bm25','rrf','semantic']
STOP=set('и а но или в на по из с за от до для к как я у про когда когда-то это мне что ты тот этот то вот он она не который the a of is in to on'.split())
ALIASES=[('кот','кошка','котёнок','котенок','котик','cat','kitty'),('собака','пёс','пес','щенок','dog'),
         ('программист','программирование','кодер','developer','programmer'),('сон','спать','sleep'),
         ('учёба','учеба','учиться','школа','экзамен','студент'),('игра','видеоигра','gaming'),
         ('работа','работать','офис','work'),('деньги','деньга','money'),('дедлайн','deadline','срок')]
SYN={normalize(t):set(map(normalize,g)) for g in ALIASES for t in g}
WEIGHTS=dict(open=.25,similar=1,copy=2,download=3,share=4,save=5)
def clean(text):
    return ' '.join(re.findall(r'\w+',normalize(text)))

def ranks(values):
    val,inv,count=np.unique(values,return_inverse=True,return_counts=True)
    return ((count.cumsum()-(count+1)/2)/max(1,len(values)-1))[inv]

def combine(ids,taste):
    n=min(len(ids),30)
    if n<2 or taste is None:return ids
    personal=ranks(taste[ids[:n]])
    score=.8*(1-np.arange(n)/(n-1))+.2*personal
    return np.concatenate([ids[:n][np.argsort(-score,kind='stable')],ids[n:]])

def top(scores,mask):
    idx=np.flatnonzero(mask)
    return idx[np.argsort(-scores[idx],kind='stable')]

class Search:
    def __init__(self,catalog,version,row,root=ROOT):
        for name in ('giga','passages'):
            if (root/(name+'.version')).read_text()!=version:
                raise RuntimeError('Rebuild search for this catalogue')
        self.items=catalog['items']
        self.keys=[x[0] for x in self.items]
        self.where={k:i for i,k in enumerate(self.keys)}
        self.humor=np.asarray([catalog['rows'][k] for k in self.keys])
        self.eligible=np.array([not x[8] for x in self.items])
        self.ocr=[' '+clean(x[9])+' ' for x in self.items]
        self.desc=[' '+clean(' '.join(x[1])+' '+x[3])+' ' for x in self.items]
        self.index={name:json.loads((root/(name+'.json')).read_bytes()) for name in ('ocr','desc')}
        self.giga=np.load(root/'giga.npy',mmap_mode='r')
        self.passages=np.load(root/'passages.npy',mmap_mode='r')
        self.encoder=Encoder()
        self.row=row
        self.lock=threading.Lock()

    def lexical(self,q,mode):
        words=list(dict.fromkeys(normalize(lemma(t)) for t in q.split() if t not in STOP))[:16]
        if len(words)>1:
            words=[w for w in words if w not in ('хотеть','идти','быть','очень','делать')] or words
        if not words:words=[lemma(t) for t in q.split()[:5]]
        total=np.zeros(len(self.keys))
        coverage=np.zeros_like(total)
        channels=['ocr'] if mode in ('ocr','bm25') else ['desc'] if mode=='desc' else ['ocr','desc']
        for token in words:
            part=np.zeros_like(total)
            for name in channels:
                for word in SYN.get(token,{token})|{token}:
                    entries=self.index[name].get(word)
                    if entries:
                        i,v=np.array(entries).T
                        i=i.astype(int)
                        part[i]=np.maximum(part[i],v*(1 if word==token else .68))
            total+=part
            coverage+=part>0
        return total,coverage/max(1,len(words))

    @lru_cache(maxsize=96)
    def retrieve(self,query,mode,emotion):
        q=clean(query)
        if not q:return np.array([],dtype=int)
        mask=self.eligible.copy()
        if emotion:mask &= np.array([emotion==x[10] for x in self.items])
        if not mask.any():return np.array([],dtype=int)
        phrase=' '+q+' '
        quoted=bool(re.search(r'["«»“”]',query))
        direct=np.array([phrase in s for s in (self.desc if mode=='desc' else self.ocr)])
        if quoted or mode=='ocr':
            return np.flatnonzero(mask & direct)
        lex,coverage=self.lexical(q,mode)
        if mode=='bm25':return top(lex,mask&(lex>0))
        if mode=='desc':
            textmask=np.array([bool(t.strip()) for t in self.desc])
            mask &= textmask
        if not mask.any():return np.array([],dtype=int)
        # Query and documents use the same E5 checkpoint. Giga is a separate
        # retrieval channel, seeded by the six best textual and semantic matches.
        dense=self.passages@self.encoder.query(q) if mode!='desc' else np.zeros(len(mask))
        dense_order=top(dense,mask&(dense>0))
        if len(dense_order) and not lex.any():
            peak=dense[dense_order[0]]
            if peak<.72 or (' ' not in q and len(dense_order)>200
                            and peak-dense[dense_order[199]]<.038):
                return np.array([],dtype=int)
        lex=lex/(lex[mask].max()+1e-8)
        text=.5*lex+.5*coverage
        if mode=='desc':
            return top(text+.2*direct,mask&(lex>0))
        dr=np.zeros(len(mask))
        dr[dense_order]=1/(1+np.arange(len(dense_order))/55)
        seeds=top(.58*text+.42*dr,mask&((lex>0)|(dr>0)))[:6]
        if not len(seeds):return seeds
        proxy=self.giga[seeds].mean(axis=0)
        related=self.giga@proxy
        near=top(related,mask)
        gr=np.zeros(len(mask))
        gr[near]=1/(1+np.arange(len(near))/80)
        if mode=='rrf':
            rr=np.zeros(len(mask))
            for idx in (top(lex,mask&(lex>0)),dense_order,near):
                rr[idx[:200]]+=1/(60+np.arange(1,min(200,len(idx))+1))
            return top(rr,mask&(rr>0))
        if mode=='semantic':
            return top(.70*dr+.30*gr,mask&((dr>.15)|(gr>.25)))
        matches=(lex>0)|(dr>.35)|(gr>.55)
        return top(.49*text+.30*dr+.21*gr+.12*direct,mask&matches)

    def taste(self,state,stats):
        likes,negative={},[]
        for a,b,choice in state.get('answers',[]):
            for key,side in ((a,'left'),(b,'right')):
                if key not in self.where:continue
                if choice in (side,'both'):likes[key]=2 if choice=='both' else 3
                else:negative.append(key)
        experience=0
        for key,acts in state.get('acts',{}).items():
            if key not in self.where:continue
            w=max((WEIGHTS.get(a,0) for a in acts),default=0)
            if w:
                experience+=w/5
                likes[key]=max(w,likes.get(key,0))
        # A later positive action supersedes a rejection from the quiz.
        negative=[key for key in negative if key not in likes]
        explicit=set(state.get('topics',[]))
        if not explicit and not likes:return None
        beta=experience/(10+experience)
        examples=sorted(likes,key=likes.get,reverse=True)[:100]
        sums={}
        for key in examples:
            for tag in self.items[self.where[key]][1]:
                sums[tag]=sums.get(tag,0)+likes[key]
        peak=max([1,*sums.values()])
        topics={}
        for tag in explicit|sums.keys():
            d=float(tag in explicit)
            learned=sums.get(tag,0)/peak
            topics[tag]=d*(.7-.4*beta)+learned*(.3+.4*beta) if explicit and likes else d or learned
        topic=np.array([max((topics.get(t,0) for t in x[1]),default=.35) for x in self.items])
        pop=np.array([x[4] for x in self.items])
        for k,(n,s) in stats.items():
            if k in self.where:
                i=self.where[k]
                pop[i]=(pop[i]+s)/(1+n)
        if not examples:return .93*topic+.07*pop
        w=[likes[k] for k in examples]
        portrait=np.average(self.humor[[self.where[k] for k in examples]],axis=0,weights=w)
        humor=ranks(1-np.abs(self.humor-portrait).mean(axis=1))
        def sim(k):
            return (np.frombuffer(self.row(self.where[k]),dtype=np.uint8).astype(float)-1)/254
        semantic=np.average([sim(k) for k in examples],axis=0,weights=w)
        if negative:semantic-=.2*np.mean([sim(k) for k in negative],axis=0)
        t=.23-.05*beta if topics else 0
        return (.71-.15*beta-t)*ranks(semantic)+(.22+.15*beta)*humor+t*topic+.07*pop

def routes(catalog,version,row,store,root=ROOT,table="portraits"):
    engine=Search(catalog,version,row,root)
    router=APIRouter()
    def statistics(db):
        return {key:(n,s) for key,n,s in db.execute('SELECT meme,count(*),sum(max(score,saved)) FROM reactions GROUP BY meme')}

    # Rebuild derived preferences against this snapshot without replaying writes.
    # Keep only memory-resident scores, keyed by state and live popularity.
    from collections import OrderedDict
    cache=OrderedDict()
    def personal_scores(owner,rev,state,stats):
        key=(owner,rev)
        if key not in cache or cache[key][0]!=stats:
            cache[key]=(stats,engine.taste(state,stats))
        cache.move_to_end(key)
        while len(cache)>32:cache.popitem(last=False)
        return cache[key][1]

    with store.connection() as db:
        stats=statistics(db)
        for owner,rev,body in db.execute(f'SELECT owner,rev,body FROM {table}'):
            personal_scores(owner,rev,json.loads(body),stats)

    @router.api_route('/api/search',methods=['GET','POST'])
    def search(request:Request,response:Response,q:str=Query(min_length=1,max_length=512),
               mode:Mode='auto',emotion:str=Query('',max_length=64),
               k:int=Query(100,ge=1,le=500),offset:int=Query(0,ge=0,le=50000),
               compact:bool=False):
        response.headers.update(accounts.PRIVATE)
        if not clean(q):raise HTTPException(422,'Введите запрос')
        personal=request.method=='POST' and mode not in ('ocr','bm25','rrf') and not re.search(r'["«»“”]',q)
        state=None
        seen=[]
        if personal:
            user=accounts.require_user(request)
            with store.connection() as db:
                record=db.execute(f'SELECT rev,body FROM {table} WHERE owner=?',(user,)).fetchone()
                views=db.execute('SELECT body FROM recent_views WHERE owner=? AND scope=?',
                                 (user,request.app.state.search.meta['scope'])).fetchone()
            if views:seen=json.loads(views[0])
            if record:state=json.loads(record[1])
        with engine.lock:
            order=engine.retrieve(q,mode,emotion)
            taste=None
            if state and len(order)>1:
                with store.connection() as db:
                    stats=statistics(db)
                taste=personal_scores(user,record[0],state,stats)
            if seen and len(order)>1:
                # The profile cache must never accumulate exposure penalties.
                taste=np.zeros(len(engine.keys)) if taste is None else taste.copy()
                for key in seen:
                    if key in engine.where:
                        taste[engine.where[key]]-=.28
            if taste is not None:
                order=combine(order,taste)
        if compact:
            return dict(indices=order.tolist(),total=len(order),personal=taste is not None,version=version)
        return dict(ids=[engine.keys[i] for i in order[offset:offset+k]],total=len(order),
                    personal=taste is not None,version=version)
    return router

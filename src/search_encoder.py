"""Local multilingual query and passage vectors. No network during serving."""
import sys
import os
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from functools import lru_cache

from src.snapshot import MODELS, CATALOG, SEARCH as ROOT

class Encoder:
    def __init__(self):
        sys.path.insert(0,str((MODELS/'ov').resolve()))
        import openvino as ov
        self.model=ov.Core().compile_model(str(MODELS/'e5.onnx'),'CPU',{'INFERENCE_NUM_THREADS':4})
        self.tok=Tokenizer.from_file(str(MODELS/'tokenizer.json'))
        self.tok.enable_truncation(max_length=96)
        self.tok.enable_padding(pad_id=1,pad_token='<pad>')

    def batch(self,texts):
        enc=self.tok.encode_batch(texts)
        ids=np.asarray([t.ids for t in enc],dtype=np.int64)
        mask=np.asarray([t.attention_mask for t in enc],dtype=np.int64)
        out=self.model({'input_ids':ids,'attention_mask':mask,'token_type_ids':np.zeros_like(ids)})[0]
        vec=(out*mask[:,:,None].astype('f')).sum(1)
        return vec/np.maximum(np.linalg.norm(vec,axis=1,keepdims=True),1e-8)

    @lru_cache(maxsize=128)
    def query(self,text):
        return self.batch(['query: '+text])[0]

if __name__=='__main__':
    import json,hashlib,time
    raw=(CATALOG/'index.json').read_bytes()
    items=json.loads(raw)['items']
    model=Encoder()
    texts=[' '.join((' '.join(x[1]),x[3].strip(),x[9].strip())).strip() for x in items]
    vectors=np.zeros((len(items),384),dtype='f')
    cache=MODELS/'passage_cache.npz'
    if cache.exists():
        with np.load(cache,allow_pickle=False) as data:
            known=dict(zip(data['keys'],data['vectors']))
        for i,t in enumerate(texts):
            key=hashlib.sha256(t.encode()).hexdigest()
            if t and key in known:vectors[i]=known[key]
    order=sorted((i for i,t in enumerate(texts) if t and not vectors[i].any()),key=lambda i:len(texts[i]))
    t=time.time()
    for start in range(0,len(order),32):
        batch=order[start:start+32]
        vectors[batch]=model.batch(['passage: '+texts[i] for i in batch])
        if start%1024==0:print(start,len(order),round(time.time()-t,1),flush=True)
    assert np.isfinite(vectors).all()
    np.save(ROOT/'passages.npy',vectors)
    (ROOT/'passages.version').write_text(hashlib.sha256(raw).hexdigest()[:16])
    print('ready',len(order),time.time()-t)

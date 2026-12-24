from pathlib import Path
import concurrent.futures, subprocess, hashlib
root=Path('run/search')
base='https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/'
url=base+'onnx/model_quantized.onnx?download=true'
def get(url,*args):
    return subprocess.check_output(['curl.exe','-fsSL','--max-time','45','--retry','2',*args,url])
def chunk(i):
    end=min(size,i+4194304)
    data=get(url,'--range',f'{i}-{end-1}')
    assert len(data)==end-i,(i,len(data))
    print(i,flush=True)
    return data
if __name__=='__main__':
    size=118308185
    root.mkdir(exist_ok=True,parents=True)
    tokenizer=get(base+'tokenizer.json')
    if hashlib.sha256(tokenizer).hexdigest()!='0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39':
        raise ValueError('Unexpected tokenizer')
    with concurrent.futures.ThreadPoolExecutor(5) as pool, (root/'encoder.tmp').open('wb') as out:
        for data in pool.map(chunk,range(0,size,4194304)):
            out.write(data)
    if hashlib.sha256((root/'encoder.tmp').read_bytes()).hexdigest()!='f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193':
        raise ValueError('Unexpected model')
    (root/'encoder.tmp').replace(root/'e5.onnx')
    (root/'tokenizer.json').write_bytes(tokenizer)

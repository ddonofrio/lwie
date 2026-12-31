import json,struct,urllib.request,os,time
import mlx.core as mx,numpy as np
B='https://huggingface.co/Qwen/Qwen3.5-9B/resolve/main/'
idx=json.load(urllib.request.urlopen(B+'model.safetensors.index.json'))['weight_map']
def g(f,a,b):
    for n in range(5):
        try: return urllib.request.urlopen(urllib.request.Request(B+f,headers={'Range':f'bytes={a}-{b}'}),timeout=120).read()
        except Exception as e: time.sleep(2)
    raise SystemExit('download')
heads={}; out={}
for k,f in idx.items():
    if not k.startswith('mtp'): continue
    if f not in heads: n=struct.unpack('<Q',g(f,0,7))[0]; heads[f]=(8+n,json.loads(g(f,8,7+n)))
    base,h=heads[f]; v=h[k]; a,b=v['data_offsets']; w=mx.array(np.frombuffer(g(f,base+a,base+b-1),np.uint16)).view(mx.bfloat16).reshape(v['shape'])
    if w.ndim==2:
        q,s,z=mx.quantize(w,group_size=64,bits=8); p=k[:-6]; out|={k:q,p+'scales':s,p+'biases':z}
    else: out[k]=w
D='models-mtp/OmniCoder-9B-8bit-mtp/'; os.makedirs(D,exist_ok=True); mx.save_safetensors(D+'model-mtp.safetensors',out,metadata={'format':'mlx'}); print('MTP DONE',len(out),sum(x.nbytes for x in out.values())/1e6)

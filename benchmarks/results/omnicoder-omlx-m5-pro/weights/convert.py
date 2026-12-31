"""OmniCoder-9B in 8 bits for MLX: each tensor of the original BF16 file is read by range, quantized and kept. No whole copy on disk."""
import concurrent.futures as cf,json,time,urllib.request
import mlx.core as mx,numpy as np
U='https://huggingface.co/Tesslate/OmniCoder-9B/resolve/main/model.safetensors'; OUT='models/OmniCoder-9B-8bit/'
h=json.load(open('header.json')); T={k:v for k,v in h['tensors'].items() if not k.startswith('model.visual')}
P=32<<20
def part(a,b):
    for n in range(6):
        try:
            d=urllib.request.urlopen(urllib.request.Request(U,headers={'Range':f'bytes={a}-{b}'}),timeout=60).read()
            assert len(d)==b-a+1; return d
        except Exception as e: err=e; time.sleep(2)
    raise err
pool=cf.ThreadPoolExecutor(12); shard,size,files,total=[{}],0,{},0; t0=time.time()
def save(): 
    name=f'model-{len(files)+1:05d}.safetensors'; mx.save_safetensors(OUT+name,shard[0],metadata={'format':'mlx'}); files[name]=list(shard[0]); shard[0]={}
for k,v in T.items():
    a,b=(h['base']+x for x in v['data_offsets']); raw=b''.join(pool.map(lambda s:part(s,min(s+P,b)-1),range(a,b,P))); total+=len(raw)
    w=mx.array(np.frombuffer(raw,np.uint16)).view(mx.bfloat16).reshape(v['shape'])
    if w.ndim==2:
        q,s,z=mx.quantize(w,group_size=64,bits=8); p=k[:-len('weight')]; new={k:q,p+'scales':s,p+'biases':z}
    else: new={k:w}
    mx.eval(*new.values()); shard[0].update(new); size+=sum(x.nbytes for x in new.values())
    if size>2.5e9: save(); size=0; print(f'{total/1e9:.1f} GB read, {time.time()-t0:.0f} s',flush=True)
save()
json.dump({'metadata':{},'weight_map':{k:f for f,ks in files.items() for k in ks}},open(OUT+'model.safetensors.index.json','w'))
c=json.load(open(OUT+'config.json')); c.pop('vision_config',None); c['quantization']=c['quantization_config']={'group_size':64,'bits':8}; json.dump(c,open(OUT+'config.json','w'),indent=1); print('DONE',time.time()-t0)

import json,struct,urllib.request,collections
u='https://huggingface.co/Tesslate/OmniCoder-9B/resolve/main/model.safetensors'
g=lambda a,b:urllib.request.urlopen(urllib.request.Request(u,headers={'Range':f'bytes={a}-{b}'})).read()
n=struct.unpack('<Q',g(0,7))[0]; h=json.loads(g(8,7+n)); h.pop('__metadata__',None)
json.dump({'base':8+n,'tensors':h},open('header.json','w'))
c=collections.Counter()
import re
for k,v in h.items(): c[re.sub(r'\.\d+\.','.N.',k),v['dtype'],tuple(v['shape'])]+=v['data_offsets'][1]-v['data_offsets'][0]
for k,v in sorted(c.items()): print(k,round(v/1e6))

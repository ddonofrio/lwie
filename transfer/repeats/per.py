import json,sys,numpy as np
R={}
for l in open(sys.argv[1]):
    r=json.loads(l); b=np.array(r['blocks']).sum(0); n=b[2]; R.setdefault(r['arm']['name'],{})[r['text'][2:]]=(b[0]/n,r['rows']/n,b[1]/n,1000*b[0]/b[1],r['sizes'][1]/n)
for a,t in R.items(): print(f'{a:26}',' | '.join(f'{k} {v[0]:.2f}t {v[1]:.2f}r {v[2]:.1f}ms {v[3]:.0f}/s one {v[4]:.0%}' for k,v in t.items()))

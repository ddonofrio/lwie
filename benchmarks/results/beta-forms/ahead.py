"""#107 on today's engine: each arm of `ported` against the engine without rooms, in the same round. ahead.py [FOLDER]"""
import json,os,sys,statistics as st
O=os.path.join(sys.argv[1] if len(sys.argv)>1 else os.path.dirname(__file__)+'/raw','')
tot={};bad=[]
for store in('cold','saved'):
 for p in['prose-code','code-prose','prosenew-codenew','codenew-prosenew']:
  for n in range(1,5):
    r={}
    for a in('none','off','one','two'):
        for s in('','-again'):
            f=f'{O}ported-pair-{p}-{n}-{a}-{store}{s}'
            if os.path.exists(f+'.verdict.json') and json.load(open(f+'.verdict.json')).get('accepted',True): r[a]=[json.loads(l) for l in open(f+'.txt') if l.startswith('{')]
    if len(r)<4: bad.append((store,p,n,list(r))); continue
    for i in(0,1):
        b=r['none'][i]
        for a in('off','one','two'):
            x=r[a][i]
            if x['reply']!=b['reply']: bad.append(('TEXT',store,p,n,i,a))
            dp=(x['prompt_seconds']-b['prompt_seconds'])*1e3; d=(x['seconds']-b['seconds'])*1e3+dp  # `seconds` begins after the prompt
            tot.setdefault((store,i,a),[]).append((d,dp,(b['seconds']+b['prompt_seconds'])*1e3,x['ahead']['started'],x['ahead']['used'],x['footprint']-b['footprint'],b['missing_experts'],x['missing_experts'],p))
print('missing',bad)
for k,v in sorted(tot.items()):
    m=lambda j:st.median(x[j] for x in v)
    print(k,len(v),'sum %+.1f ms (of %.0f) sooner %d | prompt %+.1f | reply %+.1f'%(m(0),m(2),sum(x[0]<0 for x in v),m(1),st.median(x[0]-x[1] for x in v)),'read %d used %d miss %d->%d mem %+.2f GB'%(m(3),m(4),m(6),m(7),m(5)/1e9),
      {p:round(st.median(x[0] for x in v if x[-1]==p),1) for p in dict.fromkeys(x[-1] for x in v)})

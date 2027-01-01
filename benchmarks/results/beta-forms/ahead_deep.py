"""#314: each pair of `ahead-deep` against the mean of the two equal arms, after 256 tokens and after the whole reply.

    cd raw && python3 ../ahead_deep.py ahead-deep"""
import collections
import glob
import json
import re
import sys

step=sys.argv[1]
def cut(r,limit):
    n=t=0;m=0
    for p in r['passes']:
        if n>=limit: break
        n+=len(p['kept']);t+=p['cycle_ms'];m+=p['missing']
    return t,m
for length in (32000,98000):
    g=collections.defaultdict(dict)
    for f in glob.glob(f'{step}-{length}-*.txt'):
        m=re.match(rf'{step}-{length}-(\d+)-(\w+)\.txt',f)
        rows=[json.loads(l) for l in open(f) if l.startswith('{')]
        if not rows: continue
        ok=json.load(open(f[:-4]+'.verdict.json')).get('accepted'); r=rows[0]
        g[m[1]][m[2]]=(cut(r,256),cut(r,10**9),r['prompt_seconds']*1000,ok,len(r['passes']),r.get('ahead'))
    for n in sorted(g):
        d=g[n]
        if len(d)<3: print(length,n,list(d)); continue
        a,b,c=d['none'],d['twin256'],d['two256']
        out=[]
        for i,name in ((0,'256'),(1,'1024')):
            mean=(a[i][0]+b[i][0])/2; out.append(f"{name}: base {a[i][0]:.0f} twin {b[i][0]-a[i][0]:+.0f} two-mean {c[i][0]-mean:+.0f} missing {a[i][1]}->{c[i][1]}")
        print(length,n,*out,'prompt',[round(x[2]) for x in(a,b,c)],'ok',[x[3] for x in(a,b,c)],'cycles',a[4],b[4],c[4],{k:c[5][k] for k in('started','used','late')} if c[5] else None,sep=' | ')

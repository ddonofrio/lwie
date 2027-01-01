"""The median first tokens of LABEL-1 to LABEL-9 against an arm: prompts.py LABEL [ARM], in the folder of the runs."""
import sys,glob,statistics as st,csv,json,collections
name=sys.argv[1]
D=collections.defaultdict(list);X={}
files=sorted(glob.glob(name+'-[0-9].txt'))
for f in files:
    v=json.load(open(f[:-4]+'.verdict.json'));print(f,v['accepted'],v['reasons'],v.get('mhz'))
    rows=[l.rstrip('\n').split('\t') for l in open(f) if '\t' in l]
    h=rows[0]
    seen={}
    for r in rows[1:]:
        if len(r)!=len(h) or r[0]=='tokens': continue
        d=dict(zip(h,r)); seen.setdefault((d['tokens'],d['arm']),[]).append(d)
    for k,ds in seen.items():
        D[k].append(st.median(float(d['first token ms']) for d in ds))
        X.setdefault(k,set()).update((d['token'],d['next'],d['margin']) for d in ds)
        X.setdefault(('r',)+k,[]).extend(tuple(float(d[c]) for c in ('GB read','footprint GB','work MB','busy ms','waiting ms','reading ms')) for d in ds)
toks=[]
for t,a in D:
    if t not in toks: toks.append(t)
base=sys.argv[2] if len(sys.argv)>2 else 'best'
for t in sorted(toks,key=int):
    for (tt,a),v in D.items():
        if tt!=t: continue
        b=D[(t,base)]; r=X[('r',t,a)]
        print(t,a.replace('pair-hold32-step32-once-bf16-advance','BEST'),'%.1f'%st.median(v),['%.1f'%x for x in v],'diff',['%+.1f'%(x-y) for x,y in zip(v,b)],'%+.2f%%'%(100*(st.median(v)/st.median(b)-1)),'GB %.2f foot %.2f work %.0f busy %.1f waiting %.1f reading %.1f'%tuple(map(st.median,zip(*r))),'out',X[(t,a)]==X[(t,base)])

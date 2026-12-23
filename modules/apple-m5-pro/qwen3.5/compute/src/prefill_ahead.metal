// Prompt products that expand a share of the next tensor in every threadgroup
// (SPLASH-02d). Appended to prefill_half.metal. The product keeps the matrix
// units busy and reads little memory. The expansion is bound by memory.

struct LwieAheadParameters {LwieDenseParameters now;uint m,blocks,layout,groups;};

// The FP16 values of lwie_prefill_half_weight, whole weight blocks at a time.
static inline void expand_share(device const uchar *src,device half4 *dst,constant LwieAheadParameters &p,
    uint group,uint t) {
    const uint total=p.m*p.blocks,share=(total+p.groups*64-1)/(p.groups*64);
    const uint first=(group*64+t)*share,last=min(first+share,total);
    for (uint block=first;block<last;++block) {
        const uint row=block/p.blocks,b=block%p.blocks;
        const uint index=p.layout==2 ? (row/4*p.blocks+b)*4+row%4 : block;
        device const uchar *q=p.layout==0 ? src+index*34+2 : src+index*32;
        device const uchar *s=p.layout==0 ? src+index*34 : src+total*32+index*2;
        const float d=float(as_type<half>(ushort(ushort(s[0])|ushort(s[1])<<8)));
        device const packed_char4 *codes=reinterpret_cast<device const packed_char4 *>(q);
        #pragma unroll
        for (uint i=0;i<8;++i) dst[block*8+i]=half4(float4(char4(codes[i]))*d);
    }
}

template<bool First>
static inline void prefill_ahead_project(device half *w,device half *x,device float *y,
    device const uchar *src,device half4 *dst,constant LwieAheadParameters &p,uint group,uint t) {
    const int k=p.now.blocks*32,m=p.now.m,n=p.now.nt*32;
    const uint row=group/(n/64)*64,pos=group%(n/64)*64;
    auto X=tensor(x,dextents<int,2>(k,n),array<int,2>{1,int(p.now.xs)});
    auto W=tensor(w,dextents<int,2>(k,m),array<int,2>{1,k});
    auto Y=tensor(y,dextents<int,2>(m,n),array<int,2>{1,int(p.now.ys)});
    auto A=X.slice(0,pos);
    auto B=W.slice(0,row);
    auto C=Y.slice(row,pos);
    PrefillUpOperation op;
    auto accum=op.get_destination_cooperative_tensor<decltype(A),decltype(B),float>();
    if (First) expand_share(src,dst,p,group,t);
    op.run(A,B,accum);
    if (!First) expand_share(src,dst,p,group,t);
    accum.store(C);
}

kernel void lwie_prefill_ahead_first(device half *w [[buffer(0)]],device half *x [[buffer(1)]],
    device float *y [[buffer(2)]],device const uchar *src [[buffer(3)]],device half4 *dst [[buffer(4)]],
    constant LwieAheadParameters &p [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]) {
    prefill_ahead_project<true>(w,x,y,src,dst,p,group,t);
}

kernel void lwie_prefill_ahead_last(device half *w [[buffer(0)]],device half *x [[buffer(1)]],
    device float *y [[buffer(2)]],device const uchar *src [[buffer(3)]],device half4 *dst [[buffer(4)]],
    constant LwieAheadParameters &p [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]) {
    prefill_ahead_project<false>(w,x,y,src,dst,p,group,t);
}

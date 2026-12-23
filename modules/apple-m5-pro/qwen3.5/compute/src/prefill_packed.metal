// Prompt products that read the resident Q8_0 weights (SPLASH-02). They skip
// the staged FP16 matrix of lwie_prefill_half_weight. Appended to
// prefill_half.metal, which provides the parameters and the fused activation.

constant constexpr uint PACKED_TILE = 64;
constant constexpr uint PACKED_THREADS = 64;

// `xs` of LwieDenseParameters is always the operand width here, so the word
// carries the weight layout: 0 Q8_0 blocks, 1 split planes, 2 split tiles of
// four rows. The scale is assembled from bytes, as the staged path reads it.
struct LwiePackedParameters {uint m,blocks,layout,ys,nt;};

static inline uint q8_index(constant LwiePackedParameters &p,uint row,uint b) {
    return p.layout==2 ? (row/4*p.blocks+b)*4+row%4 : row*p.blocks+b;
}

static inline device const char *q8_codes(device const uchar *w,constant LwiePackedParameters &p,uint index) {
    return reinterpret_cast<device const char *>(p.layout==0 ? w+index*34+2 : w+index*32);
}

static inline float q8_scale(device const uchar *w,constant LwiePackedParameters &p,uint index) {
    device const uchar *s=p.layout==0 ? w+index*34 : w+p.m*p.blocks*32+index*2;
    return float(as_type<half>(ushort(ushort(s[0])|ushort(s[1])<<8)));
}

// SPLASH-02a. Each step expands four weight blocks of 64 rows to the FP16
// values of the staged path, in threadgroup memory, and multiplies them.
constant constexpr uint PACKED_STEP = 4;
using PackedOperands = decltype(tensor(static_cast<device half *>(nullptr),
    dextents<int,2>(0,0),array<int,2>{1,0}).slice(0,0));
using PackedWeights = decltype(tensor(static_cast<threadgroup half *>(nullptr),
    dextents<int,2>(0,0),array<int,2>{1,0}));
using PackedOperation = matmul2d<matmul2d_descriptor(PACKED_TILE,PACKED_TILE,PACKED_STEP*32,false,true,false,
    matmul2d_descriptor::mode::multiply_accumulate),execution_simdgroups<PACKED_THREADS/32>>;

template<bool Up,typename Output>
static inline void prefill_packed_project(device const uchar *w,device half *x,device const float *gate,
    device Output *y,constant LwiePackedParameters &p,threadgroup half *tile,uint group,uint t) {
    const uint k=p.blocks*32,n=p.nt*32;
    const uint row=group/(n/PACKED_TILE)*PACKED_TILE,pos=group%(n/PACKED_TILE)*PACKED_TILE;
    auto X=tensor(x,dextents<int,2>(k,n),array<int,2>{1,int(k)});
    auto W=tensor(tile,dextents<int,2>(PACKED_STEP*32,PACKED_TILE),array<int,2>{1,int(PACKED_STEP*32)});
    PackedOperation op;
    auto accum=op.get_destination_cooperative_tensor<PackedOperands,PackedWeights,float>();
    #pragma unroll
    for (uint16_t i=0;i<accum.get_capacity();++i)
        if (accum.is_valid_element(i)) accum[i]=0.0f;
    for (uint b=0;b<p.blocks;b+=PACKED_STEP) {
        #pragma unroll
        for (uint j=0;j<PACKED_STEP;++j) {
            const uint index=q8_index(p,row+t,b+j);
            const float d=q8_scale(w,p,index);
            device const packed_char4 *q=reinterpret_cast<device const packed_char4 *>(q8_codes(w,p,index));
            threadgroup half4 *out=reinterpret_cast<threadgroup half4 *>(tile+t*PACKED_STEP*32+j*32);
            #pragma unroll
            for (uint i=0;i<8;++i) out[i]=half4(float4(char4(q[i]))*d);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto A=X.slice(b*32,pos);
        op.run(A,W,accum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint16_t i=0;i<accum.get_capacity();++i) {
        if (!accum.is_valid_element(i)) continue;
        const auto xy=accum.get_multidimensional_index(i);
        const uint at=(pos+xy[1])*p.ys+row+xy[0];
        if constexpr (Up) y[at]=prefill_half_up_result(gate[at],accum[i]);
        else y[at]=accum[i];
    }
}

kernel void lwie_prefill_packed_tile(device const uchar *w [[buffer(0)]],device half *x [[buffer(1)]],
    device float *y [[buffer(2)]],constant LwiePackedParameters &p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]) {
    threadgroup half tile[PACKED_TILE*PACKED_STEP*32];
    prefill_packed_project<false>(w,x,nullptr,y,p,tile,group,t);
}

kernel void lwie_prefill_packed_up(device const uchar *w [[buffer(0)]],device half *x [[buffer(1)]],
    device const float *gate [[buffer(2)]],device half *y [[buffer(3)]],
    constant LwiePackedParameters &p [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]) {
    threadgroup half tile[PACKED_TILE*PACKED_STEP*32];
    prefill_packed_project<true>(w,x,gate,y,p,tile,group,t);
}

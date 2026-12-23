// Prompt products with int8 operands on both sides (SPLASH-02b). Appended to
// prefill_half.metal and prefill_packed.metal. The scalar reference is
// int8_operands.rs. The integer sum of every 32-input block is exact. The fold
// is FP32 and pairs the two blocks that share an activation scale.

// One thread codes 64 inputs of one position. The magnitude comparison is an
// integer one, so a non-finite input is found whatever the math mode is.
kernel void lwie_prefill_int8_codes(device const half4 *x [[buffer(0)]],device char4 *codes [[buffer(1)]],
    device uint *scales [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    half4 v[16];
    ushort4 bits=0;
    #pragma unroll
    for (uint j=0;j<16;++j) {
        v[j]=x[i*16+j];
        bits=max(bits,as_type<ushort4>(v[j])&ushort4(0x7fff));
    }
    const ushort top=max(max(bits.x,bits.y),max(bits.z,bits.w));
    const bool fault=top>=0x7c00,empty=top==0;
    const float largest=fault||empty ? 1.0f : float(as_type<half>(top));
    const float inverse=127.0f/largest;
    scales[i]=fault ? 0x7fc00000u : empty ? 0u : as_type<uint>(largest/127.0f);
    #pragma unroll
    for (uint j=0;j<16;++j)
        codes[i*16+j]=fault ? char4(0) : char4(clamp(rint(float4(v[j])*inverse),-127.0f,127.0f));
}

constant constexpr uint INT8_STEP = 8;
constant constexpr uint INT8_LANE = PACKED_TILE*PACKED_TILE/PACKED_THREADS;
using Int8Operands = decltype(tensor(static_cast<device int8_t *>(nullptr),
    dextents<int,2>(0,0),array<int,2>{1,0}).slice(0,0));
using Int8Operation = matmul2d<matmul2d_descriptor(PACKED_TILE,PACKED_TILE,32,false,true,false),
    execution_simdgroups<PACKED_THREADS/32>>;

// Blocks and split planes keep one weight block of 64 rows at a fixed row
// stride, so the product reads the resident bytes in place. Tiles of four
// rows have no such stride: every step gathers eight blocks first.
template<bool Tiled,bool Up,typename Output>
static inline void prefill_int8_project(device uchar *w,device int8_t *codes,device const float *scales,
    device const float *gate,device Output *y,constant LwiePackedParameters &p,
    threadgroup int8_t *tile,threadgroup float *weight_scales,threadgroup float *input_scales,uint group,uint t) {
    const uint k=p.blocks*32,n=p.nt*32;
    const uint row=group/(n/PACKED_TILE)*PACKED_TILE,pos=group%(n/PACKED_TILE)*PACKED_TILE;
    const uint block_bytes=p.layout==0 ? 34 : 32,head=p.layout==0 ? 2 : 0;
    auto X=tensor(codes,dextents<int,2>(k,n),array<int,2>{1,int(k)});
    auto T=tensor(tile,dextents<int,2>(INT8_STEP*32,PACKED_TILE),array<int,2>{1,int(INT8_STEP*32)});
    device int8_t *rows=reinterpret_cast<device int8_t *>(w+row*p.blocks*block_bytes+head);
    Int8Operation op;
    float total[INT8_LANE];
    #pragma unroll
    for (uint i=0;i<INT8_LANE;++i) total[i]=0.0f;
    for (uint b=0;b<p.blocks;b+=INT8_STEP) {
        #pragma unroll
        for (uint j=0;j<INT8_STEP;++j) {
            const uint index=q8_index(p,row+t,b+j);
            weight_scales[j*PACKED_TILE+t]=q8_scale(w,p,index);
            if constexpr (Tiled) {
                device const packed_char4 *q=reinterpret_cast<device const packed_char4 *>(q8_codes(w,p,index));
                threadgroup char4 *out=reinterpret_cast<threadgroup char4 *>(tile+t*INT8_STEP*32+j*32);
                #pragma unroll
                for (uint i=0;i<8;++i) out[i]=char4(q[i]);
            }
        }
        #pragma unroll
        for (uint g=0;g<INT8_STEP/2;++g)
            input_scales[g*PACKED_TILE+t]=scales[(pos+t)*(p.blocks/2)+b/2+g];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint g=0;g<INT8_STEP/2;++g) {
            const uint j=2*g;
            auto A0=X.slice((b+j)*32,pos);
            auto A1=X.slice((b+j+1)*32,pos);
            auto fold=[&](thread auto &S0,thread auto &S1) {
                #pragma unroll
                for (uint16_t i=0;i<INT8_LANE;++i) {
                    const auto xy=S0.get_multidimensional_index(i);
                    const float pair=fma(weight_scales[j*PACKED_TILE+xy[0]],float(S0[i]),
                        weight_scales[(j+1)*PACKED_TILE+xy[0]]*float(S1[i]));
                    total[i]=fma(input_scales[g*PACKED_TILE+xy[1]],pair,total[i]);
                }
            };
            if constexpr (Tiled) {
                auto B0=T.slice(j*32,0);
                auto B1=T.slice((j+1)*32,0);
                auto S0=op.get_destination_cooperative_tensor<decltype(A0),decltype(B0),int>();
                auto S1=op.get_destination_cooperative_tensor<decltype(A1),decltype(B1),int>();
                op.run(A0,B0,S0);
                op.run(A1,B1,S1);
                fold(S0,S1);
            } else {
                const array<int,2> stride={1,int(p.blocks*block_bytes)};
                auto B0=tensor(rows+(b+j)*block_bytes,dextents<int,2>(32,PACKED_TILE),stride);
                auto B1=tensor(rows+(b+j+1)*block_bytes,dextents<int,2>(32,PACKED_TILE),stride);
                auto S0=op.get_destination_cooperative_tensor<decltype(A0),decltype(B0),int>();
                auto S1=op.get_destination_cooperative_tensor<decltype(A1),decltype(B1),int>();
                op.run(A0,B0,S0);
                op.run(A1,B1,S1);
                fold(S0,S1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto place=op.get_destination_cooperative_tensor<Int8Operands,Int8Operands,int>();
    #pragma unroll
    for (uint16_t i=0;i<INT8_LANE;++i) {
        const auto xy=place.get_multidimensional_index(i);
        const uint at=(pos+xy[1])*p.ys+row+xy[0];
        if constexpr (Up) y[at]=prefill_half_up_result(gate[at],total[i]);
        else y[at]=total[i];
    }
}

kernel void lwie_prefill_int8_rows(device uchar *w [[buffer(0)]],device int8_t *codes [[buffer(1)]],
    device const float *scales [[buffer(2)]],device float *y [[buffer(3)]],
    constant LwiePackedParameters &p [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]) {
    threadgroup float weight_scales[INT8_STEP*PACKED_TILE],input_scales[INT8_STEP/2*PACKED_TILE];
    prefill_int8_project<false,false>(w,codes,scales,nullptr,y,p,nullptr,weight_scales,input_scales,group,t);
}

kernel void lwie_prefill_int8_tiles(device uchar *w [[buffer(0)]],device int8_t *codes [[buffer(1)]],
    device const float *scales [[buffer(2)]],device float *y [[buffer(3)]],
    constant LwiePackedParameters &p [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]) {
    threadgroup float weight_scales[INT8_STEP*PACKED_TILE],input_scales[INT8_STEP/2*PACKED_TILE];
    threadgroup int8_t tile[PACKED_TILE*INT8_STEP*32];
    prefill_int8_project<true,false>(w,codes,scales,nullptr,y,p,tile,weight_scales,input_scales,group,t);
}

kernel void lwie_prefill_int8_up(device uchar *w [[buffer(0)]],device int8_t *codes [[buffer(1)]],
    device const float *scales [[buffer(2)]],device const float *gate [[buffer(3)]],device half *y [[buffer(4)]],
    constant LwiePackedParameters &p [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]) {
    threadgroup float weight_scales[INT8_STEP*PACKED_TILE],input_scales[INT8_STEP/2*PACKED_TILE];
    prefill_int8_project<false,true>(w,codes,scales,gate,y,p,nullptr,weight_scales,input_scales,group,t);
}

// The fold keeps INT8_LANE totals per thread and one element map for every
// product. Verify both on the device before the kernels are used.
kernel void lwie_prefill_int8_probe(device uint *status [[buffer(0)]],uint t [[thread_index_in_threadgroup]]) {
    Int8Operation op;
    using Gathered=decltype(tensor(static_cast<threadgroup int8_t *>(nullptr),
        dextents<int,2>(0,0),array<int,2>{1,0}).slice(0,0));
    using InPlace=decltype(tensor(static_cast<device int8_t *>(nullptr),
        dextents<int,2>(0,0),array<int,2>{1,0}));
    auto place=op.get_destination_cooperative_tensor<Int8Operands,Int8Operands,int>();
    auto gathered=op.get_destination_cooperative_tensor<Int8Operands,Gathered,int>();
    auto in_place=op.get_destination_cooperative_tensor<Int8Operands,InPlace,int>();
    bool same=place.get_capacity()==INT8_LANE && gathered.get_capacity()==INT8_LANE
        && in_place.get_capacity()==INT8_LANE;
    for (uint16_t i=0;same && i<INT8_LANE;++i) {
        same=place.is_valid_element(i) && gathered.is_valid_element(i) && in_place.is_valid_element(i);
        const auto a=place.get_multidimensional_index(i);
        const auto b=gathered.get_multidimensional_index(i);
        const auto c=in_place.get_multidimensional_index(i);
        same=same && a[0]==b[0] && a[1]==b[1] && a[0]==c[0] && a[1]==c[1];
    }
    status[t]=same ? 1u : 0u;
}

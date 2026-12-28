#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void lwie_prefill_half_weight(device const uchar *src [[buffer(0)]],device half4 *dst [[buffer(1)]],
 constant uint4 &p [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    // `p.w` is the first row that this part of the tensor holds.
    const uint rows=p.x,blocks=p.y,layout=p.z,block=i/8+p.w*blocks,row=block/blocks,b=block%blocks,sub=i%8;
    const uint index=layout==2 ? (row/4*blocks+b)*4+row%4 : row*blocks+b;
    const device uchar *q=layout==0 ? src+index*34+2 : src+index*32;
    const device uchar *s=layout==0 ? src+index*34 : src+rows*blocks*32+index*2;
    const float d=float(as_type<half>(ushort(ushort(s[0])|ushort(s[1])<<8)));
    dst[i]=half4(float4(char4(*((device const packed_char4 *)(q+sub*4))))*d);
}

struct LwieDenseParameters {uint m,blocks,xs,ys,nt;};
template<int M,int N,int G>
static inline void prefill_half_project(device half *w, device half *x, device float *y,
                                       constant LwieDenseParameters &p, uint group) {
    const int k=p.blocks*32,m=p.m,n=p.nt*32,xs=p.xs,ys=p.ys;
    const uint row=group/(n/N)*M,pos=group%(n/N)*N;
    auto X=tensor(x,dextents<int,2>(k,n),array<int,2>{1,xs});
    auto W=tensor(w,dextents<int,2>(k,m),array<int,2>{1,k});
    auto Y=tensor(y,dextents<int,2>(m,n),array<int,2>{1,ys});
    auto A=X.slice(0,pos);
    auto B=W.slice(0,row);
    auto C=Y.slice(row,pos);
    matmul2d<matmul2d_descriptor(N,M,static_cast<int>(dynamic_extent),false,true,false),
             execution_simdgroups<G>> op;
    auto accum=op.template get_destination_cooperative_tensor<decltype(A),decltype(B),float>();
    op.run(A,B,accum);
    accum.store(C);
}

kernel void lwie_prefill_half_projection(device half *w [[buffer(0)]],device half *x [[buffer(1)]],
    device float *y [[buffer(2)]],constant LwieDenseParameters &p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]]) {
    prefill_half_project<64,32,4>(w,x,y,p,group);
}

kernel void lwie_prefill_half_tile64(device half *w [[buffer(0)]],device half *x [[buffer(1)]],
    device float *y [[buffer(2)]],constant LwieDenseParameters &p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]]) {
    prefill_half_project<64,64,2>(w,x,y,p,group);
}

kernel void lwie_prefill_half_tile128x32(device half *w [[buffer(0)]],device half *x [[buffer(1)]],
    device float *y [[buffer(2)]],constant LwieDenseParameters &p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]]) {
    prefill_half_project<128,32,4>(w,x,y,p,group);
}

kernel void lwie_prefill_half_input(device const float4 *x [[buffer(0)]],device half4 *out [[buffer(1)]],constant uint4 &p [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    const uint k=p.x/4,xs=p.y/4;
    out[i]=half4(x[(i/k)*xs+i%k]);
}

using PrefillUpOperands = decltype(tensor(static_cast<device half *>(nullptr),
    dextents<int,2>(0,0),array<int,2>{1,0}).slice(0,0));
using PrefillUpOperation = matmul2d<matmul2d_descriptor(64,64,static_cast<int>(dynamic_extent),false,true,false),
                                  execution_simdgroups<2>>;

// Both destinations must place the same logical element at every
// corresponding thread-local index for the vectorized store.
template<typename Source,typename Destination>
static inline bool matching_cooperative_coordinates(const thread Source &src,
    const thread Destination &dst,uint lane) {
    if (src.get_capacity()!=dst.get_capacity()) return false;
    for (uint16_t i=0;i<src.get_capacity();++i) {
        const bool valid=src.is_valid_element(i);
        if (valid!=dst.is_valid_element(i)) return false;
        if (!valid) continue;
        const auto xy=src.get_multidimensional_index(i);
        auto dst_xy=dst.get_multidimensional_index(i);
#ifdef LWIE_TEST_UP_LAYOUT_MISMATCH
        if (lane==17 && i==0) dst_xy[0]+=1;
#endif
        if (xy[0]!=dst_xy[0] || xy[1]!=dst_xy[1]) return false;
    }
    return true;
}

kernel void lwie_prefill_half_up_layout(device uint *valid [[buffer(0)]],
    uint lane [[thread_index_in_threadgroup]]) {
    PrefillUpOperation op;
    auto fp32=op.get_destination_cooperative_tensor<PrefillUpOperands,PrefillUpOperands,float>();
    auto fp16=op.get_destination_cooperative_tensor<PrefillUpOperands,PrefillUpOperands,half>();
    valid[lane]=uint(matching_cooperative_coordinates(fp32,fp16,lane));
}

static inline half prefill_half_up_result(float g,float up) {
    const float t=exp(-abs(g));
    return half(((g>=0?g:g*t)/(1+t))*up);
}

// Keep the FP32 gate expression until the single conversion at the
// down input. The scalar store uses the accumulator's coordinates.
template<bool Cooperative>
static inline void prefill_half_up(device half *w,device half *x,device const float *gate,device half *y,
    constant LwieDenseParameters &p,uint group) {
    const int k=p.blocks*32,m=p.m,n=p.nt*32,xs=p.xs,ys=p.ys;
    const uint row=group/(n/64)*64,pos=group%(n/64)*64;
    auto X=tensor(x,dextents<int,2>(k,n),array<int,2>{1,xs});
    auto W=tensor(w,dextents<int,2>(k,m),array<int,2>{1,k});
    auto A=X.slice(0,pos);
    auto B=W.slice(0,row);
    PrefillUpOperation op;
    auto accum=op.get_destination_cooperative_tensor<PrefillUpOperands,PrefillUpOperands,float>();
    op.run(A,B,accum);
    if constexpr (Cooperative) {
        auto result=op.get_destination_cooperative_tensor<PrefillUpOperands,PrefillUpOperands,half>();
        #pragma unroll
        for (uint16_t i=0;i<accum.get_capacity();++i) {
            if (!accum.is_valid_element(i)) continue;
            const auto xy=accum.get_multidimensional_index(i);
            const uint idx=(pos+xy[1])*ys+row+xy[0];
            result[i]=prefill_half_up_result(gate[idx],accum[i]);
        }
        auto Y=tensor(y,dextents<int,2>(m,n),array<int,2>{1,ys});
        auto C=Y.slice(row,pos);
        result.store(C);
    } else {
        #pragma unroll
        for (uint16_t i=0;i<accum.get_capacity();++i) {
            if (!accum.is_valid_element(i)) continue;
            const auto xy=accum.get_multidimensional_index(i);
            const uint idx=(pos+xy[1])*ys+row+xy[0];
            y[idx]=prefill_half_up_result(gate[idx],accum[i]);
        }
    }
}

kernel void lwie_prefill_half_up(device half *w [[buffer(0)]],device half *x [[buffer(1)]],
    device const float *gate [[buffer(2)]],device half *y [[buffer(3)]],
    constant LwieDenseParameters &p [[buffer(4)]],uint group [[threadgroup_position_in_grid]]) {
    prefill_half_up<true>(w,x,gate,y,p,group);
}

kernel void lwie_prefill_half_up_scalar(device half *w [[buffer(0)]],device half *x [[buffer(1)]],
    device const float *gate [[buffer(2)]],device half *y [[buffer(3)]],
    constant LwieDenseParameters &p [[buffer(4)]],uint group [[threadgroup_position_in_grid]]) {
    prefill_half_up<false>(w,x,gate,y,p,group);
}

// Each SIMD group owns two adjacent rows of one recurrent head. The
// rows reuse query, key and gate loads but keep separate FP32 state.
kernel void lwie_prefill_half_delta_two(device const float *qkv [[buffer(0)]],device const float2 *gates [[buffer(1)]],
 device float *state [[buffer(2)]],device float *out [[buffer(3)]],constant uint &width [[buffer(4)]],
 uint group [[threadgroup_position_in_grid]],uint slice [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    const uint first=(group*4+slice)*2, head=first/128, q_base=(head%16)*128, k_base=q_base+2048;
    float s0[4],s1[4];
    #pragma unroll
    for(uint part=0;part<4;++part) {
      const uint col=lane+part*32;
      s0[part]=state[first*128+col];
      s1[part]=state[(first+1)*128+col];
    }
    for(uint i=0;i<width;++i) {
      device const float *qkv_i=qkv+i*8192;
      const float2 gate=gates[i*32+head];
      float k[4], prediction0=0.f,prediction1=0.f;
      #pragma unroll
      for(uint part=0;part<4;++part) {
        const uint col=lane+part*32;
        s0[part]*=gate.x;s1[part]*=gate.x;
        k[part]=qkv_i[k_base+col];
        prediction0=fma(s0[part],k[part],prediction0);
        prediction1=fma(s1[part],k[part],prediction1);
      }
      const float d0=(qkv_i[4096+first]-simd_sum(prediction0))*gate.y;
      const float d1=(qkv_i[4096+first+1]-simd_sum(prediction1))*gate.y;
      float p0=0.f,p1=0.f;
      #pragma unroll
      for(uint part=0;part<4;++part) {
        const float q=qkv_i[q_base+lane+part*32];
        s0[part]=fma(k[part],d0,s0[part]);s1[part]=fma(k[part],d1,s1[part]);
        p0=fma(s0[part],q,p0);p1=fma(s1[part],q,p1);
      }
      const float out0=simd_sum(p0)*rsqrt(128.f),out1=simd_sum(p1)*rsqrt(128.f);
      if(lane==0) {out[i*4096+first]=out0;out[i*4096+first+1]=out1;}
    }
    #pragma unroll
    for(uint part=0;part<4;++part) {
      const uint col=lane+part*32;
      state[first*128+col]=s0[part];
      state[(first+1)*128+col]=s1[part];
    }
}

// First-layer projection inputs share the normalized row for each token.
kernel void lwie_prefill_dictionary_inputs(device const float4 *dense [[buffer(0)]],device half4 *x [[buffer(1)]],
    constant ushort *first [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    constexpr uint vecs=4096/4;
    x[i]=half4(dense[uint(first[i/vecs])*vecs+i%vecs]);
}

kernel void lwie_prefill_dictionary_scatter(device const uint4 *packed_qkv [[buffer(0)]],device const uint4 *packed_z [[buffer(1)]],
    device uint4 *qkv [[buffer(2)]],device uint4 *z [[buffer(3)]],
    constant ushort *inverse [[buffer(4)]],uint i [[thread_position_in_grid]]) {
    constexpr uint qkv_vecs=8192/4,z_vecs=4096/4,stride=qkv_vecs+z_vecs;
    const uint row=i/stride,column=i%stride;
    const uint packed_row=inverse[row];
    if (column<qkv_vecs) qkv[row*qkv_vecs+column]=packed_qkv[packed_row*qkv_vecs+column];
    else z[row*z_vecs+column-qkv_vecs]=packed_z[packed_row*z_vecs+column-qkv_vecs];
}

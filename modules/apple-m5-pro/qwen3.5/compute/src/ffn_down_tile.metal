#include <metal_stdlib>
using namespace metal;

// Specialized for the OmniCoder-9B FFN down projection (4096 × 12288).
inline float lwie_down_dot_loaded(uint2 v, float4 f, float4 g) {
    const char4 a = as_type<char4>(v.x), b = as_type<char4>(v.y);
    float sum = fma(float(a.x), f.x, 0.0f);
    sum = fma(float(a.y), f.y, sum);
    sum = fma(float(a.z), f.z, sum);
    sum = fma(float(a.w), f.w, sum);
    sum = fma(float(b.x), g.x, sum);
    sum = fma(float(b.y), g.y, sum);
    sum = fma(float(b.z), g.z, sum);
    return fma(float(b.w), g.w, sum);
}

inline void lwie_down_reuse(device const uint2 *q, device const float4 *x, device float *out,
    uint group, uint sg, uint lane) {
    // All four subgroups keep the previous group of four adjacent weight rows
    // co-located. Four groups of rows reuse the loaded float4 pair.
    const uint g = group * 4;
    const uint stripe = lane & 3;
    device const ushort *scales = reinterpret_cast<device const ushort *>(q + 4096 * 384 * 4);
    float acc[4] = {};
    for (uint b = lane >> 2; b < 384; b += 8) {
        const float4 f=x[b*8+stripe*2], h=x[b*8+stripe*2+1];
        #pragma unroll
        for (uint i=0;i<4;i++) {
            const uint base = ((g+i) * 384+b) * 4+sg;
            const float dot=lwie_down_dot_loaded(q[base*4+stripe],f,h);
            acc[i]=fma(dot,float(as_type<half>(scales[base])),acc[i]);
        }
    }
    #pragma unroll
    for (uint i=0;i<4;i++) {
        const float score=simd_sum(acc[i]);
        if (lane==0) out[(g+i)*4+sg]=score;
    }
}
kernel void lwie_ffn_down_tile(device const uint2 *q [[buffer(0)]],device const float4 *x [[buffer(1)]],device float *out [[buffer(2)]],
    uint group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    lwie_down_reuse(q,x,out,group,sg,lane);
}

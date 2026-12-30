#include <metal_stdlib>
using namespace metal;

// A SIMD group keeps eight rows of one recurrent head, four lanes a row and 32
// elements a lane. A lane owns the columns that eight lanes of the four-row kernel
// own, and adds their sums in the order of simd_sum's butterfly: distances 1, 2
// and 4 inside the lane, then 8 and 16 between the lanes of the row. The compiler
// must not reorder them.
inline float across_row(float4 a, float4 b) {
    #pragma clang fp reassociate(off)
    const float low = (a.x + a.y) + (a.z + a.w), high = (b.x + b.y) + (b.z + b.w);
    const float inside = low + high;
    const float pair = inside + simd_shuffle_xor(inside, 1);
    return pair + simd_shuffle_xor(pair, 2);
}

kernel void lwie_prefill_delta_eight(device const float *qkv [[buffer(0)]],
    device const float2 *gates [[buffer(1)]], device float *state [[buffer(2)]],
    device float *out [[buffer(3)]], constant uint &width [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]], uint slice [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    #pragma clang fp reassociate(off)
    const uint row = (group * 4 + slice) * 8 + lane / 4, head = row / 128, own = lane % 4 * 8;
    const uint q_base = (head % 16) * 128 + own, k_base = q_base + 2048;
    device float *home = state + row * 128 + own;
    float4 s[4][2];
    #pragma unroll
    for (uint part = 0; part < 4; ++part) {
        #pragma unroll
        for (uint h = 0; h < 2; ++h) s[part][h] = *(device const float4 *)(home + part * 32 + h * 4);
    }
    for (uint i = 0; i < width; ++i) {
        device const float *qkv_i = qkv + i * 8192;
        const float2 gate = gates[i * 32 + head];
        float4 k[4][2], sums[2] = {0, 0};
        #pragma unroll
        for (uint part = 0; part < 4; ++part) {
            #pragma unroll
            for (uint h = 0; h < 2; ++h) {
                k[part][h] = *(device const float4 *)(qkv_i + k_base + part * 32 + h * 4);
                s[part][h] *= gate.x;
                sums[h] = fma(s[part][h], k[part][h], sums[h]);
            }
        }
        const float d = (qkv_i[4096 + row] - across_row(sums[0], sums[1])) * gate.y;
        sums[0] = 0; sums[1] = 0;
        #pragma unroll
        for (uint part = 0; part < 4; ++part) {
            #pragma unroll
            for (uint h = 0; h < 2; ++h) {
                const float4 q = *(device const float4 *)(qkv_i + q_base + part * 32 + h * 4);
                s[part][h] = fma(k[part][h], float4(d), s[part][h]);
                sums[h] = fma(s[part][h], q, sums[h]);
            }
        }
        const float result = across_row(sums[0], sums[1]) * rsqrt(128.f);
        if (lane % 4 == 0) out[i * 4096 + row] = result;
    }
    #pragma unroll
    for (uint part = 0; part < 4; ++part) {
        #pragma unroll
        for (uint h = 0; h < 2; ++h) *(device float4 *)(home + part * 32 + h * 4) = s[part][h];
    }
}

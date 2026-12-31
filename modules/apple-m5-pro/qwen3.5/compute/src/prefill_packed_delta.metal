#include <metal_stdlib>
using namespace metal;

// The recurrence of `prefill_half_delta_four.metal` with eight value rows in a SIMD
// group, which share what it reads of q and k. The four elements that a lane reads of
// each lie side by side, where the packed form of the input kernel wrote them. A row
// keeps its 32 lanes, so every sum has the same order and the same bits.
kernel void lwie_prefill_packed_delta(device const float *qkv [[buffer(0)]],
    device const float2 *gates [[buffer(1)]], device float *state [[buffer(2)]],
    device float *out [[buffer(3)]], constant uint &width [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]], uint slice [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint first = (group * 4 + slice) * 8, head = first / 128;
    const uint q_at = (head % 16) * 128 + lane * 4, k_at = q_at + 2048;
    float s[8][4];
    #pragma unroll
    for (uint part = 0; part < 4; ++part)
        #pragma unroll
        for (uint r = 0; r < 8; ++r) s[r][part] = state[(first + r) * 128 + lane + part * 32];
    for (uint i = 0; i < width; ++i) {
        device const float *qkv_i = qkv + i * 8192;
        const float2 gate = gates[i * 32 + head];
        const float4 k = *(device const float4 *)(qkv_i + k_at);
        const float4 q = *(device const float4 *)(qkv_i + q_at);
        float prediction[8], d[8], p[8];
        #pragma unroll
        for (uint r = 0; r < 8; ++r) { prediction[r] = 0; p[r] = 0; }
        #pragma unroll
        for (uint part = 0; part < 4; ++part)
            #pragma unroll
            for (uint r = 0; r < 8; ++r) {
                s[r][part] *= gate.x;
                prediction[r] = fma(s[r][part], k[part], prediction[r]);
            }
        #pragma unroll
        for (uint r = 0; r < 8; ++r) d[r] = (qkv_i[4096 + first + r] - simd_sum(prediction[r])) * gate.y;
        #pragma unroll
        for (uint part = 0; part < 4; ++part)
            #pragma unroll
            for (uint r = 0; r < 8; ++r) {
                s[r][part] = fma(k[part], d[r], s[r][part]);
                p[r] = fma(s[r][part], q[part], p[r]);
            }
        #pragma unroll
        for (uint r = 0; r < 8; ++r) {
            const float result = simd_sum(p[r]) * rsqrt(128.f);
            if (lane == 0) out[i * 4096 + first + r] = result;
        }
    }
    #pragma unroll
    for (uint part = 0; part < 4; ++part)
        #pragma unroll
        for (uint r = 0; r < 8; ++r) state[(first + r) * 128 + lane + part * 32] = s[r][part];
}

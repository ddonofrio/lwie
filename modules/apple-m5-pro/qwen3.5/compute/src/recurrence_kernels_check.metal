#include <metal_stdlib>
using namespace metal;

// The recurrence of `prefill_half_delta_four.metal` with other shapes. A SIMD group
// keeps ROWS value rows, GROUPS of them share a threadgroup, and with PACKED the four
// elements that a lane reads of q and k lie side by side.
#if PACKED
#define AT(base, part) ((base) + lane * 4 + (part))
#else
#define AT(base, part) ((base) + lane + (part) * 32)
#endif

kernel void lwie_recurrence_trial(device const float *qkv [[buffer(0)]],
    device const float2 *gates [[buffer(1)]], device float *state [[buffer(2)]],
    device float *out [[buffer(3)]], constant uint &width [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]], uint slice [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint first = (group * GROUPS + slice) * ROWS, head = first / 128;
    const uint q_base = (head % 16) * 128, k_base = q_base + 2048;
    float s[ROWS][4];
    #pragma unroll
    for (uint part = 0; part < 4; ++part)
        #pragma unroll
        for (uint r = 0; r < ROWS; ++r) s[r][part] = state[(first + r) * 128 + lane + part * 32];
    for (uint i = 0; i < width; ++i) {
        device const float *qkv_i = qkv + i * 8192;
        const float2 gate = gates[i * 32 + head];
#if PACKED
        const float4 k = *(device const float4 *)(qkv_i + AT(k_base, 0));
        const float4 q = *(device const float4 *)(qkv_i + AT(q_base, 0));
#else
        float k[4], q[4];
        #pragma unroll
        for (uint part = 0; part < 4; ++part) { k[part] = qkv_i[AT(k_base, part)]; q[part] = qkv_i[AT(q_base, part)]; }
#endif
        float prediction[ROWS], d[ROWS], p[ROWS];
        #pragma unroll
        for (uint r = 0; r < ROWS; ++r) { prediction[r] = 0; p[r] = 0; }
        #pragma unroll
        for (uint part = 0; part < 4; ++part)
            #pragma unroll
            for (uint r = 0; r < ROWS; ++r) {
                s[r][part] *= gate.x;
                prediction[r] = fma(s[r][part], k[part], prediction[r]);
            }
        #pragma unroll
        for (uint r = 0; r < ROWS; ++r) d[r] = (qkv_i[4096 + first + r] - simd_sum(prediction[r])) * gate.y;
        #pragma unroll
        for (uint part = 0; part < 4; ++part)
            #pragma unroll
            for (uint r = 0; r < ROWS; ++r) {
                s[r][part] = fma(k[part], d[r], s[r][part]);
                p[r] = fma(s[r][part], q[part], p[r]);
            }
        #pragma unroll
        for (uint r = 0; r < ROWS; ++r) {
            const float result = simd_sum(p[r]) * rsqrt(128.f);
            if (lane == 0) out[i * 4096 + first + r] = result;
        }
    }
    #pragma unroll
    for (uint part = 0; part < 4; ++part)
        #pragma unroll
        for (uint r = 0; r < ROWS; ++r) state[(first + r) * 128 + lane + part * 32] = s[r][part];
}

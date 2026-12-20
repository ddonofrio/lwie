#include <metal_stdlib>
using namespace metal;

// 20 SIMD32 groups: 16 interleaved query/gate heads, then 4 key heads.
// Bind key_slot at the current slot's byte offset in the cache buffer.
// V is projected directly into its cache slot and needs no preparation.
kernel void lwie_attention_inputs(
    device float *query_gate [[buffer(0)]],
    device float *key_slot [[buffer(1)]],
    device const float *query_norm [[buffer(2)]],
    device const float *key_norm [[buffer(3)]],
    constant float2 *rotation [[buffer(4)]],
    constant float &epsilon [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const bool key = group >= 16;
    device float *head = key ? key_slot + (group - 16) * 256 : query_gate + group * 512;
    device const float *weight = key ? key_norm : query_norm;
    float values[8];
    float sum = 0.0f;
    for (uint part = 0; part < 8; ++part) {
        const float x = head[lane + part * 32];
        values[part] = x;
        sum = fma(x, x, sum);
    }
    const float r = rsqrt(simd_sum(sum) * (1.0f / 256.0f) + epsilon);
    for (uint part = 0; part < 8; ++part) {
        values[part] = (values[part] * r) * weight[lane + part * 32];
    }
    // Rotate channels [0,32) with [32,64); leave the other 192 untouched
    // by RoPE. The query gate never participates in normalization or RoPE.
    const float2 cs = rotation[lane];
    const float a = values[0];
    const float b = values[1];
    values[0] = fma(a, cs.x, -b * cs.y);
    values[1] = fma(a, cs.y, b * cs.x);
    for (uint part = 0; part < 8; ++part) {
        head[lane + part * 32] = values[part];
    }
}

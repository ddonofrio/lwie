#include <metal_stdlib>
using namespace metal;

// One token, 32 value heads, 16 query/key heads, 128 channels per head.
// qkv contains separate consecutive Q, K, and V regions; Q and K are normalized.
// State [head][value channel][key channel] is read and written in place.
// Launch 1024 threadgroups of 128 threads, with execution width 32.
kernel void lwie_delta_step(
    device const float *qkv [[buffer(0)]],
    device const float2 *gates [[buffer(1)]],
    device float *state [[buffer(2)]],
    device float *out [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint slice [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = group * 4 + slice;
    const uint head = row / 128;
    const uint qk_head = head % 16;
    const uint q_base = qk_head * 128;
    const uint k_base = q_base + 16 * 128;
    const uint s_base = row * 128;
    const float2 gate = gates[head];
    float s[4], k[4];
    float prediction = 0.0f;

    // Retain the decayed state in registers through the reduction.
    for (uint part = 0; part < 4; ++part) {
        const uint col = lane + part * 32;
        s[part] = state[s_base + col] * gate.x;
        k[part] = qkv[k_base + col];
        prediction = fma(s[part], k[part], prediction);
    }
    const float recalled = simd_sum(prediction);
    const float delta = (qkv[32 * 128 + row] - recalled) * gate.y;

    float projected = 0.0f;
    for (uint part = 0; part < 4; ++part) {
        const uint col = lane + part * 32;
        const float updated = fma(k[part], delta, s[part]);
        state[s_base + col] = updated;
        projected = fma(updated, qkv[q_base + col], projected);
    }
    const float result = simd_sum(projected) * rsqrt(128.0f);
    if (lane == 0) {
        out[row] = result;
    }
}

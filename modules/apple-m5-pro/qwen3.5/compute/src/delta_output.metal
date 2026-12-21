#include <metal_stdlib>
using namespace metal;

// 32 threadgroups of one SIMD32. One group owns a 128-channel value head.
// No device-memory round trip between normalization and SiLU gating.
kernel void lwie_delta_output(
    device float *output [[buffer(0)]],
    device const float *z [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    constant float &epsilon [[buffer(3)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint base = head * 128 + lane;
    float values[4];
    float sum = 0.0f;
    for (uint part = 0; part < 4; ++part) {
        const float v = output[base + part * 32];
        values[part] = v;
        sum = fma(v, v, sum);
    }
    const float scale = rsqrt(simd_sum(sum) * (1.0f / 128.0f) + epsilon);
    for (uint part = 0; part < 4; ++part) {
        const uint col = lane + part * 32;
        const float gate = z[head * 128 + col];
        const float t = exp(-abs(gate));
        const float silu = (gate >= 0.0f ? gate : gate * t) / (1.0f + t);
        output[head * 128 + col] = ((values[part] * scale) * weights[col]) * silu;
    }
}

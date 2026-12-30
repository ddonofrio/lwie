#include <metal_stdlib>
using namespace metal;

// Two kernels that write the FP16 input of the next product themselves. They
// keep the arithmetic of `lwie_prefill_rms` and `lwie_prefill_delta_output`.

// The norm before a mixer. `normalized` may be `residual`: a thread reads its
// columns before it writes the same ones. The rank projections read FP32.
kernel void lwie_prefill_staged_norm(
    device float *hidden [[buffer(0)]],
    device const float *residual [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device float *normalized [[buffer(3)]],
    device half *staged [[buffer(4)]],
    constant float &epsilon [[buffer(5)]],
    uint position [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    hidden += position * 4096; residual += position * 4096;
    normalized += position * 4096; staged += position * 4096;
    float local[16];
    float sum = 0.0f;
    for (uint part = 0; part < 16; ++part) {
        const uint col = tid + part * 256;
        const float v = hidden[col] + residual[col];
        hidden[col] = v;
        local[part] = v;
        sum = fma(v, v, sum);
    }

    threadgroup float partial[8];
    threadgroup float scale;
    const float subtotal = simd_sum(sum);
    if (lane == 0) partial[simd_group] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
        const float total = simd_sum(lane < 8 ? partial[lane] : 0.0f);
        if (lane == 0) scale = rsqrt(total * (1.0f / 4096.0f) + epsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint part = 0; part < 16; ++part) {
        const uint col = tid + part * 256;
        const float value = (local[part] * scale) * weights[col];
        normalized[col] = value;
        staged[col] = half(value);
    }
}

// The gated output of the recurrence. Only its product reads it, so no FP32
// copy remains.
kernel void lwie_prefill_staged_output(
    device const float *mixed [[buffer(0)]],
    device const float *z [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device half *staged [[buffer(3)]],
    constant float &epsilon [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint base = group * 128 + lane;
    float values[4];
    float sum = 0.0f;
    for (uint part = 0; part < 4; ++part) {
        const float v = mixed[base + part * 32];
        values[part] = v;
        sum = fma(v, v, sum);
    }
    const float scale = rsqrt(simd_sum(sum) * (1.0f / 128.0f) + epsilon);
    for (uint part = 0; part < 4; ++part) {
        const float gate = z[base + part * 32];
        const float t = exp(-abs(gate));
        const float silu = (gate >= 0.0f ? gate : gate * t) / (1.0f + t);
        staged[base + part * 32] = half(((values[part] * scale) * weights[lane + part * 32]) * silu);
    }
}

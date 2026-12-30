#include <metal_stdlib>
using namespace metal;

// Kernels that write the FP16 input of the next product themselves. They keep
// the arithmetic of `lwie_prefill_rms` and `lwie_prefill_delta_output`.

// One position's norm. `Add` adds the residual first, which the product has
// otherwise done. `Dense` also keeps the norm in FP32. `normalized` may be
// `residual`: a thread reads its columns before it writes the same ones.
template<bool Add, bool Dense>
static inline void prefill_staged_norm(device float *hidden, device const float *residual, device const float *weights,
    device float *normalized, device half *staged, float epsilon, threadgroup float *partial, threadgroup float &scale,
    uint tid, uint simd_group, uint lane) {
    float local[16];
    float sum = 0.0f;
    for (uint part = 0; part < 16; ++part) {
        const uint col = tid + part * 256;
        float v = hidden[col];
        if (Add) {
            v += residual[col];
            hidden[col] = v;
        }
        local[part] = v;
        sum = fma(v, v, sum);
    }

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
        if (Dense) normalized[col] = value;
        staged[col] = half(value);
    }
}

// The norm before a mixer. The rank projections read it in FP32.
kernel void lwie_prefill_staged_norm(device float *hidden [[buffer(0)]], device const float *residual [[buffer(1)]],
    device const float *weights [[buffer(2)]], device float *normalized [[buffer(3)]], device half *staged [[buffer(4)]],
    constant float &epsilon [[buffer(5)]], uint position [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[8];
    threadgroup float scale;
    const uint at = position * 4096;
    prefill_staged_norm<true, true>(hidden + at, residual + at, weights, normalized + at, staged + at, epsilon,
        partial, scale, tid, simd_group, lane);
}

kernel void lwie_prefill_added_norm(device float *hidden [[buffer(0)]], device const float *weights [[buffer(1)]],
    device float *normalized [[buffer(2)]], device half *staged [[buffer(3)]],
    constant float &epsilon [[buffer(4)]], uint position [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[8];
    threadgroup float scale;
    const uint at = position * 4096;
    prefill_staged_norm<false, true>(hidden + at, hidden + at, weights, normalized + at, staged + at, epsilon,
        partial, scale, tid, simd_group, lane);
}

// The norm before the feed-forward products, which read only the FP16 copy.
kernel void lwie_prefill_added_ffn_norm(device float *hidden [[buffer(0)]], device const float *weights [[buffer(1)]],
    device half *staged [[buffer(2)]],
    constant float &epsilon [[buffer(3)]], uint position [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd_group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[8];
    threadgroup float scale;
    const uint at = position * 4096;
    prefill_staged_norm<false, false>(hidden + at, hidden + at, weights, hidden + at, staged + at, epsilon,
        partial, scale, tid, simd_group, lane);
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

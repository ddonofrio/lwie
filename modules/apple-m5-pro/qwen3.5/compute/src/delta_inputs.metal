#include <metal_stdlib>
using namespace metal;

// 32 threadgroups of one SIMD32: normalize 16 Q and 16 K heads in place
// and produce one (decay, beta) pair per value head. The V region is untouched.
kernel void lwie_delta_inputs(
    device float *qkv [[buffer(0)]],
    device const float *alpha [[buffer(1)]],
    device const float *beta_logits [[buffer(2)]],
    device const float *dt_bias [[buffer(3)]],
    device const float *a [[buffer(4)]],
    device float2 *gates [[buffer(5)]],
    constant float &epsilon [[buffer(6)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint base = head * 128 + lane;
    const float x0 = qkv[base];
    const float x1 = qkv[base + 32];
    const float x2 = qkv[base + 64];
    const float x3 = qkv[base + 96];
    const float squared = simd_sum(fma(x0, x0, fma(x1, x1, fma(x2, x2, x3 * x3))));
    const float scale = rsqrt(squared + epsilon);
    qkv[base] = x0 * scale;
    qkv[base + 32] = x1 * scale;
    qkv[base + 64] = x2 * scale;
    qkv[base + 96] = x3 * scale;

    if (lane == 0) {
        const float x = alpha[head] + dt_bias[head];
        const float e = exp(-abs(x));
        // Preserve the tail when 1 + e rounds to one in FP32.
        const float correction = e < 0.000244140625f
            ? fma(-0.5f * e, e, e)
            : precise::log(1.0f + e);
        const float softplus = max(x, 0.0f) + correction;
        const float b = beta_logits[head];
        const float t = exp(-abs(b));
        const float beta = (b >= 0.0f ? 1.0f : t) / (1.0f + t);
        gates[head] = float2(exp(softplus * a[head]), beta);
    }
}

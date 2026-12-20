#include <metal_stdlib>
using namespace metal;

// One 256-thread group owns the complete 4096-element vector. Each thread
// keeps its 16 post-residual values in thread-local storage across reduction.
struct LwieResidualRmsParams { float epsilon; uint add_residual; };

kernel void lwie_residual_rms(
    device float *hidden [[buffer(0)]],
    device const float *residual [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device float *normalized [[buffer(3)]],
    constant LwieResidualRmsParams &params [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    float local[16];
    float sum = 0.0f;
    const bool add = params.add_residual != 0;
    for (uint part = 0; part < 16; ++part) {
        const uint col = tid + part * 256;
        float v = hidden[col];
        if (add) {
            v += residual[col];
            hidden[col] = v;
        }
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
        if (lane == 0) scale = rsqrt(total * (1.0f / 4096.0f) + params.epsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint part = 0; part < 16; ++part) {
        const uint col = tid + part * 256;
        normalized[col] = (local[part] * scale) * weights[col];
    }
}

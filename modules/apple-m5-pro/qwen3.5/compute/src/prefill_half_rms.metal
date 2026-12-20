// The full-block FFN input needs only half X after the mixer. Keep the
// residual and the RMS reduction in the ordinary FP32 order.
kernel void lwie_prefill_half_ffn_rms(
    device float *hidden [[buffer(0)]],
    device const float *residual [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device half *normalized [[buffer(3)]],
    constant float &epsilon [[buffer(4)]],
    uint position [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    hidden+=position*4096; residual+=position*4096; normalized+=position*4096;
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
        normalized[col] = half((local[part] * scale) * weights[col]);
    }
}

kernel void lwie_prefill_half_delta_four(device const float *qkv [[buffer(0)]],
    device const float2 *gates [[buffer(1)]], device float *state [[buffer(2)]],
    device float *out [[buffer(3)]], constant uint &width [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]], uint slice [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint first = (group * 4 + slice) * 4, head = first / 128;
    const uint q_base = (head % 16) * 128, k_base = q_base + 2048;
    float s[4][4];
    #pragma unroll
    for (uint part = 0; part < 4; ++part) {
        const uint col = lane + part * 32;
        #pragma unroll
        for (uint r = 0; r < 4; ++r) s[r][part] = state[(first + r) * 128 + col];
    }
    for (uint i = 0; i < width; ++i) {
        device const float *qkv_i = qkv + i * 8192;
        const float2 gate = gates[i * 32 + head];
        float k[4], prediction[4] = {0, 0, 0, 0};
        #pragma unroll
        for (uint part = 0; part < 4; ++part) {
            const uint col = lane + part * 32;
            k[part] = qkv_i[k_base + col];
            #pragma unroll
            for (uint r = 0; r < 4; ++r) {
                s[r][part] *= gate.x;
                prediction[r] = fma(s[r][part], k[part], prediction[r]);
            }
        }
        float d[4];
        #pragma unroll
        for (uint r = 0; r < 4; ++r)
            d[r] = (qkv_i[4096 + first + r] - simd_sum(prediction[r])) * gate.y;
        float p[4] = {0, 0, 0, 0};
        #pragma unroll
        for (uint part = 0; part < 4; ++part) {
            const float q = qkv_i[q_base + lane + part * 32];
            #pragma unroll
            for (uint r = 0; r < 4; ++r) {
                s[r][part] = fma(k[part], d[r], s[r][part]);
                p[r] = fma(s[r][part], q, p[r]);
            }
        }
        #pragma unroll
        for (uint r = 0; r < 4; ++r) {
            const float result = simd_sum(p[r]) * rsqrt(128.f);
            if (lane == 0) out[i * 4096 + first + r] = result;
        }
    }
    #pragma unroll
    for (uint part = 0; part < 4; ++part) {
        const uint col = lane + part * 32;
        #pragma unroll
        for (uint r = 0; r < 4; ++r) state[(first + r) * 128 + col] = s[r][part];
    }
}

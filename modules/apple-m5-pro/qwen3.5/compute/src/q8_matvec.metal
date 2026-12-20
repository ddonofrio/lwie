#include <metal_stdlib>
using namespace metal;

struct Q8MatVecParams {
    uint rows;
    uint blocks;
};

// One SIMD32 owns a row. Its four-lane subgroups cover eight Q8_0
// blocks per iteration, applying each scale once to an eight-value subdot.
kernel void lwie_q8_matvec(
    device const uchar *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant Q8MatVecParams &params [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = group * 4 + simd_group;
    if (row >= params.rows) {
        return;
    }
    const ulong row_base = ulong(row) * ulong(params.blocks) * 34;
    float sum = 0.0f;
    const uint chunk = (lane & 3u) * 8;
    for (uint block = lane >> 2; block < params.blocks; block += 8) {
        const ulong start = row_base + ulong(block) * 34;
        const ushort raw = ushort(ushort(weights[start]) | (ushort(weights[start + 1]) << 8));
        float dot = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            const float quant = float(as_type<char>(weights[start + 2 + chunk + i]));
            dot = fma(quant, input[ulong(block) * 32 + chunk + i], dot);
        }
        sum = fma(dot, float(as_type<half>(raw)), sum);
    }
    const float result = simd_sum(sum);
    if (lane == 0) {
        output[row] = result;
    }
}

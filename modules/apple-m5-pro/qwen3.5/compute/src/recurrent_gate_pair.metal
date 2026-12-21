#include <metal_stdlib>
using namespace metal;

kernel void lwie_recurrent_gate_pair(
    device const uchar *alpha [[buffer(0)]],
    device const uchar *beta [[buffer(1)]],
    device const float *input [[buffer(2)]],
    device float *alpha_out [[buffer(3)]],
    device float *beta_out [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // Each half of the grid computes one of the two independent rank-32 projections.
    const bool is_beta = group >= 8;
    const uint row = (group & 7) * 4 + simd_group;
    device const uchar *weights = is_beta ? beta : alpha;
    device float *output = is_beta ? beta_out : alpha_out;
    const ulong row_base = ulong(row) * 128 * 34;
    float sum = 0.0f;
    const uint chunk = (lane & 3u) * 8;
    for (uint block = lane >> 2; block < 128; block += 8) {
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

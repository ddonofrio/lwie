#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// The scores of the 256 routed experts for the rows of a prompt chunk, as exact as
// sums in FP32. rows.metal has the first form of this product, which reads 72 KB
// for every 16,384 products, and still scores the shared expert.
//
// The matrix units of the M5 multiply. Each run of 64 inputs has a sum of its own,
// and those sums are added at its end: in one sum over all inputs, each addition
// after a large product would lose the bits below it.

constant constexpr uint WIDTH = 2048, EXPERT_COUNT = 256, SCORES = EXPERT_COUNT + 1, SET = 16, SETS = 4, TILE = SETS * SET;
constant constexpr uint RUN = 64;

template <typename T>
using Operand = remove_addrspace_t<T>;

struct Pass {
    uint count;
    // Powers of two that bring the largest weight and row value near the largest
    // FP16 value, and the inverse of both.
    float weights, rows, back;
};

// A value as the sum of two FP16 values, exact to 2^-24 of it. The matrix units
// take no FP32. Of the four products of two such values, the one of both small
// parts is below the rounding of FP32 and is left out.
struct Halves {
    half4 large, small;
};

inline Halves halves(float4 value) {
    const half4 large = half4(value);
    return {large, half4(value - float4(large))};
}

constant constexpr uint STEP = 16, STEPS = RUN / STEP, HELD = 16;
constant constexpr auto MATMUL = matmul2d_descriptor(SET, 32, STEP, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);

// As in dense_product.metal.
inline uint2 matrix_place(uint lane) {
    return uint2(((lane >> 3) & 1) * 8 + (lane & 1) * 4, ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
}

// Eight SIMD groups multiply TILE rows by 32 experts each.
kernel void lwie_prompt_route_tiles(device const float4 *router [[buffer(0)]],
                                    device const float4 *rows [[buffer(1)]],
                                    device float *scores [[buffer(2)]],
                                    constant Pass &pass [[buffer(3)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const uint first_row = group * TILE, first = simd * 32, sets = min(uint(SETS), (pass.count - first_row + SET - 1) / SET);
    const uint2 at = matrix_place(lane);
    matmul2d<MATMUL, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto sums = op.template get_destination_cooperative_tensor<Operand<decltype(left)>, Operand<decltype(right)>, float>();
    float totals[SETS][HELD];
#pragma unroll
    for (uint t = 0; t < SETS; ++t)
#pragma unroll
        for (uint e = 0; e < HELD; ++e) totals[t][e] = 0.0f;

    for (uint run = 0; run < WIDTH / RUN; ++run) {
        Halves weights[STEPS][4];
#pragma unroll
        for (uint s = 0; s < STEPS; ++s)
#pragma unroll
            for (uint j = 0; j < 4; ++j)
                weights[s][j] = halves(router[(first + at.y + 8 * j) * (WIDTH / 4) + run * (RUN / 4) + s * 4 + at.x / 4] * pass.weights);
#pragma unroll
        for (uint t = 0; t < SETS; ++t) {
            if (t >= sets) break;
            Halves values[STEPS][2];
#pragma unroll
            for (uint s = 0; s < STEPS; ++s)
#pragma unroll
                for (uint r = 0; r < 2; ++r) {
                    // Past the last row, it repeats that one and stores nothing.
                    const uint row = min(first_row + t * SET + at.y + 8 * r, pass.count - 1);
                    values[s][r] = halves(rows[row * (WIDTH / 4) + run * (RUN / 4) + s * 4 + at.x / 4] * pass.rows);
                }
#pragma unroll
            for (uint e = 0; e < HELD; ++e) sums[ushort(e)] = 0.0f;
            // The small parts come first: small by large, large by small, large by large.
#pragma unroll
            for (uint p = 0; p < 3; ++p) {
#pragma unroll
                for (uint s = 0; s < STEPS; ++s) {
#pragma unroll
                    for (uint r = 0; r < 2; ++r)
#pragma unroll
                        for (uint i = 0; i < 4; ++i) left[ushort(4 * r + i)] = p == 0 ? values[s][r].small[i] : values[s][r].large[i];
#pragma unroll
                    for (uint j = 0; j < 4; ++j)
#pragma unroll
                        for (uint i = 0; i < 4; ++i) right[ushort(4 * j + i)] = p == 1 ? weights[s][j].small[i] : weights[s][j].large[i];
                    op.run(left, right, sums);
                }
            }
#pragma unroll
            for (uint e = 0; e < HELD; ++e) totals[t][e] += float(sums[ushort(e)]);
        }
    }
#pragma unroll
    for (uint t = 0; t < SETS; ++t) {
        if (t >= sets) break;
#pragma unroll
        for (uint e = 0; e < HELD; ++e) {
            const uint row = first_row + t * SET + at.y + e / 4 % 2 * 8, expert = first + at.x + e / 8 * 16 + e % 4;
            if (row < pass.count) scores[row * SCORES + expert] = totals[t][e] * pass.back;
        }
    }
}

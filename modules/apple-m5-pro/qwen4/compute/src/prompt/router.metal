#include <metal_stdlib>
using namespace metal;

// The scores of the 256 routed experts for the rows of a prompt chunk, as exact as
// sums in FP32. rows.metal has the first form of this product, which reads 72 KB
// for every 16,384 products, and still scores the shared expert.
//
//   UNITS   1 multiplies in the matrix units of the M5, 0 with SIMD group matrices
//   STAGED  1 has the weights in threadgroup memory, and reads rows that
//           lwie_prompt_halves split. 0 has both operands in registers

constant constexpr uint WIDTH = 2048, EXPERT_COUNT = 256, SCORES = EXPERT_COUNT + 1, SET = 16, SETS = 4, TILE = SETS * SET;

#if UNITS
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

template <typename T>
using Operand = remove_addrspace_t<T>;

constant constexpr uint RUN = 64;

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

#if STAGED

// Splits the rows of the chunk for the kernel below.
kernel void lwie_prompt_halves(device const float4 *rows [[buffer(0)]],
                               device half4 *large [[buffer(1)]],
                               device half4 *small [[buffer(2)]],
                               constant Pass &pass [[buffer(3)]],
                               uint index [[thread_position_in_grid]]) {
    if (index >= pass.count * (WIDTH / 4)) return;
    const Halves value = halves(rows[index] * pass.rows);
    large[index] = value.large;
    small[index] = value.small;
}

constant constexpr uint STEP = 32, STAGE = 32 * RUN;  // the weights of a run for 32 experts
constant constexpr auto MATMUL = matmul2d_descriptor(TILE, 32, STEP, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
typedef tensor<device half, extents<int, STEP, TILE>, tensor_inline> RowsOperand;
typedef tensor<threadgroup half, extents<int, STEP, 32>, tensor_inline> WeightsOperand;

// The run of weights of one expert, as a thread reads it.
struct Run {
    float4 values[RUN / 4];
};

inline Run load_run(device const float4 *weights, uint run) {
    Run result;
#pragma unroll
    for (uint w = 0; w < RUN / 4; ++w) result.values[w] = weights[run * (RUN / 4) + w];
    return result;
}

// A SIMD group multiplies TILE rows, which the matrix units read from the buffer, by
// 32 experts. Each thread splits the weights of one of them, a run at a time, and
// loads the next run while the units multiply this one.
kernel void lwie_prompt_route_tiles(device const float4 *router [[buffer(0)]],
                                    device half *large [[buffer(1)]],
                                    device half *small [[buffer(2)]],
                                    device float *scores [[buffer(3)]],
                                    constant Pass &pass [[buffer(4)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    // For each SIMD group two runs, each with its large and its small parts.
    threadgroup half4 stage[2][2][2][STAGE / 4];
    // Memory for whole tiles exists, and the rows past the last store nothing.
    const uint tiles = (pass.count + TILE - 1) / TILE;
    const uint first_row = group % tiles * TILE, first = (group / tiles * 2 + simd) * 32;
    device const float4 *own = router + (first + lane) * (WIDTH / 4);
    matmul2d<MATMUL, execution_simdgroup> op;
    auto sums = op.template get_destination_cooperative_tensor<RowsOperand, WeightsOperand, float>();
#pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) sums[e] = 0.0f;
    Run next = load_run(own, 0);
    for (uint run = 0; run < WIDTH / RUN; ++run) {
        threadgroup half4 *weights_large = stage[simd][run % 2][0], *weights_small = stage[simd][run % 2][1];
#pragma unroll
        for (uint w = 0; w < RUN / 4; ++w) {
            const Halves value = halves(next.values[w] * pass.weights);
            weights_large[lane * (RUN / 4) + w] = value.large;
            weights_small[lane * (RUN / 4) + w] = value.small;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (run + 1 < WIDTH / RUN) next = load_run(own, run + 1);
#pragma unroll
        for (uint s = 0; s < RUN / STEP; ++s) {
            const uint at = first_row * WIDTH + run * RUN + s * STEP;
            RowsOperand rows_large(large + at, extents<int, STEP, TILE>(), array<int, 2>{1, int(WIDTH)});
            RowsOperand rows_small(small + at, extents<int, STEP, TILE>(), array<int, 2>{1, int(WIDTH)});
            WeightsOperand by_large((threadgroup half *)weights_large + s * STEP, extents<int, STEP, 32>(), array<int, 2>{1, int(RUN)});
            WeightsOperand by_small((threadgroup half *)weights_small + s * STEP, extents<int, STEP, 32>(), array<int, 2>{1, int(RUN)});
            op.run(rows_small, by_large, sums);
            op.run(rows_large, by_small, sums);
            op.run(rows_large, by_large, sums);
        }
    }
#pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) {
        if (!sums.is_valid_element(e)) continue;
        const auto where = sums.get_multidimensional_index(e);
        const uint row = first_row + uint(where[1]);
        if (row < pass.count) scores[row * SCORES + first + uint(where[0])] = float(sums[e]) * pass.back;
    }
}

#else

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
            for (uint e = 0; e < HELD; ++e) sums[ushort(e)] = totals[t][e];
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
            for (uint e = 0; e < HELD; ++e) totals[t][e] = float(sums[ushort(e)]);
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
#endif

#else

// Each SIMD group multiplies TILE rows by eight experts. A row of the weights and
// of the rows is a column of its SIMD group matrix, so one of them loads turned.
kernel void lwie_prompt_route_tiles(device const float *router [[buffer(0)]],
                                    device const float *rows [[buffer(1)]],
                                    device float *scores [[buffer(2)]],
                                    constant uint &count [[buffer(3)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint simd [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BLOCKS = TILE / 8, PARTS = 2;
    const uint tiles = EXPERT_COUNT / 8, index = group * 8 + simd;
    const uint expert = index % tiles * 8, first = index / tiles * TILE;
    if (first >= count) return;
    device const float *weights = router + expert * WIDTH;
    // Two chains of sums round less than one.
    simdgroup_float8x8 sums[BLOCKS][PARTS];
#pragma unroll
    for (uint b = 0; b < BLOCKS; ++b)
#pragma unroll
        for (uint p = 0; p < PARTS; ++p) sums[b][p] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint run = 0; run < WIDTH; run += 8 * PARTS) {
#pragma unroll
        for (uint p = 0; p < PARTS; ++p) {
            simdgroup_float8x8 weight;
            simdgroup_load(weight, weights + run + 8 * p, WIDTH, ulong2(0, 0), true);
#pragma unroll
            for (uint b = 0; b < BLOCKS; ++b) {
                // Memory for whole tiles of 64 rows exists.
                simdgroup_float8x8 row;
                simdgroup_load(row, rows + (first + 8 * b) * WIDTH + run + 8 * p, WIDTH);
                simdgroup_multiply_accumulate(sums[b][p], weight, row, sums[b][p]);
            }
        }
    }
#pragma unroll
    for (uint b = 0; b < BLOCKS; ++b) {
        // Such matrices have no sum of their own.
        simdgroup_float8x8 total = sums[b][0];
#pragma unroll
        for (uint p = 1; p < PARTS; ++p) simdgroup_multiply_accumulate(total, simdgroup_float8x8(1.0f), sums[b][p], total);
        simdgroup_store(total, scores + (first + 8 * b) * SCORES + expert, SCORES);
    }
}
#endif

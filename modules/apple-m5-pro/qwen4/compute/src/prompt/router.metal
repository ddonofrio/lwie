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

// HELD_SETS 1 to 4: the weights wait in the operands of the matrix units while that many
// sets of 16 rows take them, as in held.metal. 0 writes them again for each set.
// STAGED 1 or 4: they go through threadgroup memory, as in staged.metal, and the units
// read the rows from buffers that lwie_prompt_halves writes. That many SIMD groups share
// the weights: one has 48 rows, and each of four has 16, as in Splash's kernel for its router.
#ifndef HELD_SETS
#define HELD_SETS 0
#endif
// With STAGED:
//   NEAR    1 the tiles of the same rows run side by side, so they can find the rows in the
//           cache. 0 a tile of experts takes all rows before the next one begins
//   DIRECT  1 a tile splits its rows itself, into threadgroup memory. 0 the units read
//           what lwie_prompt_halves wrote
//   JOINED  1 one run of the units takes both products with a small part, over 64 inputs
//   SMALL_ROWS  0 leaves out the small part of the rows, so two products remain
#ifndef STAGED
#define STAGED 0
#endif
#ifndef NEAR
#define NEAR 0
#endif
#ifndef DIRECT
#define DIRECT 0
#endif
#ifndef JOINED
#define JOINED 0
#endif
#ifndef SMALL_ROWS
#define SMALL_ROWS 1
#endif
#if JOINED && !SMALL_ROWS
#error "Without the small part of the rows, one product has a small part"
#endif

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

#if STAGED

// A batch is 32 inputs of 32 experts. A thread holds no more than MOST sums.
constant constexpr uint HEIGHT = STAGED == 1 ? 48 : 16, BATCH = 32, MOST = 128;
// A thread brings SHARE inputs of one expert.
constant constexpr uint SHARE = BATCH / STAGED, SHARED_ROWS = STAGED * HEIGHT;

// Where the parts of a value lie. Joined, the 32 inputs of a batch have both parts side
// by side: in the rows the small ones first, and in the weights the large ones. So a run
// over 64 inputs multiplies small by large and large by small. If not, each part has a
// plane of its own. A DIRECT tile keeps the rows of one batch only.
constant constexpr uint PARTS = JOINED ? 2 : 1;
constant constexpr uint ROWS_STRIDE = (DIRECT ? BATCH : WIDTH) * PARTS, WEIGHTS_STRIDE = BATCH * PARTS;

// Splits the rows of the chunk for the kernel below.
kernel void lwie_prompt_halves(device const float4 *rows [[buffer(0)]],
                               device half4 *large [[buffer(1)]],
                               device half4 *small [[buffer(2)]],
                               constant Pass &pass [[buffer(3)]],
                               uint index [[thread_position_in_grid]]) {
    if (index >= pass.count * (WIDTH / 4)) return;
    const Halves value = halves(rows[index] * pass.rows);
    if (JOINED) {
        // Both planes are one memory, which begins at `large`.
        const uint batch = index / (BATCH / 4) * (BATCH / 2) + index % (BATCH / 4);
        large[batch] = value.small;
        large[batch + BATCH / 4] = value.large;
        return;
    }
    large[index] = value.large;
    if (SMALL_ROWS) small[index] = value.small;
}

#define MATMUL_OVER(inputs) matmul2d_descriptor(HEIGHT, 32, inputs, false, true, false, matmul2d_descriptor::mode::multiply_accumulate)
constant constexpr auto STAGED_MATMUL = MATMUL_OVER(BATCH);
#if DIRECT
#define ROWS_SPACE threadgroup
#else
#define ROWS_SPACE device
#endif
template <uint INPUTS> using RowsOperand = tensor<ROWS_SPACE half, extents<int, INPUTS, HEIGHT>, tensor_inline>;
template <uint INPUTS> using WeightsOperand = tensor<threadgroup half, extents<int, INPUTS, 32>, tensor_inline>;

// The weights of a batch that one thread brings.
struct Batch {
    float4 values[SHARE / 4];
};

inline Batch load_batch(device const float4 *weights, uint batch) {
    Batch result;
#pragma unroll
    for (uint w = 0; w < SHARE / 4; ++w) result.values[w] = weights[batch * (BATCH / 4) + w];
    return result;
}

template <uint INPUTS>
inline RowsOperand<INPUTS> rows_from(ROWS_SPACE half *values) {
    return RowsOperand<INPUTS>(values, extents<int, INPUTS, HEIGHT>(), array<int, 2>{1, int(ROWS_STRIDE)});
}

template <uint INPUTS>
inline WeightsOperand<INPUTS> weights_from(threadgroup half4 *values) {
    return WeightsOperand<INPUTS>((threadgroup half *)values, extents<int, INPUTS, 32>(), array<int, 2>{1, int(WEIGHTS_STRIDE)});
}

#if STAGED == 1
#define WEIGHTS_READY simdgroup_barrier(mem_flags::mem_threadgroup)
#else
#define WEIGHTS_READY threadgroup_barrier(mem_flags::mem_threadgroup)
#endif

// Each SIMD group multiplies HEIGHT rows by 32 experts. The products of the small parts
// have a sum of their own over all inputs, as in the held form below.
//
// Buffer 1 has the rows in FP32 with DIRECT.
kernel void lwie_prompt_route_tiles(device const float4 *router [[buffer(0)]],
                                    device half *large [[buffer(1)]],
                                    device half *small [[buffer(2)]],
                                    device float *scores [[buffer(3)]],
                                    constant Pass &pass [[buffer(4)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    // For each of two batches the large and the small parts, and at the end the scores.
    threadgroup half4 stage[2][2 * 32 * BATCH / 4];
    // The last tile takes rows of the one before it, to end where the memory does.
    // It may multiply rows past the last one, which hold old values. No score takes from
    // them, because rows do not mix in a product, and they are not stored.
    const uint tiles = (pass.count + SHARED_ROWS - 1) / SHARED_ROWS, whole = (pass.count + 63) / 64 * 64;
    const uint tile = NEAR ? group / (EXPERT_COUNT / 32) : group % tiles, first = (NEAR ? group % (EXPERT_COUNT / 32) : group / tiles) * 32;
    const uint first_row = tile * SHARED_ROWS + simd * HEIGHT, from = min(first_row, whole - HEIGHT);
    const uint thread_index = simd * 32 + lane, expert = thread_index / STAGED;
    const uint place = expert * (WEIGHTS_STRIDE / 4) + thread_index % STAGED * (SHARE / 4);
    // From the large part of a weight to its small one.
    constexpr uint BESIDE = JOINED ? BATCH / 4 : 32 * BATCH / 4;
    device const float4 *own = router + (first + expert) * (WIDTH / 4) + thread_index % STAGED * (SHARE / 4);
#if DIRECT
    // Only this SIMD group writes and reads its rows, and it has ended its runs over one
    // batch before it brings the next. A lane splits SPLIT vectors of the batch.
    constexpr uint SPLIT = HEIGHT * BATCH / 4 / 32;
    threadgroup half4 staged_rows[STAGED][(SMALL_ROWS ? 2 : 1) * HEIGHT * BATCH / 4];
    threadgroup half4 *own_rows = staged_rows[simd];
    device const float4 *exact = (device const float4 *)large;
#else
    device half *rows_large = large + from * ROWS_STRIDE, *rows_small = small + from * ROWS_STRIDE;
#endif
    matmul2d<STAGED_MATMUL, execution_simdgroup> op;
    auto sums = op.template get_destination_cooperative_tensor<RowsOperand<BATCH>, WeightsOperand<BATCH>, float>();
#if JOINED
    constexpr auto JOINED_MATMUL = MATMUL_OVER(2 * BATCH);
    matmul2d<JOINED_MATMUL, execution_simdgroup> both;
    auto rest = both.template get_destination_cooperative_tensor<RowsOperand<2 * BATCH>, WeightsOperand<2 * BATCH>, float>();
#else
    auto rest = op.template get_destination_cooperative_tensor<RowsOperand<BATCH>, WeightsOperand<BATCH>, float>();
#endif
    float totals[MOST];
#pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) {
        totals[e] = 0.0f;
        sums[e] = 0.0f;
        rest[e] = 0.0f;
    }
    Batch next = load_batch(own, 0);
    for (uint batch = 0; batch < WIDTH / BATCH; ++batch) {
        threadgroup half4 *weights = stage[batch % 2];
#pragma unroll
        for (uint w = 0; w < SHARE / 4; ++w) {
            const Halves value = halves(next.values[w] * pass.weights);
            weights[place + w] = value.large;
            weights[place + BESIDE + w] = value.small;
        }
#if DIRECT
#pragma unroll
        for (uint v = 0; v < SPLIT; ++v) {
            const uint at = lane * SPLIT + v, row = at / (BATCH / 4), vector = at % (BATCH / 4);
            // Past the last row, it repeats that one and stores nothing.
            const Halves value = halves(exact[min(from + row, pass.count - 1) * (WIDTH / 4) + batch * (BATCH / 4) + vector] * pass.rows);
            const uint to = row * (ROWS_STRIDE / 4) + vector;
            own_rows[to + (JOINED ? BATCH / 4 : 0)] = value.large;
            if (SMALL_ROWS) own_rows[to + (JOINED ? 0 : HEIGHT * BATCH / 4)] = value.small;
        }
#endif
        WEIGHTS_READY;
        if (batch + 1 < WIDTH / BATCH) next = load_batch(own, batch + 1);
#if DIRECT
        ROWS_SPACE half *of_batch = (threadgroup half *)own_rows, *small_of_batch = of_batch + HEIGHT * BATCH;
#else
        ROWS_SPACE half *of_batch = rows_large + batch * BATCH * PARTS, *small_of_batch = rows_small + batch * BATCH;
#endif
        auto right_large = weights_from<BATCH>(weights);
        auto left_large = rows_from<BATCH>(of_batch + (JOINED ? BATCH : 0));
#if JOINED
        auto left_both = rows_from<2 * BATCH>(of_batch);
        auto right_both = weights_from<2 * BATCH>(weights);
        both.run(left_both, right_both, rest);
#else
        auto right_small = weights_from<BATCH>(weights + BESIDE);
        if constexpr (SMALL_ROWS) {
            auto left_small = rows_from<BATCH>(small_of_batch);
            op.run(left_small, right_large, rest);
        }
        op.run(left_large, right_small, rest);
#endif
        op.run(left_large, right_large, sums);
#if DIRECT
        // The runs have read the rows before the next batch writes over them.
        simdgroup_barrier(mem_flags::mem_threadgroup);
#endif
        if (batch % (RUN / BATCH) == RUN / BATCH - 1) {
#pragma unroll
            for (ushort e = 0; e < sums.get_capacity(); ++e) {
                totals[e] += float(sums[e]);
                sums[e] = 0.0f;
            }
        }
    }
    // The scores of a row meet, so that a lane stores four neighbors at once.
    threadgroup float *gathered = (threadgroup float *)stage + simd * HEIGHT * 32;
    WEIGHTS_READY;
#pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) {
        if (!sums.is_valid_element(e)) continue;
        const auto where = sums.get_multidimensional_index(e);
        gathered[uint(where[1]) * 32 + uint(where[0])] = (totals[e] + float(rest[e])) * pass.back;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint v = lane; v < HEIGHT * 8; v += 32) {
        const uint row = from + v / 8;
        // The bits of four scores.
        if (row >= first_row && row < pass.count)
            *(device packed_uint4 *)(scores + row * SCORES + first + v % 8 * 4) = packed_uint4(((threadgroup const uint4 *)gathered)[v]);
    }
}

#else

constant constexpr uint STEP = 16, STEPS = RUN / STEP, HELD = 16;
constant constexpr auto MATMUL = matmul2d_descriptor(SET, 32, STEP, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);

// As in dense_product.metal.
inline uint2 matrix_place(uint lane) {
    return uint2(((lane >> 3) & 1) * 8 + (lane & 1) * 4, ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
}

#if !HELD_SETS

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

#else

// The products of the small parts have a sum of their own over all inputs, because no
// large product joins it. Only the large ones begin a new sum with each run.
//
// Eight SIMD groups multiply HELD_SETS sets of rows by 32 experts each.
kernel void lwie_prompt_route_tiles(device const float4 *router [[buffer(0)]],
                                    device const float4 *rows [[buffer(1)]],
                                    device float *scores [[buffer(2)]],
                                    constant Pass &pass [[buffer(3)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const uint first_row = group * HELD_SETS * SET, first = simd * 32;
    const uint2 at = matrix_place(lane);
    // Tensors of the matrix units are no elements of an array, so each has a name.
    matmul2d<MATMUL, execution_simdgroup> op;
    auto left_large = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto left_small = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto right_large = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto right_small = op.template get_right_input_cooperative_tensor<half, half, float>();
#define SET_SUMS(name) auto name = op.template get_destination_cooperative_tensor<Operand<decltype(left_large)>, Operand<decltype(right_large)>, float>()
    SET_SUMS(large0); SET_SUMS(large1); SET_SUMS(large2); SET_SUMS(large3);
    SET_SUMS(small0); SET_SUMS(small1); SET_SUMS(small2); SET_SUMS(small3);
    const auto each_set = [&](auto run_set) __attribute__((always_inline)) {
        run_set(0u, large0, small0);
        if constexpr (HELD_SETS > 1) run_set(1u, large1, small1);
        if constexpr (HELD_SETS > 2) run_set(2u, large2, small2);
        if constexpr (HELD_SETS > 3) run_set(3u, large3, small3);
    };
    float totals[HELD_SETS][HELD];
    each_set([&](uint t, thread auto &large, thread auto &small) __attribute__((always_inline)) {
#pragma unroll
        for (uint e = 0; e < HELD; ++e) {
            totals[t][e] = 0.0f;
            large[ushort(e)] = 0.0f;
            small[ushort(e)] = 0.0f;
        }
    });
    for (uint step = 0; step < WIDTH / STEP; ++step) {
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const Halves weight = halves(router[(first + at.y + 8 * j) * (WIDTH / 4) + step * (STEP / 4) + at.x / 4] * pass.weights);
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                right_large[ushort(4 * j + i)] = weight.large[i];
                right_small[ushort(4 * j + i)] = weight.small[i];
            }
        }
        each_set([&](uint t, thread auto &large, thread auto &small) __attribute__((always_inline)) {
#pragma unroll
            for (uint r = 0; r < 2; ++r) {
                // Past the last row, it repeats that one and stores nothing.
                const uint row = min(first_row + t * SET + at.y + 8 * r, pass.count - 1);
                const Halves value = halves(rows[row * (WIDTH / 4) + step * (STEP / 4) + at.x / 4] * pass.rows);
#pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    left_large[ushort(4 * r + i)] = value.large[i];
                    left_small[ushort(4 * r + i)] = value.small[i];
                }
            }
            op.run(left_small, right_large, small);
            op.run(left_large, right_small, small);
            op.run(left_large, right_large, large);
            if (step % STEPS == STEPS - 1) {
#pragma unroll
                for (uint e = 0; e < HELD; ++e) {
                    totals[t][e] += float(large[ushort(e)]);
                    large[ushort(e)] = 0.0f;
                }
            }
        });
    }
    each_set([&](uint t, thread auto &, thread auto &small) __attribute__((always_inline)) {
#pragma unroll
        for (uint e = 0; e < HELD; ++e) {
            const uint row = first_row + t * SET + at.y + e / 4 % 2 * 8, expert = first + at.x + e / 8 * 16 + e % 4;
            if (row < pass.count) scores[row * SCORES + expert] = (totals[t][e] + float(small[ushort(e)])) * pass.back;
        }
    });
}
#endif
#endif

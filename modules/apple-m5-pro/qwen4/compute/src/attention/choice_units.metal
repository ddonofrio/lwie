#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// The scores of many rows in the matrix units, and then the exact scores of the
// blocks that they leave open. choice.rs puts attention.metal and choice.metal
// before this source and compiles the three in safe math.
//
// The units multiply BF16 queries by the stored keys. By Cauchy and Schwarz, the
// rounding moves the product of a query q and a key k by at most |q - q'| |k|, and
// the positive part and the sum over the heads do not widen that. So each near
// score has a bound, and a block is
//
//   out   if its highest possible score is below the 512th of the lowest ones,
//   in    if its lowest possible score is above the 512th of the highest ones,
//   open  if neither holds. Its exact score takes the place of the near one.
//
// The scores that are left give `lwie_choice_select` the choice of the exact ones.
//
//   NEAR_ROWS  rows that a group of `lwie_choice_near` scores, a multiple of 4

#ifndef NEAR_ROWS
#define NEAR_ROWS 16
#endif

using namespace mpp::tensor_ops;

constant constexpr uint NEAR_SIMDS = 8, NEAR_RUN = NEAR_SIMDS * LANES, NEAR_QUERIES = 4 * INDEX_HEADS;
constant constexpr uint QUERY = INDEX_HEADS * INDEX_HEAD;
// What the matrix units may add to a product, and the exact score to its own, over
// the lengths of the query and the key. Metal states no bound for the units. The
// device test finds errors far below this one.
constant constexpr float UNITS = 1.0f / 4096;
typedef tensor<device bfloat, extents<int, INDEX_HEAD, NEAR_QUERIES>, tensor_inline> NearQueries;
typedef tensor<device bfloat, extents<int, INDEX_HEAD, LANES>, tensor_inline> NearKeys;
constant constexpr auto NEAR_PRODUCT =
    matmul2d_descriptor(NEAR_QUERIES, LANES, INDEX_HEAD, false, true, false, matmul2d_descriptor::mode::multiply);

// The queries of a row, exact and in BF16, and the bound of its scores for a key of
// length one. A group takes a row, and a SIMD group one of its heads.
kernel void lwie_choice_queries(device const float *index_queries [[buffer(0)]],
                                device const float *query_norm [[buffer(1)]],
                                device const float *rotations [[buffer(2)]],
                                device float *exact [[buffer(3)]],
                                device ushort *rounded [[buffer(4)]],
                                device float *bounds [[buffer(5)]],
                                constant Choice &choice [[buffer(6)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint head [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 query[INDEX_HEAD / 4 * INDEX_HEADS];
    threadgroup float lengths[INDEX_HEADS];
    index_query(*(threadgroup float4 (*)[INDEX_HEAD / 4])(query + head * (INDEX_HEAD / 4)), choice, row, head,
                index_queries, query_norm, rotations, lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float2 squares = 0;
    for (uint j = 0; j < INDEX_PART; ++j) {
        const uint i = head * INDEX_HEAD + lane + LANES * j;
        const float value = ((threadgroup const float *)query)[i];
        const ushort bits = bf16(value);
        const float moved = as_type<float>(uint(bits) << 16) - value;
        exact[row * QUERY + i] = value;
        rounded[row * QUERY + i] = bits;
        squares += float2(moved * moved, value * value);
    }
    const float moved_by = sqrt(simd_sum(squares.x)), length = sqrt(simd_sum(squares.y));
    if (lane == 0) {
        lengths[head] = moved_by + UNITS * length;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (head == 0 && lane == 0) {
        // The last factor covers the rounding of this sum itself.
        bounds[row] = (lengths[0] + lengths[1] + lengths[2] + lengths[3]) * (1.0f + 1.0f / 1024);
    }
}

// Near scores of the stored blocks for all the rows. A SIMD group takes 32 blocks
// and four rows at a time, and a lane finishes the scores of one block.
kernel void lwie_choice_near(device bfloat *rounded [[buffer(0)]],
                             device const float *waited [[buffer(1)]],
                             device const Extent *kept [[buffer(2)]],
                             device float *scores [[buffer(3)]],
                             device float *sizes [[buffer(4)]],
                             constant Choice &choice [[buffer(5)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float products[NEAR_SIMDS][NEAR_QUERIES][LANES];
    if (choice.stored == 0) {
        // Never so. The read keeps the binding, for which the command waits for the one before.
        scores[0] = waited[0];
        return;
    }
    const uint runs = (choice.stored + NEAR_RUN - 1) / NEAR_RUN, from = group / runs * NEAR_ROWS;
    const uint first = group % runs * NEAR_RUN + simd * LANES, block = first + lane;
    if (first >= choice.stored) {
        return;
    }
    // An extent holds whole runs, so the 32 keys lie together.
    device const uchar *region = kept[first / BLOCKS].bytes + choice.block * REGION + INDEX;
    device bfloat *keys = (device bfloat *)region + first % BLOCKS * INDEX_HEAD;
    const float scale = precise::divide(1.0f, precise::sqrt(float(INDEX_HEAD)));
    if (from == 0) {
        device const ushort4 *own = (device const ushort4 *)keys + lane * (INDEX_HEAD / 4);
        float squares = 0;
        for (uint i = 0; i < INDEX_HEAD / 4; ++i) {
            const float4 four = wide(own[i]);
            squares += dot(four, four);
        }
        if (block < choice.stored) {
            sizes[block] = sqrt(squares) * scale * (1.0f + 1.0f / 1024);
        }
    }
    matmul2d<NEAR_PRODUCT, execution_simdgroup> multiply;
    NearKeys right(keys, extents<int, INDEX_HEAD, LANES>(), array<int, 2>{1, int(INDEX_HEAD)});
    for (uint four = from; four < min(from + NEAR_ROWS, choice.rows); four += 4) {
        NearQueries left(rounded + four * QUERY, extents<int, INDEX_HEAD, NEAR_QUERIES>(), array<int, 2>{1, int(INDEX_HEAD)});
        auto found = multiply.template get_destination_cooperative_tensor<NearQueries, NearKeys, float>();
        multiply.run(left, right, found);
#pragma unroll
        for (ushort e = 0; e < found.get_capacity(); ++e) {
            if (found.is_valid_element(e)) {
                const auto at = found.get_multidimensional_index(e);
                products[simd][at[1]][at[0]] = found[e];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint i = 0; i < 4; ++i) {
            float score = 0;
#pragma unroll
            for (uint head = 0; head < INDEX_HEADS; ++head) {
                score += max(products[simd][i * INDEX_HEADS + head][lane], 0.0f);
            }
            if (block < choice.stored && four + i < choice.rows) {
                scores[(four + i) * choice.stride + block] = score * scale;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Leaves the scores of a row so that the best 512 are those of the exact scores:
// zero for a block that is out, one above all others for a block that is in, and
// the exact score for an open one. A group takes a row.
//
// Bins of equal width stand for the scores. A larger score never has a lower bin,
// so what holds for two bins that differ holds for the scores.
kernel void lwie_choice_settle(device const float *exact [[buffer(0)]],
                               device const float *bounds [[buffer(1)]],
                               device const float *sizes [[buffer(2)]],
                               device const Extent *kept [[buffer(3)]],
                               device float *scores [[buffer(4)]],
                               constant Choice &choice [[buffer(5)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint index [[thread_index_in_threadgroup]],
                               uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint THREADS = NEAR_RUN, BINS = 1024, SHARE = BINS / THREADS, STEPS = INDEX_HEAD / SUMS, AT_ONCE = 2 * SUMS / INDEX_HEADS;
    threadgroup atomic_uint bins[2][BINS];
    threadgroup float4 crossed[NEAR_SIMDS][SUMS][LANES / 4];
    threadgroup float largest_of_simd[NEAR_SIMDS];
    threadgroup uint before[2][NEAR_SIMDS];
    threadgroup uint found[2];
    const uint complete = complete_of(choice, row);
    if (complete <= BUDGET) {
        return;
    }
    device float *own_scores = scores + row * choice.stride;
    const float bound = bounds[row];

    float largest = 0;
    for (uint block = index; block < complete; block += THREADS) {
        largest = max(largest, own_scores[block] + (block < choice.stored ? bound * sizes[block] : 0.0f));
    }
    largest = simd_max(largest);
    if (lane == 0) {
        largest_of_simd[simd] = largest;
    }
    for (uint i = index; i < BINS; i += THREADS) {
        atomic_store_explicit(&bins[0][i], 0, memory_order_relaxed);
        atomic_store_explicit(&bins[1][i], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    largest = simd_max(lane < NEAR_SIMDS ? largest_of_simd[lane % NEAR_SIMDS] : 0.0f);
    if (largest <= 0) {
        // Every score is zero.
        return;
    }
    const float wide_bins = precise::divide(float(BINS), largest);

    // The lowest possible scores in the first bins, and the highest in the second.
    for (uint block = index; block < complete; block += THREADS) {
        const float near = own_scores[block], margin = block < choice.stored ? bound * sizes[block] : 0.0f;
        const float2 ends = {max(near - margin, 0.0f), near + margin};
        const uint2 places = min(uint2(ends * wide_bins), uint2(BINS - 1));
        atomic_fetch_add_explicit(&bins[0][places.x], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&bins[1][places.y], 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The bins of the 512th of each.
    uint sums[2] = {0, 0}, held[2][SHARE];
    for (uint end = 0; end < 2; ++end) {
        for (uint i = 0; i < SHARE; ++i) {
            held[end][i] = atomic_load_explicit(&bins[end][BINS - 1 - (index * SHARE + i)], memory_order_relaxed);
            sums[end] += held[end][i];
        }
        const uint all = simd_sum(sums[end]);
        if (lane == 0) {
            before[end][simd] = all;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint end = 0; end < 2; ++end) {
        const uint earlier = simd_prefix_exclusive_sum(lane < NEAR_SIMDS ? before[end][lane % NEAR_SIMDS] : 0);
        uint higher = simd_shuffle(earlier, ushort(simd)) + simd_prefix_exclusive_sum(sums[end]);
        for (uint i = 0; i < SHARE; ++i) {
            if (higher < BUDGET && higher + held[end][i] >= BUDGET) {
                found[end] = BINS - 1 - (index * SHARE + i);
            }
            higher += held[end][i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint out_below = found[0], in_above = found[1];

    const uint own = lane % SUMS, second = lane / SUMS, pair = own / INDEX_HEADS;
    float query[INDEX_HEADS][STEPS];
#pragma unroll
    for (uint head = 0; head < INDEX_HEADS; ++head) {
#pragma unroll
        for (uint i = 0; i < STEPS; ++i) {
            query[head][i] = exact[row * QUERY + head * INDEX_HEAD + SUMS * i + own];
        }
    }
    for (uint word = simd * LANES; word < complete; word += THREADS) {
        const uint block = word + lane;
        bool open = false;
        if (block < complete) {
            const float near = own_scores[block], margin = block < choice.stored ? bound * sizes[block] : 0.0f;
            const uint2 places = min(uint2(float2(max(near - margin, 0.0f), near + margin) * wide_bins), uint2(BINS - 1));
            if (places.y < out_below) {
                own_scores[block] = 0;
            } else if (places.x > in_above) {
                own_scores[block] = 2 * largest;
            } else {
                // A block that the pass completes has its exact score already.
                open = block < choice.stored;
            }
        }
        // Eight open blocks at a time, as in `lwie_choice_score`.
        uint left = simd_or(uint(open) << lane);
        while (left != 0) {
            uint places[AT_ONCE], count = 0;
#pragma unroll
            for (uint i = 0; i < AT_ONCE; ++i) {
                places[i] = left != 0 ? ctz(left) : places[0];
                count += left != 0;
                left &= left - 1;
            }
#pragma unroll
            for (uint two = 0; two < AT_ONCE / 2; ++two) {
                const uint scored = word + (second == 0 ? places[2 * two] : places[2 * two + 1]);
                device const uchar *region = kept[scored / BLOCKS].bytes + choice.block * REGION + INDEX;
                device const ushort *key = (device const ushort *)region + scored % BLOCKS * INDEX_HEAD + own;
                float parts[STEPS];
#pragma unroll
                for (uint i = 0; i < STEPS; ++i) {
                    parts[i] = as_type<float>(uint(key[SUMS * i]) << 16);
                }
#pragma unroll
                for (uint head = 0; head < INDEX_HEADS; ++head) {
                    float sum = parts[0] * query[head][0];
#pragma unroll
                    for (uint i = 1; i < STEPS; ++i) {
                        sum += parts[i] * query[head][i];
                    }
                    ((threadgroup float *)crossed[simd][two * INDEX_HEADS + head])[lane] = sum;
                }
            }
            const float score = finished(crossed[simd], lane);
            const uint place = 2 * pair + second;
            if (own % INDEX_HEADS == 0 && place < count) {
                own_scores[word + (place < AT_ONCE ? places[place] : 0)] = score;
            }
        }
    }
}

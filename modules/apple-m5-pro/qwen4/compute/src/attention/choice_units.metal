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
// `lwie_choice_settle` then lists the blocks that the exact scores choose.
//
//   NEAR_ROWS  rows that a group of `lwie_choice_near` scores, a multiple of 4

#ifndef NEAR_ROWS
#define NEAR_ROWS 16
#endif

using namespace mpp::tensor_ops;

constant constexpr uint NEAR_SIMDS = 8, NEAR_RUN = NEAR_SIMDS * LANES, NEAR_QUERIES = 4 * INDEX_HEADS;
// Words of 32 blocks in the longest history, with the block after the last one.
constant constexpr uint NEAR_WORDS = 32768 / LANES + 1;
constant constexpr uint PLACES = 2048;
// Neighboring blocks that share their highest and their lowest possible score.
constant constexpr uint NEIGHBORS = 8;
constant constexpr uint QUERY = INDEX_HEADS * INDEX_HEAD;
// What the matrix units may add to a product, and the exact score to its own, over
// the lengths of the query and the key. Metal states no bound for the units. The
// device test finds 2.3e-8 at most on the M5 Pro, 1/10,000 of this one.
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

// How far to move the bits of a value up to `width`, so that they number the bins.
template <uint BITS>
uint shift_of(uint width) {
    const uint used = 32 - clz(width);
    return used > BITS ? used - BITS : 0;
}

// Finds the bin of the `wanted`th value from above. `found` gets that bin, how many
// of its values are wanted, and how many it has. Every thread of the group calls it.
template <uint BINS>
void nth_from_above(threadgroup const atomic_uint *bins, uint wanted, threadgroup uint *found, threadgroup uint *before,
                    uint index, uint simd, uint lane) {
    constexpr uint SHARE = BINS / NEAR_RUN;
    uint held[SHARE], sum = 0;
#pragma unroll
    for (uint i = 0; i < SHARE; ++i) {
        held[i] = atomic_load_explicit(&bins[BINS - 1 - (index * SHARE + i)], memory_order_relaxed);
        sum += held[i];
    }
    const uint all = simd_sum(sum);
    if (lane == 0) {
        before[simd] = all;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint higher = simd_shuffle(simd_prefix_exclusive_sum(lane < NEAR_SIMDS ? before[lane % NEAR_SIMDS] : 0), ushort(simd)) + simd_prefix_exclusive_sum(sum);
#pragma unroll
    for (uint i = 0; i < SHARE; ++i) {
        if (higher < wanted && higher + held[i] >= wanted) {
            found[0] = BINS - 1 - (index * SHARE + i);
            found[1] = wanted - higher;
            found[2] = held[i];
        }
        higher += held[i];
    }
}

// Near scores of the stored blocks for all the rows. A SIMD group takes 32 blocks
// and four rows at a time, and a lane finishes the scores of one block. `peaks` gets
// the highest of the highest possible scores of eight blocks, and the highest of the
// lowest ones, so that `lwie_choice_settle` can pass over most of the blocks.
kernel void lwie_choice_near(device bfloat *rounded [[buffer(0)]],
                             device const float *waited [[buffer(1)]],
                             device const Extent *kept [[buffer(2)]],
                             device float *scores [[buffer(3)]],
                             device float *sizes [[buffer(4)]],
                             device float2 *peaks [[buffer(5)]],
                             device const float *bounds [[buffer(6)]],
                             constant Choice &choice [[buffer(7)]],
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
    device const ushort4 *own = (device const ushort4 *)keys + lane * (INDEX_HEAD / 4);
    float squares = 0;
    for (uint i = 0; i < INDEX_HEAD / 4; ++i) {
        const float4 four = wide(own[i]);
        squares += dot(four, four);
    }
    const float size = sqrt(squares) * scale * (1.0f + 1.0f / 1024);
    if (from == 0 && block < choice.stored) {
        sizes[block] = size;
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
            score = block < choice.stored ? score * scale : 0;
            const uint row = four + i;
            const float margin = row < choice.rows ? bounds[row] * size : 0;
            float2 peak = block < choice.stored ? float2(score + margin, max(score - margin, 0.0f)) : float2(0);
#pragma unroll
            for (uint step = 1; step < NEIGHBORS; step *= 2) {
                peak = max(peak, simd_shuffle_xor(peak, ushort(step)));
            }
            if (row < choice.rows) {
                if (block < choice.stored) {
                    scores[row * choice.stride + block] = score;
                }
                if (lane % NEIGHBORS == 0) {
                    peaks[(row * choice.stride + block) / NEIGHBORS] = peak;
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// The place of a score among `PLACES` of equal width.
uint place_of(float score, float places_wide) {
    return uint(min(score * places_wide, float(PLACES - 1)));
}

// Whether a block of a word can have a score at `least` or above it. The last word can
// hold blocks that the pass completes, which have no peaks.
bool reaches(device const float2 *peaks, uint word, uint lane, uint stored, float places_wide, uint least) {
    return (word + 1) * LANES > stored || simd_max(place_of(peaks[(word * LANES + lane) / NEIGHBORS].x, places_wide)) >= least;
}

// What decides about the exact score of an open block.
struct Exactly {
    float places_wide;
    uint out_below, in_above;
    uint low, shift;

    // Takes the block out or in, or counts it in its bin.
    void enter(uint block, float score, threadgroup atomic_uint *in_words, threadgroup atomic_uint *open_words,
               threadgroup atomic_uint *bins) const {
        const uint place = place_of(score, places_wide), bit = 1u << (block % LANES);
        if (place >= out_below && place <= in_above) {
            atomic_fetch_add_explicit(&bins[(as_type<uint>(score) - low) >> shift], 1, memory_order_relaxed);
            return;
        }
        atomic_fetch_and_explicit(&open_words[block / LANES], ~bit, memory_order_relaxed);
        if (place > in_above) {
            atomic_fetch_or_explicit(&in_words[block / LANES], bit, memory_order_relaxed);
        }
    }
};

// Lists the best 512 blocks of a row by their exact scores, as `lwie_choice_select`
// does. A group takes a row, and a SIMD group every eighth word of 32 blocks.
//
// A place of equal width stands for the scores in a band. A larger score never has a
// lower place, so what holds for two places that differ holds for the scores.
kernel void lwie_choice_settle(device const float *exact [[buffer(0)]],
                               device const float *bounds [[buffer(1)]],
                               device const float *sizes [[buffer(2)]],
                               device const float2 *peaks [[buffer(3)]],
                               device const Extent *kept [[buffer(4)]],
                               device float *scores [[buffer(5)]],
                               device ushort *chosen [[buffer(6)]],
                               constant Choice &choice [[buffer(7)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint index [[thread_index_in_threadgroup]],
                               uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint THREADS = NEAR_RUN, BITS = 10, BINS = 1 << BITS, STEPS = INDEX_HEAD / SUMS;
    constexpr uint AT_ONCE = 2 * SUMS / INDEX_HEADS;
    // First the counts of the lowest and of the highest scores by place, then the sums
    // that cross the lanes of each SIMD group.
    threadgroup float4 shared[NEAR_SIMDS * SUMS * LANES / 4];
    threadgroup atomic_uint bins[BINS];
    // A bit for each block that is in, and for each one that is open.
    threadgroup atomic_uint in_words[NEAR_WORDS], open_words[NEAR_WORDS];
    threadgroup uint before[2][NEAR_SIMDS];
    threadgroup uint found[3];
    const uint complete = complete_of(choice, row), words = (complete + LANES - 1) / LANES;
    device ushort *list = chosen + row * LIST;
    if (complete <= BUDGET) {
        for (uint i = index; i <= complete; i += THREADS) {
            list[i] = ushort(i);
        }
        return;
    }
    device float *own_scores = scores + row * choice.stride;
    device const float2 *own_peaks = peaks + row * choice.stride / NEIGHBORS;
    const float bound = bounds[row];

    // The highest possible score sets the width of a place.
    threadgroup atomic_uint *lows = (threadgroup atomic_uint *)shared, *highs = lows + PLACES;
    float largest = 0;
    for (uint i = index; i * NEIGHBORS < choice.stored; i += THREADS) {
        largest = max(largest, own_peaks[i].x);
    }
    for (uint block = choice.stored + index; block < complete; block += THREADS) {
        largest = max(largest, own_scores[block]);
    }
    largest = simd_max(largest);
    if (lane == 0) {
        before[0][simd] = as_type<uint>(largest);
    }
    for (uint i = index; i < 2 * PLACES; i += THREADS) {
        atomic_store_explicit(&lows[i], 0, memory_order_relaxed);
    }
    for (uint i = index; i < BINS; i += THREADS) {
        atomic_store_explicit(&bins[i], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Not negative, so the bits order as the numbers do.
    largest = as_type<float>(simd_max(lane < NEAR_SIMDS ? before[0][lane % NEAR_SIMDS] : 0));
    const float places_wide = precise::divide(float(PLACES), max(largest, 1e-20f));

    // With 512 groups of neighbors or more, the 512th of their lowest possible scores is
    // no higher than that of the blocks. So the blocks below its place need no count.
    uint least = 0;
    const uint groups = min(choice.stored, complete) / NEIGHBORS;
    if (groups >= BUDGET) {
        for (uint i = index; i < groups; i += THREADS) {
            atomic_fetch_add_explicit(&lows[place_of(own_peaks[i].y, places_wide)], 1, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nth_from_above<PLACES>(lows, BUDGET, found, before[0], index, simd, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        least = found[0];
        for (uint i = index; i < PLACES; i += THREADS) {
            atomic_store_explicit(&lows[i], 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint word = simd; word < words; word += NEAR_SIMDS) {
        if (!reaches(own_peaks, word, lane, choice.stored, places_wide, least)) {
            continue;
        }
        const uint block = word * LANES + lane;
        if (block < complete) {
            const float near = own_scores[block], margin = (block < choice.stored ? bound * sizes[block] : 0.0f);
            const uint lowest = place_of(max(near - margin, 0.0f), places_wide), highest = place_of(near + margin, places_wide);
            if (lowest >= least) {
                atomic_fetch_add_explicit(&lows[lowest], 1, memory_order_relaxed);
            }
            if (highest >= least) {
                atomic_fetch_add_explicit(&highs[highest], 1, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint end = 0; end < 2; ++end) {
        nth_from_above<PLACES>(end == 0 ? lows : highs, BUDGET, found, before[end], index, simd, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        before[end][0] = found[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // The 512th score has a place from `out_below` to `in_above`.
    const uint out_below = before[0][0], in_above = before[1][0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // All the scores with these places are in the band of bits, also after the
    // rounding of the two products.
    uint low = as_type<uint>(float(out_below) / places_wide * (1.0f - 1.0f / (1 << 20)));
    uint width = (in_above == PLACES - 1 ? as_type<uint>(INFINITY)
                                         : as_type<uint>(float(in_above + 1) / places_wide * (1.0f + 1.0f / (1 << 20)))) - low;
    uint shift = shift_of<BITS>(width);

    const Exactly exactly = {places_wide, out_below, in_above, low, shift};
    const uint own = lane % SUMS, second = lane / SUMS, pair = own / INDEX_HEADS;
    float query[INDEX_HEADS][STEPS];
#pragma unroll
    for (uint head = 0; head < INDEX_HEADS; ++head) {
#pragma unroll
        for (uint i = 0; i < STEPS; ++i) {
            query[head][i] = exact[row * QUERY + head * INDEX_HEAD + SUMS * i + own];
        }
    }
    threadgroup float4 (&crossed)[SUMS][LANES / 4] = *(threadgroup float4 (*)[SUMS][LANES / 4])(shared + simd * SUMS * LANES / 4);
    // The open blocks of several words wait until eight get their scores at once, as in
    // `lwie_choice_score`.
    uint places[AT_ONCE], count = 0;
    for (uint word = simd;; word += NEAR_SIMDS) {
        const bool done = word >= words;
        const uint block = word * LANES + lane;
        bool in = false, open = false;
        float near = 0;
        if (!done && reaches(own_peaks, word, lane, choice.stored, places_wide, out_below) && block < complete) {
            near = own_scores[block];
            const float margin = (block < choice.stored ? bound * sizes[block] : 0.0f);
            in = place_of(max(near - margin, 0.0f), places_wide) > in_above;
            open = !in && place_of(near + margin, places_wide) >= out_below;
        }
        const uint ins = simd_or(uint(in) << lane), opens = simd_or(uint(open) << lane);
        if (lane == 0 && !done) {
            atomic_store_explicit(&in_words[word], ins, memory_order_relaxed);
            atomic_store_explicit(&open_words[word], opens, memory_order_relaxed);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (open && block >= choice.stored) {
            // A block that the pass completes has its exact score already.
            exactly.enter(block, near, in_words, open_words, bins);
        }
        const uint past = choice.stored - min(choice.stored, word * LANES);
        uint left = past < LANES ? opens & ((1u << past) - 1) : opens;
        while (true) {
            for (; left != 0 && count < AT_ONCE; left &= left - 1) {
                places[count++] = word * LANES + ctz(left);
            }
            if (count == 0 || (count < AT_ONCE && !done)) {
                break;
            }
            for (uint i = count; i < AT_ONCE; ++i) {
                places[i] = places[0];
            }
#pragma unroll
            for (uint two = 0; two < AT_ONCE / 2; ++two) {
                const uint scored = second == 0 ? places[2 * two] : places[2 * two + 1];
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
                    ((threadgroup float *)crossed[two * INDEX_HEADS + head])[lane] = sum;
                }
            }
            const float score = finished(crossed, lane);
            const uint place = 2 * pair + second;
            if (own % INDEX_HEADS == 0 && place < count) {
                const uint scored = places[place % AT_ONCE];
                own_scores[scored] = score;
                exactly.enter(scored, score, in_words, open_words, bins);
            }
            count = 0;
        }
        if (done) {
            break;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    // The place of the last wanted score among the exact ones of the band.
    uint sure = 0;
    for (uint word = index; word < words; word += THREADS) {
        sure += popcount(atomic_load_explicit(&in_words[word], memory_order_relaxed));
    }
    sure = simd_sum(sure);
    if (lane == 0) {
        before[0][simd] = sure;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint wanted = BUDGET - simd_sum(lane < NEAR_SIMDS ? before[0][lane % NEAR_SIMDS] : 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    while (true) {
        nth_from_above<BINS>(bins, wanted, found, before[0], index, simd, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        low += found[0] << shift;
        width = (1u << shift) - 1;
        wanted = found[1];
        const bool last = shift == 0 || found[1] == found[2];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (last) {
            break;
        }
        shift = shift_of<BITS>(width);
        for (uint i = index; i < BINS; i += THREADS) {
            atomic_store_explicit(&bins[i], 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint word = simd; word < words; word += NEAR_SIMDS) {
            if ((atomic_load_explicit(&open_words[word], memory_order_relaxed) >> lane & 1) != 0) {
                const uint value = as_type<uint>(own_scores[word * LANES + lane]);
                if (value >= low && value - low <= width) {
                    atomic_fetch_add_explicit(&bins[(value - low) >> shift], 1, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Above the last band is in. What stays open lies in it, and the first `wanted`
    // of those are in too.
    for (uint word = simd; word < words; word += NEAR_SIMDS) {
        const uint opens = atomic_load_explicit(&open_words[word], memory_order_relaxed);
        if (opens == 0) {
            continue;
        }
        const bool open = (opens >> lane & 1) != 0;
        const uint value = open ? as_type<uint>(own_scores[word * LANES + lane]) : 0;
        const uint above = simd_or(uint(open && value >= low && value - low > width) << lane);
        const uint inside = simd_or(uint(open && value >= low && value - low <= width) << lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            atomic_fetch_or_explicit(&in_words[word], above, memory_order_relaxed);
            atomic_store_explicit(&open_words[word], inside, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Each thread takes a run of words. A block's place is the number of earlier ones.
    const uint share = (words + THREADS - 1) / THREADS, from = min(index * share, words), to = min(from + share, words);
    uint2 sums = 0;
    for (uint word = from; word < to; ++word) {
        sums += uint2(popcount(atomic_load_explicit(&in_words[word], memory_order_relaxed)),
                      popcount(atomic_load_explicit(&open_words[word], memory_order_relaxed)));
    }
    const uint2 all = simd_sum(sums);
    if (lane == 0) {
        before[0][simd] = all.x;
        before[1][simd] = all.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint2 earlier = lane < NEAR_SIMDS ? uint2(before[0][lane % NEAR_SIMDS], before[1][lane % NEAR_SIMDS]) : uint2(0);
    sums = simd_shuffle(simd_prefix_exclusive_sum(earlier), ushort(simd)) + simd_prefix_exclusive_sum(sums);
    for (uint word = from; word < to; ++word) {
        const uint in = atomic_load_explicit(&in_words[word], memory_order_relaxed);
        for (uint left = in | atomic_load_explicit(&open_words[word], memory_order_relaxed); left != 0; left &= left - 1) {
            const uint bit = ctz(left);
            const bool sure_one = (in >> bit & 1) != 0;
            if (sure_one || sums.y < wanted) {
                list[sums.x + min(sums.y, wanted)] = ushort(word * LANES + bit);
            }
            sums += sure_one ? uint2(1, 0) : uint2(0, 1);
        }
    }
    if (index == 0) {
        list[BUDGET] = ushort(complete);
    }
}

// The exact choice of blocks from few scores. choice.rs puts attention.metal,
// choice.metal and choice_units.metal before this source, in safe math.
//
// As in choice_units.metal the matrix units give near scores with a proven bound.
// Two things differ. The queries are in FP16, which rounds an eighth as much as BF16,
// so few blocks stay open. And the choice reads the highest near score of each
// eight blocks first, and then only the scores of the eights that can have a chosen one.
//
// With M the widest bound of a row, the 512th exact score lies within M of the 512th
// near one, because no score moves further. So for a 512th near score between `t` and `u`
// a block is
//
//   in    if its near score is above u + 2 M,
//   out   if it is below t - 2 M,
//   open  if neither holds. Its exact score decides.
//
//   BESIDE   neighboring blocks that share their highest near score, 4 or 8
//   SET      rows of one product of the matrix units, 4 or 8
//   KEEPS    0 leaves out the store of the near scores, to time it. The choice is wrong then

#ifndef BESIDE
#define BESIDE 8
#endif
#ifndef SET
#define SET 8
#endif
#ifndef KEEPS
#define KEEPS 1
#endif

// As `UNITS`. A product of FP16 and BF16 is exact in FP32, and so 128 of them add
// 2^-17 at most if the units sum in FP32. Metal does not say so. The device test
// finds less than 1/500 of this value.
constant constexpr float FINE_UNITS = 1.0f / 65536;
// An entry of the list: the number of an eight, its blocks that are in, and the open ones.
constant constexpr uint IN_FROM = 13, OPEN_FROM = IN_FROM + BESIDE, OF_EIGHT = (1u << BESIDE) - 1;
constant constexpr uint SIFT_BITS = 11, SIFT_BINS = 1 << SIFT_BITS;
constant constexpr uint AT_ONCE = 2 * SUMS / INDEX_HEADS;
// SIMD groups that score one run of blocks. The products of 8 rows take twice the memory.
constant constexpr uint SIFT_SIMDS = 32 / SET, SIFT_RUN = SIFT_SIMDS * LANES;
typedef tensor<device half, extents<int, INDEX_HEAD, SET * INDEX_HEADS>, tensor_inline> FineQueries;
constant constexpr auto FINE_PRODUCT =
    matmul2d_descriptor(SET * INDEX_HEADS, LANES, INDEX_HEAD, false, true, false, matmul2d_descriptor::mode::multiply);

// As `lwie_choice_queries`, with the queries in FP16. It also sets the longest key back.
kernel void lwie_sift_queries(device const float *index_queries [[buffer(0)]],
                              device const float *query_norm [[buffer(1)]],
                              device const float *rotations [[buffer(2)]],
                              device float *exact [[buffer(3)]],
                              device half *rounded [[buffer(4)]],
                              device float *bounds [[buffer(5)]],
                              device uint *longest [[buffer(6)]],
                              constant Choice &choice [[buffer(7)]],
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
        // The bound counts what the limit takes away, too.
        const half near = half(clamp(value, -65504.0f, 65504.0f));
        const float moved = float(near) - value;
        exact[row * QUERY + i] = value;
        rounded[row * QUERY + i] = near;
        squares += float2(moved * moved, value * value);
    }
    const float moved_by = sqrt(simd_sum(squares.x)), length = sqrt(simd_sum(squares.y));
    if (lane == 0) {
        lengths[head] = moved_by + FINE_UNITS * length;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (head == 0 && lane == 0) {
        bounds[row] = (lengths[0] + lengths[1] + lengths[2] + lengths[3]) * (1.0f + 1.0f / 1024);
        if (row == 0) {
            longest[0] = 0;
        }
    }
}

// As `lwie_choice_near`. A row has a place in `peaks` for the highest near score of each
// eight, and after those as many for the list of `lwie_sift_settle`.
kernel void lwie_sift_near(device half *rounded [[buffer(0)]],
                           device const float *waited [[buffer(1)]],
                           device const Extent *kept [[buffer(2)]],
                           device float *scores [[buffer(3)]],
                           device atomic_uint *longest [[buffer(4)]],
                           device float *peaks [[buffer(5)]],
                           constant Choice &choice [[buffer(6)]],
                           uint group [[threadgroup_position_in_grid]],
                           uint simd [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float products[SIFT_SIMDS][SET * INDEX_HEADS][LANES];
    if (choice.stored == 0) {
        // Never so. The read keeps the binding, for which the command waits for the one before.
        scores[0] = waited[0];
        return;
    }
    const uint runs = (choice.stored + SIFT_RUN - 1) / SIFT_RUN, from = group / runs * NEAR_ROWS;
    const uint first = group % runs * SIFT_RUN + simd * LANES, block = first + lane;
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
        const float size = simd_max(block < choice.stored ? sqrt(squares) * scale * (1.0f + 1.0f / 1024) : 0.0f);
        if (lane == 0) {
            atomic_fetch_max_explicit(longest, as_type<uint>(size), memory_order_relaxed);
        }
    }
    matmul2d<FINE_PRODUCT, execution_simdgroup> multiply;
    NearKeys right(keys, extents<int, INDEX_HEAD, LANES>(), array<int, 2>{1, int(INDEX_HEAD)});
    for (uint set = from; set < min(from + NEAR_ROWS, choice.rows); set += SET) {
        FineQueries left(rounded + set * QUERY, extents<int, INDEX_HEAD, SET * INDEX_HEADS>(), array<int, 2>{1, int(INDEX_HEAD)});
        auto found = multiply.template get_destination_cooperative_tensor<FineQueries, NearKeys, float>();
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
        for (uint i = 0; i < SET; ++i) {
            float score = 0;
#pragma unroll
            for (uint head = 0; head < INDEX_HEADS; ++head) {
                score += max(products[simd][i * INDEX_HEADS + head][lane], 0.0f);
            }
            score = block < choice.stored ? score * scale : 0;
            float peak = score;
#pragma unroll
            for (uint step = 1; step < BESIDE; step *= 2) {
                peak = max(peak, simd_shuffle_xor(peak, ushort(step)));
            }
            const uint row = set + i;
            if (row < choice.rows) {
                if (KEEPS && block < choice.stored) {
                    scores[row * choice.stride + block] = score;
                }
                if (lane % BESIDE == 0) {
                    peaks[row * (choice.stride / BESIDE * 2) + block / BESIDE] = peak;
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Every thread of the group gets the sum, or the highest, of what lane 0 of each SIMD
// group left in `before`.
uint summed(threadgroup const uint *before, uint lane) {
    return simd_sum(lane < NEAR_SIMDS ? before[lane % NEAR_SIMDS] : 0);
}

uint highest(threadgroup const uint *before, uint lane) {
    return simd_max(lane < NEAR_SIMDS ? before[lane % NEAR_SIMDS] : 0);
}

// The number of the bin of a score that is not below `least`. A larger score never has a
// lower bin.
uint bin_of(float score, float least, float bins_wide) {
    return uint(min((score - least) * bins_wide, float(SIFT_BINS - 1)));
}

void clear(threadgroup atomic_uint *bins, uint index) {
#pragma unroll
    for (uint i = 0; i < SIFT_BINS / NEAR_RUN; ++i) {
        atomic_store_explicit(&bins[i * NEAR_RUN + index], 0, memory_order_relaxed);
    }
}

// Lists the best 512 blocks of a row by their exact scores, as `lwie_choice_select`
// does. A group takes a row.
kernel void lwie_sift_settle(device const float *exact [[buffer(0)]],
                             device const float *bounds [[buffer(1)]],
                             device const float *longest [[buffer(2)]],
                             device float *peaks [[buffer(3)]],
                             device const Extent *kept [[buffer(4)]],
                             device float *scores [[buffer(5)]],
                             device ushort *chosen [[buffer(6)]],
                             constant Choice &choice [[buffer(7)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint index [[thread_index_in_threadgroup]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint THREADS = NEAR_RUN, STEPS = INDEX_HEAD / SUMS;
    // First the bins of the near scores, then the sums that cross the lanes of each SIMD
    // group, and then the bins of the exact scores.
    threadgroup float4 shared[NEAR_SIMDS * SUMS * LANES / 4];
    threadgroup atomic_uint *bins = (threadgroup atomic_uint *)shared;
    threadgroup uint before[3][NEAR_SIMDS];
    threadgroup uint found[3];
    const uint complete = complete_of(choice, row);
    device ushort *list = chosen + row * LIST;
    if (complete <= BUDGET) {
        for (uint i = index; i <= complete; i += THREADS) {
            list[i] = ushort(i);
        }
        return;
    }
    device float *own_scores = scores + row * choice.stride;
    device const float *own_peaks = peaks + row * (choice.stride / BESIDE * 2);
    device uint *entries = (device uint *)own_peaks + choice.stride / BESIDE;
    // Eights whose blocks all count for this row, and those with any such block. The ones
    // from `known` on can have blocks that the pass completes, which are in no peak.
    const uint whole = min(choice.stored, complete) / BESIDE, eights = (complete + BESIDE - 1) / BESIDE, known = choice.stored / BESIDE;

    float top = 0;
    for (uint i = index; i < min(eights, known); i += THREADS) {
        top = max(top, own_peaks[i]);
    }
    for (uint block = known * BESIDE + index; block < complete; block += THREADS) {
        top = max(top, own_scores[block]);
    }
    top = simd_max(top);
    if (lane == 0) {
        before[0][simd] = as_type<uint>(top);
    }
    clear(bins, index);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Not negative, so the bits order as the numbers do.
    top = as_type<float>(highest(before[0], lane));
    // Covers the rounding of the borders below.
    const float guard = top * (1.0f / (1 << 20)), margin = 2.0f * bounds[row] * longest[0] + guard;
    // A short history goes on to write `before` with no other wait.
    // Only the emulator shows its loss: `tests/choice.rs` with EMU_APART=1 (QWEN4-95).
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The 512th highest of the peaks is no higher than the 512th score.
    float least = 0;
    if (whole >= BUDGET) {
        const float wide = precise::divide(float(SIFT_BINS), max(top, 1e-20f));
        for (uint i = index; i < whole; i += THREADS) {
            atomic_fetch_add_explicit(&bins[bin_of(own_peaks[i], 0, wide)], 1, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nth_from_above<SIFT_BINS>(bins, BUDGET, found, before[0], index, simd, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        least = max(precise::divide(float(found[0]), wide) - guard, 0.0f);
        clear(bins, index);
    }

    // Lists the eights that can have a block that is not out.
    const uint share = (eights + THREADS - 1) / THREADS, from = min(index * share, eights), to = min(from + share, eights);
    uint stays = 0;
    for (uint i = from; i < to; ++i) {
        stays |= uint(i >= known || own_peaks[i] >= least - margin) << (i - from);
    }
    const uint own_count = popcount(stays), all_own = simd_sum(own_count);
    if (lane == 0) {
        before[0][simd] = all_own;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint count = summed(before[0], lane);
    uint next = simd_shuffle(simd_prefix_exclusive_sum(lane < NEAR_SIMDS ? before[0][lane % NEAR_SIMDS] : 0), ushort(simd)) + simd_prefix_exclusive_sum(own_count);
    for (; stays != 0; stays &= stays - 1) {
        entries[next++] = from + ctz(stays);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    // The bin of the 512th near score.
    const float wide = precise::divide(float(SIFT_BINS), max(top - least, 1e-20f));
    for (uint i = index; i < count * BESIDE; i += THREADS) {
        const uint block = entries[i / BESIDE] * BESIDE + i % BESIDE;
        const float score = block < complete ? own_scores[block] : -1.0f;
        if (score >= least) {
            atomic_fetch_add_explicit(&bins[bin_of(score, least, wide)], 1, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    nth_from_above<SIFT_BINS>(bins, BUDGET, found, before[0], index, simd, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint bin = found[0];
    const float out_below = least + precise::divide(float(bin), wide) - guard - margin;
    const float in_above = (bin == SIFT_BINS - 1 ? top : least + precise::divide(float(bin + 1), wide)) + guard + margin;
    threadgroup_barrier(mem_flags::mem_threadgroup);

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
    // A word is the 32 blocks of some eights of the list. The open blocks of several words
    // wait until eight get their exact scores at once, as in `lwie_choice_score`.
    const uint words = (count * BESIDE + LANES - 1) / LANES;
    uint places[AT_ONCE], waiting = 0, sure = 0, low = ~0u, high = 0;
    for (uint word = simd;; word += NEAR_SIMDS) {
        const bool done = word >= words;
        uint left = 0, block = 0;
        if (!done) {
            const uint i = word * LANES + lane;
            const bool listed = i < count * BESIDE;
            const uint eight = listed ? entries[i / BESIDE] : 0;
            block = eight * BESIDE + i % BESIDE;
            const float near = listed && block < complete ? own_scores[block] : -INFINITY;
            const bool in = near > in_above, open = !in && near >= out_below;
            const uint ins = simd_or(uint(in) << lane), opens = simd_or(uint(open) << lane);
            if (listed && lane % BESIDE == 0) {
                entries[i / BESIDE] = eight | (ins >> lane & OF_EIGHT) << IN_FROM | (opens >> lane & OF_EIGHT) << OPEN_FROM;
            }
            sure += popcount(ins);
            // A block that the pass completes has its exact score already.
            const bool has = open && block >= choice.stored;
            if (has) {
                low = min(low, as_type<uint>(near));
                high = max(high, as_type<uint>(near));
            }
            left = opens & ~simd_or(uint(has) << lane);
        }
        while (true) {
            for (; left != 0 && waiting < AT_ONCE; left &= left - 1) {
                places[waiting++] = simd_shuffle(block, ushort(ctz(left)));
            }
            if (waiting == 0 || (waiting < AT_ONCE && !done)) {
                break;
            }
            for (uint i = waiting; i < AT_ONCE; ++i) {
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
            if (own % INDEX_HEADS == 0 && place < waiting) {
                own_scores[places[place % AT_ONCE]] = score;
                low = min(low, as_type<uint>(score));
                high = max(high, as_type<uint>(score));
            }
            waiting = 0;
        }
        if (done) {
            break;
        }
    }
    low = simd_min(low);
    high = simd_max(high);
    if (lane == 0) {
        before[0][simd] = sure;
        before[1][simd] = ~low;
        before[2][simd] = high;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    uint wanted = BUDGET - summed(before[0], lane);
    low = ~highest(before[1], lane);
    uint width = highest(before[2], lane) - low;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The place of the last wanted score among the exact ones of the open blocks.
    while (true) {
        const uint shift = shift_of<SIFT_BITS>(width);
        clear(bins, index);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = index; i < count * BESIDE; i += THREADS) {
            const uint entry = entries[i / BESIDE];
            if ((entry >> (OPEN_FROM + i % BESIDE) & 1) != 0) {
                const uint value = as_type<uint>(own_scores[(entry & ((1u << IN_FROM) - 1)) * BESIDE + i % BESIDE]);
                if (value >= low && value - low <= width) {
                    atomic_fetch_add_explicit(&bins[(value - low) >> shift], 1, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nth_from_above<SIFT_BINS>(bins, wanted, found, before[0], index, simd, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        low += found[0] << shift;
        width = (1u << shift) - 1;
        wanted = found[1];
        const bool last = shift == 0 || found[1] == found[2];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (last) {
            break;
        }
    }

    // Above the last band is in, and so are the first `wanted` blocks inside it. Each
    // thread takes a run of eights. A block's place is the number of earlier ones.
    const uint run = (count + THREADS - 1) / THREADS, start = min(index * run, count), end = min(start + run, count);
    uint2 sums = 0;
    for (uint i = start; i < end; ++i) {
        const uint entry = entries[i], eight = entry & ((1u << IN_FROM) - 1);
        uint ins = entry >> IN_FROM & OF_EIGHT, inside = 0;
        for (uint left = entry >> OPEN_FROM & OF_EIGHT; left != 0; left &= left - 1) {
            const uint bit = ctz(left), value = as_type<uint>(own_scores[eight * BESIDE + bit]);
            ins |= uint(value >= low && value - low > width) << bit;
            inside |= uint(value >= low && value - low <= width) << bit;
        }
        entries[i] = eight | ins << IN_FROM | inside << OPEN_FROM;
        sums += uint2(popcount(ins), popcount(inside));
    }
    const uint2 all = simd_sum(sums);
    if (lane == 0) {
        before[0][simd] = all.x;
        before[1][simd] = all.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint2 earlier = lane < NEAR_SIMDS ? uint2(before[0][lane % NEAR_SIMDS], before[1][lane % NEAR_SIMDS]) : uint2(0);
    sums = simd_shuffle(simd_prefix_exclusive_sum(earlier), ushort(simd)) + simd_prefix_exclusive_sum(sums);
    for (uint i = start; i < end; ++i) {
        const uint entry = entries[i], ins = entry >> IN_FROM & OF_EIGHT;
        for (uint left = ins | (entry >> OPEN_FROM & OF_EIGHT); left != 0; left &= left - 1) {
            const uint bit = ctz(left);
            const bool sure_one = (ins >> bit & 1) != 0;
            if (sure_one || sums.y < wanted) {
                list[sums.x + min(sums.y, wanted)] = ushort((entry & ((1u << IN_FROM) - 1)) * BESIDE + bit);
            }
            sums += sure_one ? uint2(1, 0) : uint2(0, 1);
        }
    }
    if (index == 0) {
        list[BUDGET] = ushort(complete);
    }
}

// The choice of 512 blocks of tokens for a row that sees more of them.
// choice.rs puts attention.metal before this source and compiles both in safe
// math. ../../../attention.md holds the design, and REFERENCE.md the formulas.
//
//   SCORERS   SIMD groups that score one run of blocks, 4 or 8
<<<<<<< HEAD
//   HELD      rows whose queries a lane of `lwie_choice_score` holds, 1 or 2
=======
>>>>>>> origin/main
//   COUNTERS  SIMD groups that choose the blocks of a row, 8, 16 or 32

#ifndef SCORERS
#define SCORERS 8
#endif
<<<<<<< HEAD
#ifndef HELD
#define HELD 2
#endif
=======
>>>>>>> origin/main
#ifndef COUNTERS
#define COUNTERS 32
#endif

constant constexpr uint INDEX_HEADS = 4;
<<<<<<< HEAD
// Partial sums of a score in one head.
constant constexpr uint SUMS = 16;
// Rows whose queries a group of `lwie_choice_score` keeps, and the blocks that one
// SIMD group scores at a time, so that it has 16 sums to finish for each half.
constant constexpr uint TOGETHER = 2 * HELD, TURN = 2 * SUMS / (HELD * INDEX_HEADS);
// Rows that a group of `lwie_choice_score_own` takes, and the blocks that one path
// of 16 rows can complete.
constant constexpr uint OWN_ROWS = 8, OWN = 4;

// What the kernels read. A pass holds the rows of a tree, with the table of
=======
// Rows that a group scores together. Their queries fill half of its memory.
constant constexpr uint TOGETHER = 8;
// Blocks that one path of 16 rows can complete.
constant constexpr uint OWN = 4;
constant constexpr uint RUN_BLOCKS = SCORERS * LANES;

// What both kernels read. A pass holds the rows of a tree, with the table of
>>>>>>> origin/main
// attention.metal. A prompt's rows follow each other and have no table, and all
// the blocks that they complete are in the extents already.
struct Choice {
    uint block;
    // The position of a row of depth zero.
    uint first;
    uint rows;
    // Blocks whose keys the extents hold.
    uint stored;
    // Scores from one row to the next.
    uint stride;
    uint tree;
<<<<<<< HEAD
    // The first row to score, and blocks for one group.
    uint start;
    uint run;
=======
>>>>>>> origin/main
    uint table[3 * ROWS];
};

uint depth_of(constant Choice &choice, uint row) {
    return choice.tree ? choice.table[3 * row] : row;
}

uint complete_of(constant Choice &choice, uint row) {
    return (choice.first + depth_of(choice, row) + 1) / POOL;
}

// The sum over the heads of the positive part of query times key, in the order
// of the reference: 16 partial sums for each head, added from the first.
float score_of(thread const float4 (&key)[INDEX_HEAD / 4], threadgroup const float4 (&queries)[INDEX_HEADS][INDEX_HEAD / 4]) {
    float score = 0;
    for (uint head = 0; head < INDEX_HEADS; ++head) {
        float4 partial[4] = {float4(0), float4(0), float4(0), float4(0)};
        for (uint i = 0; i < INDEX_HEAD / 16; ++i) {
            for (uint j = 0; j < 4; ++j) {
                partial[j] += key[4 * i + j] * queries[head][4 * i + j];
            }
        }
        float sum = 0;
        for (uint j = 0; j < 16; ++j) {
            sum += partial[j / 4][j % 4];
        }
        score += max(sum, 0.0f);
    }
    return score * precise::divide(1.0f, precise::sqrt(float(INDEX_HEAD)));
}

float4 wide(ushort4 bits) {
    return as_type<float4>(uint4(bits) << 16);
}

<<<<<<< HEAD
// Norms and rotates the index query of one head of a row.
void index_query(threadgroup float4 (&query)[INDEX_HEAD / 4], constant Choice &choice, uint row, uint head,
                 device const float *index_queries, device const float *query_norm, device const float *rotations, uint lane) {
    const uint place = choice.tree ? (choice.first + depth_of(choice, row)) % RING : row;
    float own[INDEX_PART];
    for (uint j = 0; j < INDEX_PART; ++j) {
        own[j] = index_queries[(row * INDEX_HEADS + head) * INDEX_HEAD + lane + LANES * j];
    }
    norm_and_rotate<INDEX_PART>(own, query_norm, rotations + place * 2 * PAIRS, lane);
    for (uint j = 0; j < INDEX_PART; ++j) {
        ((threadgroup float *)query)[lane + LANES * j] = own[j];
    }
}

// Scores the stored blocks for the rows from `start` on, `rows` of them. A lane
// computes one of the 16 partial sums, so it holds only its eighth of each query,
// in registers. Half a SIMD group reads one key. The 16 sums of a score then go
// through the memory of the group to one lane, which adds them from the first.
kernel void lwie_choice_score(device const float *index_queries [[buffer(0)]],
                              device const float *query_norm [[buffer(1)]],
                              device const float *rotations [[buffer(2)]],
                              device const float *waited [[buffer(3)]],
                              device const Extent *extents [[buffer(4)]],
                              device float *scores [[buffer(5)]],
                              constant Choice &choice [[buffer(6)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint STEPS = INDEX_HEAD / SUMS, PAIRS_READ = TURN / 2;
    threadgroup float4 queries[TOGETHER][INDEX_HEADS][INDEX_HEAD / 4];
    threadgroup float4 crossed[SCORERS][SUMS][LANES / 4];
    if (choice.stored == 0) {
        // Never so. The read keeps the binding, for which the command waits for the one before.
        scores[0] = waited[0];
        return;
    }
    const uint runs = (choice.stored + choice.run - 1) / choice.run;
    const uint first_row = group / runs * TOGETHER, part = group % runs, count = min(choice.rows - first_row, TOGETHER);
    for (uint task = simd; task < count * INDEX_HEADS; task += SCORERS) {
        index_query(queries[task / INDEX_HEADS][task % INDEX_HEADS], choice, choice.start + first_row + task / INDEX_HEADS,
                    task % INDEX_HEADS, index_queries, query_norm, rotations, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // SIMD groups beside each other read the same keys for other rows.
    const uint sides = count / HELD, side = simd % sides, own = lane % SUMS, second = lane / SUMS;
    float query[HELD][INDEX_HEADS][STEPS];
#pragma unroll
    for (uint row = 0; row < HELD; ++row) {
#pragma unroll
        for (uint head = 0; head < INDEX_HEADS; ++head) {
#pragma unroll
            for (uint i = 0; i < STEPS; ++i) {
                query[row][head][i] = ((threadgroup const float *)queries[side * HELD + row][head])[SUMS * i + own];
            }
        }
    }
    // The score that this lane finishes: its pair of keys, row and head.
    const uint pair = own / INDEX_HEADS / HELD, row = choice.start + first_row + side * HELD + own / INDEX_HEADS % HELD;
    const uint complete = min(choice.stored, complete_of(choice, row));
    const uint end = min((part + 1) * choice.run, choice.stored);
    for (uint block = part * choice.run + simd / sides * TURN; block < end; block += SCORERS / sides * TURN) {
        // The runs and the extents both start at whole turns.
        device const uchar *region = extents[block / BLOCKS].bytes + choice.block * REGION;
        device const ushort *keys = (device const ushort *)(region + INDEX) + block % BLOCKS * INDEX_HEAD + second * INDEX_HEAD + own;
#pragma unroll
        for (uint two = 0; two < PAIRS_READ; ++two) {
            float key[STEPS];
#pragma unroll
            for (uint i = 0; i < STEPS; ++i) {
                key[i] = as_type<float>(uint(keys[2 * two * INDEX_HEAD + SUMS * i]) << 16);
            }
#pragma unroll
            for (uint held = 0; held < HELD; ++held) {
#pragma unroll
                for (uint head = 0; head < INDEX_HEADS; ++head) {
                    float sum = key[0] * query[held][head][0];
#pragma unroll
                    for (uint i = 1; i < STEPS; ++i) {
                        sum += key[i] * query[held][head][i];
                    }
                    ((threadgroup float *)crossed[simd][(two * HELD + held) * INDEX_HEADS + head])[lane] = sum;
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float sum = 0;
#pragma unroll
        for (uint i = 0; i < SUMS / 4; ++i) {
            const float4 next = crossed[simd][own][second * (SUMS / 4) + i];
            sum += next.x;
            sum += next.y;
            sum += next.z;
            sum += next.w;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // The heads of a score lie in four lanes. The first one adds them in order.
        const float positive = max(sum, 0.0f);
        float score = positive;
        score += simd_shuffle_xor(positive, 1);
        score += simd_shuffle_xor(positive, 2);
        score += simd_shuffle_xor(positive, 3);
        const uint scored = block + 2 * pair + second;
        if (own % INDEX_HEADS == 0 && scored < complete) {
            scores[row * choice.stride + scored] = score * precise::divide(1.0f, precise::sqrt(float(INDEX_HEAD)));
        }
    }
}

// Scores the blocks that a path of the pass completes. It pools their keys itself,
// so this can run beside `lwie_attention_store`. One lane scores one block.
kernel void lwie_choice_score_own(device const float *index_queries [[buffer(0)]],
                                  device const float *query_norm [[buffer(1)]],
                                  device const float *index_norm [[buffer(2)]],
                                  device const float *rotations [[buffer(3)]],
                                  device const float *index_in [[buffer(4)]],
                                  device const float *open [[buffer(5)]],
                                  device float *scores [[buffer(6)]],
                                  constant Choice &choice [[buffer(7)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint index [[thread_index_in_threadgroup]],
                                  uint simd [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 queries[OWN_ROWS][INDEX_HEADS][INDEX_HEAD / 4];
    threadgroup ushort4 pooled[ROWS][INDEX_HEAD / 4];
    const uint start = group * OWN_ROWS, count = min(choice.rows - start, OWN_ROWS);
    for (uint task = simd; task < count * INDEX_HEADS; task += SCORERS) {
        index_query(queries[task / INDEX_HEADS][task % INDEX_HEADS], choice, start + task / INDEX_HEADS, task % INDEX_HEADS,
                    index_queries, query_norm, rotations, lane);
    }
    for (uint row = simd; row < choice.rows; row += SCORERS) {
        const Row place = row_of(choice.table, row);
        const uint position = choice.first + place.depth;
        if (position % POOL != POOL - 1) {
            continue;
        }
        float own[INDEX_PART];
        block_key(own, place, choice.first, position, open, index_in, index_norm, rotations, lane);
        for (uint j = 0; j < INDEX_PART; ++j) {
            ((threadgroup ushort *)pooled[row])[lane + LANES * j] = bf16(own[j]);
=======
// Scores the blocks of each row. One lane holds one block's key and scores it for
// eight rows. The last group of each eight rows scores the blocks that a path of
// the pass completes, and pools their keys itself, so this can run beside
// `lwie_attention_store`.
kernel void lwie_choice_score(device const float *index_queries [[buffer(0)]],
                              device const float *query_norm [[buffer(1)]],
                              device const float *index_norm [[buffer(2)]],
                              device const float *rotations [[buffer(3)]],
                              device const float *index_in [[buffer(4)]],
                              device const float *open [[buffer(5)]],
                              device const Extent *extents [[buffer(6)]],
                              device float *scores [[buffer(7)]],
                              constant Choice &choice [[buffer(8)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint index [[thread_index_in_threadgroup]],
                              uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 queries[TOGETHER][INDEX_HEADS][INDEX_HEAD / 4];
    threadgroup ushort4 pooled[ROWS][INDEX_HEAD / 4];
    const uint runs = (choice.stored + RUN_BLOCKS - 1) / RUN_BLOCKS, parts = runs + choice.tree;
    const uint start = group / parts * TOGETHER, part = group % parts, count = min(choice.rows - start, TOGETHER);

    for (uint task = simd; task < count * INDEX_HEADS; task += SCORERS) {
        const uint row = start + task / INDEX_HEADS;
        const uint place = choice.tree ? (choice.first + depth_of(choice, row)) % RING : row;
        float own[INDEX_PART];
        for (uint j = 0; j < INDEX_PART; ++j) {
            own[j] = index_queries[(row * INDEX_HEADS + task % INDEX_HEADS) * INDEX_HEAD + lane + LANES * j];
        }
        norm_and_rotate<INDEX_PART>(own, query_norm, rotations + place * 2 * PAIRS, lane);
        for (uint j = 0; j < INDEX_PART; ++j) {
            ((threadgroup float *)queries[task / INDEX_HEADS][task % INDEX_HEADS])[lane + LANES * j] = own[j];
        }
    }
    if (part == runs) {
        for (uint row = simd; row < choice.rows; row += SCORERS) {
            const Row place = row_of(choice.table, row);
            const uint position = choice.first + place.depth;
            if (position % POOL != POOL - 1) {
                continue;
            }
            float own[INDEX_PART];
            block_key(own, place, choice.first, position, open, index_in, index_norm, rotations, lane);
            for (uint j = 0; j < INDEX_PART; ++j) {
                ((threadgroup ushort *)pooled[row])[lane + LANES * j] = bf16(own[j]);
            }
>>>>>>> origin/main
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

<<<<<<< HEAD
    const uint row = index / OWN, scored = choice.stored + index % OWN;
    if (row >= count || scored >= complete_of(choice, start + row)) {
        return;
    }
    const uint last = row_of(choice.table, start + row).at(scored * POOL + POOL - 1 - choice.first);
    float4 key[INDEX_HEAD / 4];
    for (uint i = 0; i < INDEX_HEAD / 4; ++i) {
        key[i] = wide(pooled[last][i]);
    }
    scores[(start + row) * choice.stride + scored] = score_of(key, queries[row]);
=======
    float4 key[INDEX_HEAD / 4];
    if (part == runs) {
        const uint row = index / OWN, scored = choice.stored + index % OWN;
        if (row >= count || scored >= complete_of(choice, start + row)) {
            return;
        }
        const uint last = row_of(choice.table, start + row).at(scored * POOL + POOL - 1 - choice.first);
        for (uint i = 0; i < INDEX_HEAD / 4; ++i) {
            key[i] = wide(pooled[last][i]);
        }
        scores[(start + row) * choice.stride + scored] = score_of(key, queries[row]);
        return;
    }
    const uint scored = part * RUN_BLOCKS + index;
    if (scored >= choice.stored) {
        return;
    }
    device const uchar *region = extents[scored / BLOCKS].bytes + choice.block * REGION;
    device const ushort4 *stored = (device const ushort4 *)(region + INDEX) + scored % BLOCKS * (INDEX_HEAD / 4);
    for (uint i = 0; i < INDEX_HEAD / 4; ++i) {
        key[i] = wide(stored[i]);
    }
    for (uint row = 0; row < count; ++row) {
        if (scored < complete_of(choice, start + row)) {
            scores[(start + row) * choice.stride + scored] = score_of(key, queries[row]);
        }
    }
>>>>>>> origin/main
}

// Lists the best 512 blocks of a row in the order of the text, the earlier block
// first among equal scores, and after them the block of the tokens past the last
// complete one. One group takes a row.
//
// A score is not negative, so its bits order as it does. Each turn counts the
// scores of a band in 4,096 bins of equal width and goes on inside the bin of
// the last wanted score, until the bin holds one value or only wanted scores.
kernel void lwie_choice_select(device const uint *scores [[buffer(0)]],
                               device ushort *chosen [[buffer(1)]],
                               constant Choice &choice [[buffer(2)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint index [[thread_index_in_threadgroup]],
                               uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint SIMD_GROUPS = COUNTERS, THREADS = SIMD_GROUPS * LANES, BITS = 12, BINS = 1 << BITS, SHARE = BINS / THREADS;
    threadgroup atomic_uint bins[BINS];
    threadgroup uint before[2][SIMD_GROUPS];
    threadgroup uint found[3];
    const uint complete = complete_of(choice, row);
    device ushort *list = chosen + row * LIST;
    if (complete <= BUDGET) {
        for (uint i = index; i <= complete; i += THREADS) {
            list[i] = ushort(i);
        }
        return;
    }
    device const uint *score = scores + row * choice.stride;

    uint largest = 0;
    for (uint i = index; i < complete; i += THREADS) {
        largest = max(largest, score[i]);
    }
    largest = simd_max(largest);
    if (lane == 0) {
        before[0][simd] = largest;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    largest = simd_max(lane < SIMD_GROUPS ? before[0][lane % SIMD_GROUPS] : 0);

    // The band is `low` to `low + width`. Scores above it are chosen.
    uint low = 0, width = largest, wanted = BUDGET;
    while (true) {
        const uint used = 32 - clz(width), shift = used > BITS ? used - BITS : 0;
        for (uint i = index; i < BINS; i += THREADS) {
            atomic_store_explicit(&bins[i], 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = index; i < complete; i += THREADS) {
            const uint above = score[i] - low;
            if (score[i] >= low && above <= width) {
                atomic_fetch_add_explicit(&bins[above >> shift], 1, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Each thread adds its bins, the highest first.
        uint held[SHARE], sum = 0;
        for (uint i = 0; i < SHARE; ++i) {
            held[i] = atomic_load_explicit(&bins[BINS - 1 - (index * SHARE + i)], memory_order_relaxed);
            sum += held[i];
        }
        const uint all = simd_sum(sum);
        if (lane == 0) {
            before[0][simd] = all;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint higher = simd_shuffle(simd_prefix_exclusive_sum(lane < SIMD_GROUPS ? before[0][lane % SIMD_GROUPS] : 0), ushort(simd)) + simd_prefix_exclusive_sum(sum);
        for (uint i = 0; i < SHARE; ++i) {
            if (higher < wanted && higher + held[i] >= wanted) {
                found[0] = BINS - 1 - (index * SHARE + i);
                found[1] = wanted - higher;
                found[2] = held[i];
            }
            higher += held[i];
        }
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

    // Each SIMD group takes a run of words of 32 blocks. A chosen block's place is
    // the number of earlier ones: those above the band, and those in it while some
    // of them are wanted.
    const uint words = (complete + LANES - 1) / LANES, share = (words + SIMD_GROUPS - 1) / SIMD_GROUPS;
    const uint from = min(simd * share, words), to = min(from + share, words);
    uint above = 0, inside = 0;
    for (uint word = from; word < to; ++word) {
        const uint i = word * LANES + lane, value = i < complete ? score[i] : 0;
        const bool known = i < complete && value >= low;
        above += known && value - low > width;
        inside += known && value - low <= width;
    }
    above = simd_sum(above);
    inside = simd_sum(inside);
    if (lane == 0) {
        before[0][simd] = above;
        before[1][simd] = inside;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    above = simd_shuffle(simd_prefix_exclusive_sum(lane < SIMD_GROUPS ? before[0][lane % SIMD_GROUPS] : 0), ushort(simd));
    inside = simd_shuffle(simd_prefix_exclusive_sum(lane < SIMD_GROUPS ? before[1][lane % SIMD_GROUPS] : 0), ushort(simd));
    for (uint word = from; word < to; ++word) {
        const uint i = word * LANES + lane, value = i < complete ? score[i] : 0;
        const bool known = i < complete && value >= low;
        const uint is_above = known && value - low > width, is_inside = known && value - low <= width;
        const uint earlier_above = above + simd_prefix_exclusive_sum(is_above);
        const uint earlier_inside = inside + simd_prefix_exclusive_sum(is_inside);
        if (is_above || (is_inside && earlier_inside < wanted)) {
            list[earlier_above + min(earlier_inside, wanted)] = ushort(i);
        }
        above += simd_sum(is_above);
        inside += simd_sum(is_inside);
    }
    if (index == 0) {
        list[BUDGET] = ushort(complete);
    }
}

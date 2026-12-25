// Attention from a tile of rows and one key head, in one kernel and without stored
// scores. attention.rs puts attention.metal and shared.metal before this source.
//
// A tile has the eight query heads of `TOGETHER` neighboring rows. A group takes
// eight pages of 32 entries in a turn, one for each SIMD group. Each scores its page
// and leaves the weights in the memory of the group. Then each adds 32 dimensions of
// the values of all eight pages to sums that stay in the operands of the matrix units.
// So the queries are read once for a page, and a score never leaves the registers.
//
// A weight is 2^(score - reference) in FP16, with the scale of its value. The first
// turn that has entries of a row sets the row's reference, which
// makes its largest weight there 2^`HIGHEST`. If a later weight does not fit in FP16, that turn runs again,
// and only the rows with such a weight take a new reference and shrink their sums.
// So over the whole history the bits of a row do not depend on the rows beside it. A
// joined list has the blocks of all its rows, and their places change how the sums
// round. So attention.rs joins the rows of a set by their positions.
//
//   CHOSEN     0: the entries are the tokens of the history. 1: they are those of a list
//              of blocks, the row's own with a TOGETHER of 1, or else the one of
//              `lwie_prompt_join`
//   LOADS      0: the matrix units read keys and values from where they lie. 1: the lanes
//              load them into the operands of the matrix units, as every list needs
//   TOGETHER   rows of a tile, 1, 2 or 4
//   ROOM       the logarithm, to the base 2, of how far the weights of a row may grow
//              past those of its first turn before it needs a new reference, 1 to 11
//   SIDES_APART  1: groups that run beside each other read the same key head. 0: the
//              two heads take turns
//   ADDS       0 leaves the values out, to time the scores alone

#ifndef LOADS
#define LOADS CHOSEN
#endif
#ifndef ROOM
#define ROOM 11
#endif
#ifndef SIDES_APART
#define SIDES_APART 1
#endif
#ifndef ADDS
#define ADDS 1
#endif

// Rows that a lane has sums of. Each has eight in two runs of four columns.
constant constexpr uint OWN_ROWS = SET / 8, OWN_RUNS = 2, RUN_COLUMNS = 4;
// The logarithm of a row's largest weight after it takes a reference, and the least
// weight that asks for a new one. FP16 ends just below 2^16.
constant constexpr float HIGHEST = 4.0f, MOST_WEIGHT = float(1 << (4 + ROOM));
// The least scale that counts for the reference.
constant constexpr float LEAST_SCALE = 0x1p-15f;
// Larger scores than this over the reference always ask for another reference.
constant constexpr float MOST_SCORE = 31.0f;
// From a product of a key to the logarithm of its weight. The root of a head is 16.
constant constexpr float TO_LOG2 = 1.44269504088896340736f / 16.0f;

struct TileMemory {
    half weights[GROUP_SIMDS][SET][PAGE];
    float reduced[GROUP_SIMDS][SET];
    float reference[SET];
    float sums[SET];
    float shrink[SET];
    atomic_uint raised;
};

template <typename T>
using Operand = remove_addrspace_t<T>;

typedef tensor<threadgroup half, extents<int, PAGE, SET>, tensor_inline> TileWeights;
constant constexpr auto TILE_SUMS =
    matmul2d_descriptor(SET, LANES, PAGE, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
#if LOADS
typedef tensor<device bfloat, extents<int, LANES, SET>, tensor_inline> TileQueries;
constant constexpr auto TILE_SCORES =
    matmul2d_descriptor(SET, PAGE, LANES, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
#else
typedef tensor<device bfloat, extents<int, HEAD, SET>, tensor_inline> TileQueries;
typedef tensor<device int8_t, extents<int, HEAD, PAGE>, tensor_inline> TileKeys;
typedef tensor<device int8_t, extents<int, PAGE, LANES>, tensor_inline> TileValues;
constant constexpr auto TILE_SCORES =
    matmul2d_descriptor(SET, PAGE, HEAD, false, true, false, matmul2d_descriptor::mode::multiply);
#endif

// The first column and row of a lane's elements, in the sums and in the operands. A
// lane has rows y + 8 r, and of each the columns x to x + 3 and x + 16 to x + 19.
inline uint2 tile_place(uint lane) {
    return uint2((lane >> 3 & 1) * 8 + (lane & 1) * 4, (lane >> 4 & 1) * 4 + (lane >> 1 & 3));
}

// The first element of a run of columns in one of the lane's rows.
constexpr ushort tile_element(uint row, uint run) {
    return ushort(row / 2 * 16 + run * 8 + row % 2 * 4);
}

// The four lanes that share a row's elements differ in bits 0 and 3.
inline float row_sum(float value) {
    value += simd_shuffle_xor(value, ushort(1));
    return value + simd_shuffle_xor(value, ushort(8));
}

inline float row_max(float value) {
    value = max(value, simd_shuffle_xor(value, ushort(1)));
    return max(value, simd_shuffle_xor(value, ushort(8)));
}

// The four entries of a block of tokens, which has the entry that `four` takes.
struct Four {
    uint token;  // the first. Token 0 where the tile has no such entries
    uint rows;   // a bit for each row of the tile that may see them
};

struct TileEntries {
    device const Extent *extents;
    uint block, side, position, rows, entries;
#if CHOSEN && TOGETHER == 1
    device const ushort *list;
    Four four(uint entry) const thread {
        const bool held = entry < entries;
        return {held ? uint(list[entry / POOL]) * POOL : 0, held ? 1u : 0u};
    }
#elif CHOSEN
    device const uint *list;
    Four four(uint entry) const thread {
        const uint listed = entry < entries ? list[1 + entry / POOL] : 0;
        return {(listed >> 4) * POOL, listed & 15};
    }
#else
    Four four(uint entry) const thread {
        const bool held = entry < entries;
        return {held ? entry / POOL * POOL : 0, held ? (1u << TOGETHER) - 1 : 0u};
    }
#endif
    device const uchar *of(uint token) const thread { return region_of(extents, block, token); }
    float4 scales(uint token, ulong part) const thread {
        return float4(*(device const packed_float4 *)(of(token) + part + (side * EXTENT + token % EXTENT) * sizeof(float)));
    }
    device const uchar *key(uint token) const thread {
        return of(token) + KEYS + (ulong(side) * EXTENT + token % EXTENT) * HEAD;
    }
    // The codes of a block's four tokens for one dimension of the values, or those of the
    // whole page for the dimensions from there on. They lie together in the store.
    device const uchar *values(uint token, uint dimension) const thread {
        const uint slot = token % EXTENT;
        return of(token) + VALUES + ulong(side) * EXTENT * HEAD + (slot / RUN * HEAD + dimension) * RUN + slot % RUN;
    }
};

kernel void lwie_prompt_tile(device const Extent *extents_in [[buffer(0)]],
                             device bfloat *queries [[buffer(1)]],
                             device const float *queries_in [[buffer(2)]],
                             device bfloat *output [[buffer(3)]],
#if CHOSEN && TOGETHER == 1
                             device const ushort *lists [[buffer(4)]],
                             constant Chosen &pass [[buffer(5)]],
#elif CHOSEN
                             device const uint *lists [[buffer(4)]],
                             constant Chosen &pass [[buffer(5)]],
#else
                             constant Chosen &pass [[buffer(4)]],
#endif
                             uint group [[threadgroup_position_in_grid]],
                             uint thread_index [[thread_index_in_threadgroup]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup TileMemory memory;
    const uint tiles = (pass.rows + TOGETHER - 1) / TOGETHER;
    const uint side = SIDES_APART ? group / tiles : group % KV_HEADS;
    const uint first = (SIDES_APART ? group % tiles : group / KV_HEADS) * TOGETHER;
    const uint rows = min(pass.rows - first, uint(TOGETHER)), position = pass.first + first;
#if CHOSEN && TOGETHER == 1
    const uint seen_by_row = position + 1;
    const TileEntries at_entries{extents_in, pass.block, side, position, rows,
                                 min(seen_by_row / POOL, BUDGET) * POOL + seen_by_row % POOL, lists + first * LIST};
#elif CHOSEN
    device const uint *list = lists + first / TOGETHER * JOINED;
    const TileEntries at_entries{extents_in, pass.block, side, position, rows, list[0] * POOL, list};
#else
    const TileEntries at_entries{extents_in, pass.block, side, position, rows, position + rows};
#endif
    const uint pages = (at_entries.entries + PAGE - 1) / PAGE;
    const uint2 place = tile_place(lane);
    device bfloat *own_queries = queries + (side * pass.rows + first) * SHARED * HEAD;

    matmul2d<TILE_SCORES, execution_simdgroup> score;
    matmul2d<TILE_SUMS, execution_simdgroup> add;
#if LOADS
    auto keys = score.template get_right_input_cooperative_tensor<bfloat, int8_t, float>();
    auto values = add.template get_right_input_cooperative_tensor<half, int8_t, float>();
    auto total = add.template get_destination_cooperative_tensor<TileWeights, Operand<decltype(values)>, float>();
#else
    auto total = add.template get_destination_cooperative_tensor<TileWeights, TileValues, float>();
#endif
    const auto each_element = [&](auto run_element) __attribute__((always_inline)) {
#pragma unroll
        for (uint r = 0; r < OWN_ROWS; ++r)
#pragma unroll
            for (uint j = 0; j < OWN_RUNS; ++j)
#pragma unroll
                for (uint i = 0; i < RUN_COLUMNS; ++i)
                    run_element(total, ushort(tile_element(r, j) + i), place.y + 8 * r, place.x + 16 * j + i);
    };
    const auto clear = [&](thread auto &sums) __attribute__((always_inline)) {
#pragma unroll
        for (ushort e = 0; e < 16 * ((OWN_ROWS + 1) / 2); ++e) sums[e] = 0.0f;
    };
    clear(total);
    if (thread_index < SET) {
        memory.reference[thread_index] = LOWEST;
        memory.sums[thread_index] = 0.0f;
    }
    if (thread_index == 0) atomic_store_explicit(&memory.raised, ~0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The first turn gives every row its reference.
    bool raise = true;
    for (uint turn = 0; turn < pages;) {
        const uint page = turn + simd;
        const bool held = page < pages;
#if LOADS
        auto scores = score.template get_destination_cooperative_tensor<TileQueries, Operand<decltype(keys)>, float>();
        clear(scores);
        if (held) {
            device const uchar *own[4];
#pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const uint entry = page * PAGE + place.y + 8 * j;
                own[j] = at_entries.key(at_entries.four(entry).token + entry % POOL) + place.x;
            }
#pragma unroll
            for (uint step = 0; step < HEAD / LANES; ++step) {
#pragma unroll
                for (uint h = 0; h < 2; ++h)
#pragma unroll
                    for (uint j = 0; j < 4; ++j) {
                        const char4 codes = as_type<char4>(*(device const uint *)(own[j] + step * LANES + h * 16));
#pragma unroll
                        for (uint i = 0; i < 4; ++i) keys[ushort(16 * h + 4 * j + i)] = codes[i];
                    }
                TileQueries left(own_queries + step * LANES, extents<int, LANES, SET>(), array<int, 2>{1, int(HEAD)});
                score.run(left, keys, scores);
            }
        }
#else
        auto scores = score.template get_destination_cooperative_tensor<TileQueries, TileKeys, float>();
        if (held) {
            TileQueries left(own_queries, extents<int, HEAD, SET>(), array<int, 2>{1, int(HEAD)});
            TileKeys right((device int8_t *)const_cast<device uchar *>(at_entries.key(page * PAGE)), extents<int, HEAD, PAGE>(), array<int, 2>{1, int(HEAD)});
            score.run(left, right, scores);
        }
#endif
        // For each run of the lane its tokens, and the scales of their keys and values.
        Four fours[OWN_RUNS];
        float4 key_scales[OWN_RUNS], value_scales[OWN_RUNS];
#pragma unroll
        for (uint j = 0; j < OWN_RUNS; ++j) {
            fours[j] = at_entries.four(page * PAGE + place.x + 16 * j);
            key_scales[j] = at_entries.scales(fours[j].token, KEY_SCALES) * TO_LOG2;
            value_scales[j] = at_entries.scales(fours[j].token, VALUE_SCALES);
        }
        const auto seen = [&](uint head, uint j) __attribute__((always_inline)) {
            const uint row = head / SHARED;
            const bool may = row < rows && (fours[j].rows >> row & 1) != 0;
            return bool4(may) && fours[j].token + uint4(0, 1, 2, 3) <= uint4(position + row);
        };
        const auto scored = [&](uint r, uint j) __attribute__((always_inline)) {
            const ushort e = tile_element(r, j);
            return float4(scores[e], scores[ushort(e + 1)], scores[ushort(e + 2)], scores[ushort(e + 3)]) * key_scales[j];
        };

        if (raise) {
#pragma unroll
            for (uint r = 0; r < OWN_ROWS; ++r) {
                const uint head = place.y + 8 * r;
                float4 largest = LOWEST;
#pragma unroll
                for (uint j = 0; j < OWN_RUNS; ++j)
                    largest = max(largest, select(float4(LOWEST), scored(r, j) + log2(max(value_scales[j], float4(LEAST_SCALE))), seen(head, j)));
                const float highest = row_max(max(max(largest.x, largest.y), max(largest.z, largest.w)));
                if (place.x == 0) memory.reduced[simd][head] = highest;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (thread_index < SET) {
                const float before = memory.reference[thread_index];
                float highest = LOWEST;
                if ((atomic_load_explicit(&memory.raised, memory_order_relaxed) >> thread_index & 1) != 0) {
#pragma unroll
                    for (uint i = 0; i < GROUP_SIMDS; ++i) highest = max(highest, memory.reduced[i][thread_index]);
                }
                const float after = highest > LOWEST ? max(before, highest - HIGHEST) : before;
                // Nothing was added before the first reference.
                const float shrink = before > LOWEST ? exp2(before - after) : 1.0f;
                memory.reference[thread_index] = after;
                memory.shrink[thread_index] = shrink;
                memory.sums[thread_index] *= shrink;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (thread_index == 0) atomic_store_explicit(&memory.raised, 0, memory_order_relaxed);
            each_element([&](thread auto &sums, ushort e, uint head, uint) __attribute__((always_inline)) { sums[e] *= memory.shrink[head]; });
        }

        uint raised = 0;
#pragma unroll
        for (uint r = 0; r < OWN_ROWS; ++r) {
            const uint head = place.y + 8 * r;
            float4 sum = 0.0f, largest = 0.0f;
#pragma unroll
            for (uint j = 0; j < OWN_RUNS; ++j) {
                const float4 over = min(scored(r, j) - memory.reference[head], float4(MOST_SCORE));
                const float4 weight = select(float4(0.0f), exp2(over), seen(head, j));
                sum += weight;
                largest = max(largest, weight * max(value_scales[j], float4(LEAST_SCALE)));
                // A token that the row does not see weighs nothing, whatever its scale holds.
                *(threadgroup half4 *)(memory.weights[simd][head] + place.x + 16 * j) =
                    select(half4(0.0h), half4(weight * value_scales[j]), seen(head, j));
            }
            if (max(max(largest.x, largest.y), max(largest.z, largest.w)) >= MOST_WEIGHT) raised |= 1u << head;
            const float all = row_sum(sum.x + sum.y + sum.z + sum.w);
            if (place.x == 0) memory.reduced[simd][head] = held ? all : 0.0f;
        }
        if (!raise && held && raised != 0) atomic_fetch_or_explicit(&memory.raised, raised, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!raise && atomic_load_explicit(&memory.raised, memory_order_relaxed) != 0) {
            raise = true;
            continue;
        }
        raise = false;
        if (thread_index < SET) {
            float sum = memory.sums[thread_index];
#pragma unroll
            for (uint i = 0; i < GROUP_SIMDS; ++i) sum += memory.reduced[i][thread_index];
            memory.sums[thread_index] = sum;
        }

        for (uint p = 0; ADDS && p < GROUP_SIMDS && turn + p < pages; ++p) {
            TileWeights left(&memory.weights[p][0][0], extents<int, PAGE, SET>(), array<int, 2>{1, int(PAGE)});
#if LOADS
#pragma unroll
            for (uint h = 0; h < 2; ++h) {
                const uint token = at_entries.four((turn + p) * PAGE + 16 * h + place.x).token;
                device const uchar *own = at_entries.values(token, simd * LANES + place.y);
#pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const char4 codes = as_type<char4>(*(device const uint *)(own + 8 * j * RUN));
#pragma unroll
                    for (uint i = 0; i < 4; ++i) values[ushort(16 * h + 4 * j + i)] = codes[i];
                }
            }
            add.run(left, values, total);
#else
            device const uchar *own = at_entries.values((turn + p) * PAGE, simd * LANES);
            TileValues right((device int8_t *)const_cast<device uchar *>(own), extents<int, PAGE, LANES>(), array<int, 2>{1, int(PAGE)});
            add.run(left, right, total);
#endif
        }
        // The weights of the next turn take the place of these.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        turn += GROUP_SIMDS;
    }

    each_element([&](thread auto &sums, ushort e, uint head, uint column) __attribute__((always_inline)) {
        const uint row = head / SHARED;
        if (row >= rows) return;
        const uint index = (first + row) * HEADS + side * SHARED + head % SHARED, dimension = simd * LANES + column;
        const float gate = queries_in[(2 * index + 1) * HEAD + dimension];
        output[index * HEAD + dimension] = bfloat(sums[e] / memory.sums[head] / (1.0f + exp(-gate)));
    });
}

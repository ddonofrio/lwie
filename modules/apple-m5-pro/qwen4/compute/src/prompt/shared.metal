// Attention from neighboring rows of a prompt over one list of blocks. attention.rs
// puts attention.metal before this source, and choice.metal chose the blocks.
//
// The rows after each other choose nearly the same blocks. A set of `TOGETHER` rows
// reads all the blocks that any of them chose, once, and a mask keeps each row to
// its own. The scores, the weights and the sums stay in the memory of a group, so
// the attention of a whole chunk is one dispatch.
//
//   TOGETHER   rows of a set, 1, 2 or 4

#ifndef TOGETHER
#define TOGETHER 4
#endif

// The heads of a set that share a key head.
constant constexpr uint SET = TOGETHER * SHARED;
// Places for a set in the joined lists. The first has the number of blocks. Each
// other one has a block, and a bit for each row that chose it.
constant constexpr uint JOINED = TOGETHER * LIST;
// Tokens of the list that a group takes at a time, and those that a SIMD group scores.
constant constexpr uint TURN = 128, SCORED = TURN / GROUP_SIMDS;
// Tokens whose values a SIMD group adds at a time.
constant constexpr uint ADDED = 64;
constant constexpr uint THREADS = GROUP_SIMDS * LANES;
// Below any score.
constant constexpr float LOWEST = -1e30f;

struct Chosen {
    uint block;  // among the attention blocks
    uint first;  // position of the first row
    uint rows;
};

// Joins the lists of the rows of a set. A group takes a set.
kernel void lwie_prompt_join(device const ushort *lists [[buffer(0)]],
                             device uint *joined [[buffer(1)]],
                             device atomic_uint *counted [[buffer(2)]],
                             constant Chosen &pass [[buffer(3)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint index [[thread_index_in_threadgroup]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    // Four bits for each block of the longest history and the one after it.
    constexpr uint EACH = 8, WORDS = 131072 / POOL / EACH + 1;
    threadgroup atomic_uint chosen[WORDS];
    threadgroup uint before[GROUP_SIMDS];
    const uint first = group * TOGETHER, count = min(pass.rows - first, uint(TOGETHER));
    const uint words = (pass.first + first + count) / POOL / EACH + 1;
    for (uint word = index; word < words; word += THREADS) {
        atomic_store_explicit(&chosen[word], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint row = 0; row < count; ++row) {
        const uint seen = pass.first + first + row + 1, listed = min(seen / POOL, BUDGET) + (seen % POOL != 0);
        for (uint i = index; i < listed; i += THREADS) {
            const uint block = lists[(first + row) * LIST + i];
            atomic_fetch_or_explicit(&chosen[block / EACH], 1u << (block % EACH * 4 + row), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint share = (words + THREADS - 1) / THREADS, from = min(index * share, words), to = min(from + share, words);
    uint found = 0;
    for (uint word = from; word < to; ++word) {
        const uint rows = atomic_load_explicit(&chosen[word], memory_order_relaxed);
        found += popcount((rows | rows >> 1 | rows >> 2 | rows >> 3) & 0x11111111u);
    }
    const uint all = simd_sum(found);
    if (lane == 0) before[simd] = all;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint earlier = simd_prefix_exclusive_sum(lane < GROUP_SIMDS ? before[lane % GROUP_SIMDS] : 0);
    const uint total = simd_sum(lane < GROUP_SIMDS ? before[lane % GROUP_SIMDS] : 0);
    device uint *output = joined + group * JOINED;
    if (index == 0) {
        output[0] = total;
        atomic_fetch_add_explicit(&counted[0], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&counted[1], total, memory_order_relaxed);
    }
    uint place = 1 + simd_shuffle(earlier, ushort(simd)) + simd_prefix_exclusive_sum(found);
    for (uint word = from; word < to; ++word) {
        const uint rows = atomic_load_explicit(&chosen[word], memory_order_relaxed);
        for (uint i = 0; i < EACH; ++i) {
            const uint mask = rows >> (4 * i) & 15;
            if (mask != 0) output[place++] = (word * EACH + i) << 4 | mask;
        }
    }
}

// Rounds the queries and puts those of the rows that share a key head together.
kernel void lwie_prompt_sides(device const float4 *input [[buffer(0)]],
                              device bfloat4 *output [[buffer(1)]],
                              constant Chosen &pass [[buffer(2)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint index [[thread_index_in_threadgroup]]) {
    // A group takes four heads.
    const uint head = group * 4 + index / (HEAD / 4), row = head / HEADS, side = head % HEADS / SHARED;
    output[((side * pass.rows + row) * SHARED + head % SHARED) * (HEAD / 4) + index % (HEAD / 4)] =
        bfloat4(input[head * (HEAD / 4) + index % (HEAD / 4)]);
}

typedef tensor<device bfloat, extents<int, LANES, SET>, tensor_inline> SetQueries;
typedef tensor<threadgroup int8_t, extents<int, LANES, SCORED>, tensor_inline> SetKeys;
typedef tensor<threadgroup bfloat, extents<int, ADDED, SET>, tensor_inline> SetWeights;
typedef tensor<threadgroup int8_t, extents<int, ADDED, LANES>, tensor_inline> SetValues;
constant constexpr auto SET_SCORES =
    matmul2d_descriptor(SET, SCORED, LANES, false, true, false, matmul2d_descriptor::mode::multiply);
constant constexpr auto SET_SUMS =
    matmul2d_descriptor(SET, LANES, ADDED, false, true, false, matmul2d_descriptor::mode::multiply);
// The most sums that a lane holds, with room for places that hold none.
constant constexpr ushort SET_HELD = 64;

// A group adds the values for a set of rows and one key head, and applies the gate
// of each query head. It takes 128 tokens of the list at a time: each SIMD group
// scores 16 of them, then weighs all for every eighth query head, and then adds 32
// dimensions of all their values. The largest score so far is the reference of the
// weights. Where a turn has a larger one, the sums before it shrink to the new one.
kernel void lwie_prompt_share(device const Extent *extents_in [[buffer(0)]],
                              device bfloat *queries [[buffer(1)]],
                              device const uint *joined [[buffer(2)]],
                              device const float *queries_in [[buffer(3)]],
                              device bfloat *output [[buffer(4)]],
                              constant Chosen &pass [[buffer(5)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    // The scores of a turn, and then the codes of its values.
    threadgroup float scores[THREADS * ADDED / 4];
    threadgroup uint keys[GROUP_SIMDS][SCORED * LANES / 4];
    threadgroup bfloat weights[SET][TURN];
    // What the sums before a turn shrink by, and at the end the sum of the weights.
    threadgroup float factors[SET];
    const uint side = group % KV_HEADS, first = group / KV_HEADS * TOGETHER;
    device const uint *list = joined + group / KV_HEADS * JOINED;
    const uint entries = list[0] * POOL;
    device bfloat *own_queries = queries + (side * pass.rows + first) * SHARED * HEAD;

    matmul2d<SET_SCORES, execution_simdgroup> score;
    matmul2d<SET_SUMS, execution_simdgroup> add;
    auto part = add.template get_destination_cooperative_tensor<SetWeights, SetValues, float>();
    float totals[SET_HELD] = {};
    // Of the query heads that this SIMD group weighs.
    constexpr uint WEIGHED = (SET + GROUP_SIMDS - 1) / GROUP_SIMDS;
    float highest[WEIGHED], sums[WEIGHED];
#pragma unroll
    for (uint i = 0; i < WEIGHED; ++i) {
        highest[i] = LOWEST;
        sums[i] = 0.0f;
    }

    for (uint turn = 0; turn < entries; turn += TURN) {
        {
            // Two lanes read the 32 codes of a key. Past the end of the list they read
            // its first token, and the masks leave it out.
            const uint entry = turn + simd * SCORED + lane / 2, listed = entry < entries ? list[1 + entry / POOL] : 0;
            const uint token = (listed >> 4) * POOL + entry % POOL;
            device const uchar *own = region_of(extents_in, pass.block, token) + KEYS + (ulong(side) * EXTENT + token % EXTENT) * HEAD;
            auto found = score.template get_destination_cooperative_tensor<SetQueries, SetKeys, float>();
            float dots[SET_HELD] = {};
            if (turn + simd * SCORED < entries) {
#pragma unroll
                for (uint step = 0; step < HEAD / LANES; ++step) {
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    *(threadgroup uint4 *)(keys[simd] + lane * 4) = *(device const uint4 *)(own + step * LANES + lane % 2 * 16);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    SetQueries left(own_queries + step * LANES, extents<int, LANES, SET>(), array<int, 2>{1, int(HEAD)});
                    SetKeys right((threadgroup int8_t *)keys[simd], extents<int, LANES, SCORED>(), array<int, 2>{1, int(LANES)});
                    score.run(left, right, found);
#pragma unroll
                    for (ushort e = 0; e < SET_HELD; ++e)
                        if (e < found.get_capacity()) dots[e] += float(found[e]);
                }
            }
#pragma unroll
            for (ushort e = 0; e < SET_HELD; ++e) {
                const ushort2 at = held_place(found, e);
                if (at.y < SET) scores[at.y * TURN + simd * SCORED + at.x] = dots[e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // The rows that see each token of this lane, and the scales of its key and value.
        constexpr uint OWN = TURN / LANES;
        uint seen_by[OWN];
        float key_scales[OWN], value_scales[OWN];
#pragma unroll
        for (uint i = 0; i < OWN; ++i) {
            const uint entry = turn + i * LANES + lane, listed = entry < entries ? list[1 + entry / POOL] : 0;
            const uint token = (listed >> 4) * POOL + entry % POOL, slot = side * EXTENT + token % EXTENT;
            // The last block of a row can hold tokens after it.
            const uint later = token > pass.first + first ? token - pass.first - first : 0;
            seen_by[i] = (listed & 15) >> later << later;
            device const uchar *stored = region_of(extents_in, pass.block, token);
            // The square root of a head is 16.
            key_scales[i] = ((device const float *)(stored + KEY_SCALES))[slot] * 0.0625f;
            value_scales[i] = ((device const float *)(stored + VALUE_SCALES))[slot];
        }
#pragma unroll
        for (uint i = 0; i < WEIGHED; ++i) {
            const uint head = i * GROUP_SIMDS + simd, row = head / SHARED;
            if (head >= SET) continue;
            float own[OWN], largest = highest[i];
#pragma unroll
            for (uint j = 0; j < OWN; ++j) {
                own[j] = scores[head * TURN + j * LANES + lane] * key_scales[j];
                largest = max(largest, (seen_by[j] >> row & 1) != 0 ? own[j] : LOWEST);
            }
            largest = simd_max(largest);
            float sum = 0.0f;
#pragma unroll
            for (uint j = 0; j < OWN; ++j) {
                const float weight = (seen_by[j] >> row & 1) != 0 ? exp(own[j] - largest) : 0.0f;
                sum += weight;
                weights[head][j * LANES + lane] = bfloat(weight * value_scales[j]);
            }
            const float factor = exp(highest[i] - largest);
            sums[i] = sums[i] * factor + simd_sum(sum);
            highest[i] = largest;
            if (lane == 0) factors[head] = factor;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
        for (ushort e = 0; e < SET_HELD; ++e) {
            const ushort2 at = held_place(part, e);
            if (at.y < SET) totals[e] *= factors[at.y];
        }
        threadgroup uint *codes = (threadgroup uint *)scores + simd * (LANES * ADDED / 4);
        for (uint piece = 0; piece < TURN / ADDED && turn + piece * ADDED < entries; ++piece) {
            // Each lane has a dimension, whose codes lie together for the four tokens of a block.
            simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
            for (uint i = 0; i < ADDED / POOL; ++i) {
                const uint entry = turn + piece * ADDED + i * POOL, listed = entry < entries ? list[1 + entry / POOL] : 0;
                const uint token = (listed >> 4) * POOL, slot = token % EXTENT;
                device const uchar *stored = region_of(extents_in, pass.block, token) + VALUES + ulong(side) * EXTENT * HEAD;
                codes[lane * (ADDED / POOL) + i] =
                    *(device const uint *)(stored + ulong(slot / PAGE * HEAD + simd * LANES + lane) * PAGE + slot % PAGE);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            SetWeights left(&weights[0][piece * ADDED], extents<int, ADDED, SET>(), array<int, 2>{1, int(TURN)});
            SetValues right((threadgroup int8_t *)codes, extents<int, ADDED, LANES>(), array<int, 2>{1, int(ADDED)});
            add.run(left, right, part);
#pragma unroll
            for (ushort e = 0; e < SET_HELD; ++e)
                if (e < part.get_capacity()) totals[e] += float(part[e]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma unroll
    for (uint i = 0; i < WEIGHED; ++i)
        if (lane == 0 && i * GROUP_SIMDS + simd < SET) factors[i * GROUP_SIMDS + simd] = sums[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (ushort e = 0; e < SET_HELD; ++e) {
        const ushort2 at = held_place(part, e);
        const uint row = first + at.y / SHARED;
        if (at.y >= SET || row >= pass.rows) continue;
        const uint index = row * HEADS + side * SHARED + at.y % SHARED, dimension = simd * LANES + at.x;
        const float gate = queries_in[(2 * index + 1) * HEAD + dimension];
        output[index * HEAD + dimension] = bfloat(totals[e] / factors[at.y] / (1.0f + exp(-gate)));
    }
}

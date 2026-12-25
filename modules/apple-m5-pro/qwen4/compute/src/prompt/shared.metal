// What the tiles of attention_tile.metal read: the queries, and one list of blocks for
// the rows of a tile. attention.rs puts attention.metal before this source, and
// choice.metal chose the blocks.
//
// The rows after each other choose nearly the same blocks. A set of `TOGETHER` rows
// reads all the blocks that any of them chose, once, and a mask keeps each row to
// its own.
//
//   TOGETHER   rows of a set, 1, 2 or 4
//   SPLIT      1 puts the blocks that both the first and the second two of four rows
//              chose before those of the first two alone, and these before those of the
//              second two. Each part fills whole pages of 32 tokens with places that no
//              row sees, and the pages where the first two parts end follow the last one

#ifndef TOGETHER
#define TOGETHER 4
#endif
#ifndef SPLIT
#define SPLIT 0
#endif

// The heads of a set that share a key head.
constant constexpr uint SET = TOGETHER * SHARED;
// Places for a set in the joined lists. The first has the number of blocks. Each
// other one has a block, and a bit for each row that chose it.
constant constexpr uint JOINED = TOGETHER * LIST;
constant constexpr uint THREADS = GROUP_SIMDS * LANES;
// Below any score.
constant constexpr float LOWEST = -1e30f;

struct Chosen {
    uint block;  // among the attention blocks
    uint first;  // position of the first row
    uint rows;
};

// Blocks for the parts of a list: a bit in each block's four for those that the rows of
// the block's own four bits put in the part.
inline uint3 parts_of(uint rows) {
    const uint first = (rows | rows >> 1) & 0x11111111u, second = (rows >> 2 | rows >> 3) & 0x11111111u;
    return SPLIT ? uint3(first & second, first & ~second, second & ~first) : uint3(first | second, 0, 0);
}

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
    threadgroup uint3 before[GROUP_SIMDS];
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
    uint3 found = uint3(0);
    for (uint word = from; word < to; ++word) {
        const uint3 parts = parts_of(atomic_load_explicit(&chosen[word], memory_order_relaxed));
        found += uint3(popcount(parts.x), popcount(parts.y), popcount(parts.z));
    }
    const uint3 all = simd_sum(found);
    if (lane == 0) before[simd] = all;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint3 earlier = uint3(0), total = uint3(0);
    for (uint i = 0; i < GROUP_SIMDS; ++i) {
        if (i < simd) earlier += before[i];
        total += before[i];
    }
    // Where each part begins, and the places of the whole list.
    constexpr uint WHOLE = PAGE / POOL;
    const uint3 places = SPLIT ? (total + (WHOLE - 1)) / WHOLE * WHOLE : total;
    const uint3 begins = uint3(0, places.x, places.x + places.y);
    device uint *output = joined + group * JOINED;
    if (index == 0) {
        const uint ends = begins.z + places.z;
        output[0] = ends;
        if (SPLIT) {
            for (uint i = total.x; i < places.x; ++i) output[1 + i] = 0;
            for (uint i = total.y; i < places.y; ++i) output[1 + begins.y + i] = 0;
            for (uint i = total.z; i < places.z; ++i) output[1 + begins.z + i] = 0;
            output[1 + ends] = begins.y / WHOLE | begins.z / WHOLE << 16;
        }
        atomic_fetch_add_explicit(&counted[0], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&counted[1], total.x + total.y + total.z, memory_order_relaxed);
    }
    uint3 place = 1 + begins + earlier + simd_prefix_exclusive_sum(found);
    for (uint word = from; word < to; ++word) {
        const uint rows = atomic_load_explicit(&chosen[word], memory_order_relaxed);
        const uint3 parts = parts_of(rows);
        for (uint i = 0; i < EACH; ++i) {
            const uint entry = (word * EACH + i) << 4 | (rows >> (4 * i) & 15);
            if (parts.x >> (4 * i) & 1) output[place.x++] = entry;
            else if (parts.y >> (4 * i) & 1) output[place.y++] = entry;
            else if (parts.z >> (4 * i) & 1) output[place.z++] = entry;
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

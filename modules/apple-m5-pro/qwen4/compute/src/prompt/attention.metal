#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Attention from the rows of a prompt chunk. ../attention.metal stores the keys
// and values first, and ../../attention.md explains their layout.
//
// The eight query heads that share a key head form one operand of the matrix
// units, and the stored int8 codes the other. A row scores its entries, turns the
// scores into weights, and adds the values. An entry is a token of the history.
//
//   CHOSEN   1 makes the entries of a row the tokens of the blocks that
//            ../attention/choice.metal lists for it, and not those of the history
//            from its start. The codes of 32 entries then gather in the memory of
//            the group, a quarter of a kilobyte for each entry in eight turns


#ifndef CHOSEN
#define CHOSEN 0
#endif

constant constexpr uint HEADS = 16, KV_HEADS = 2, SHARED = HEADS / KV_HEADS, HEAD = 256, LANES = 32;
constant constexpr uint EXTENT = 4096, PAGE = 32, POOL = 4;
constant constexpr ulong KEYS = 0, VALUES = KEYS + ulong(KV_HEADS) * EXTENT * HEAD;
constant constexpr ulong KEY_SCALES = VALUES + ulong(KV_HEADS) * EXTENT * HEAD;
constant constexpr ulong VALUE_SCALES = KEY_SCALES + KV_HEADS * EXTENT * 4;
constant constexpr ulong INDEX = VALUE_SCALES + KV_HEADS * EXTENT * 4;
constant constexpr ulong REGION = INDEX + ulong(EXTENT / POOL) * 128 * 2;
constant constexpr ushort HELD = 16;
constant constexpr uint GROUP_SIMDS = 8;
// The blocks that a row attends to at most, and the places of its list.
constant constexpr uint BUDGET = 512, LIST = 520;

// The first tokens have their values a second time, in pages of 32 tokens. Their
// address follows those of the extents that a sequence can have.
constant constexpr uint PAGED = 2080, PAGED_PLACE = 64;

// The device address of an extent of keys and values.
struct Extent {
    device const uchar *bytes;
};

struct Attend {
    uint block;   // among the attention blocks
    uint first;   // position of the first row
    uint rows;
    uint pages;   // of 32 entries that the last row sees
};

// How many tokens a row attends to.
inline uint entries_of(constant Attend &pass, uint row) {
    const uint seen = pass.first + row + 1;
    return CHOSEN ? min(seen / POOL, BUDGET) * POOL + seen % POOL : seen;
}

inline device const uchar *region_of(device const Extent *extents, uint block, uint token) {
    return extents[token / EXTENT].bytes + block * REGION;
}

inline device const uchar *region(device const Extent *extents, constant Attend &pass, uint token) {
    return region_of(extents, pass.block, token);
}

typedef tensor<device bfloat, extents<int, LANES, SHARED>, tensor_inline> Rows;
#if CHOSEN
// The lists follow the other buffers, and the constants follow them.
#define PASS(index, next) device const ushort *lists [[buffer(index)]], constant Attend &pass [[buffer(next)]]
// The first token of the four entries from `entry` on.
#define FOUR(entry) (uint(lists[row * LIST + (entry) / POOL]) * POOL)
typedef tensor<threadgroup int8_t, extents<int, LANES, LANES>, tensor_inline> Codes;
#else
#define PASS(index, next) constant Attend &pass [[buffer(index)]]
typedef tensor<device int8_t, extents<int, LANES, LANES>, tensor_inline> Codes;
#endif
constant constexpr auto PRODUCT =
    matmul2d_descriptor(SHARED, LANES, LANES, false, true, false, matmul2d_descriptor::mode::multiply);

// The column and the row of each sum that a lane holds. A row of 255 is none.
template <typename Sums>
inline ushort2 held_place(thread const Sums &sums, ushort e) {
    if (e >= sums.get_capacity() || !sums.is_valid_element(e)) return ushort2(0, 255);
    const auto at = sums.get_multidimensional_index(e);
    return ushort2(ushort(at[0]), ushort(at[1]));
}

// A SIMD group scores one page of 32 tokens for the eight heads of a side.
kernel void lwie_prompt_score(device const Extent *extents_in [[buffer(0)]],
                              device bfloat *queries [[buffer(1)]],
                              device float *scores [[buffer(2)]],
                              PASS(3, 4),
                              uint group [[threadgroup_position_in_grid]],
                              uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
#if CHOSEN
    threadgroup uint gathered[GROUP_SIMDS][LANES * LANES / 4];
#endif
    const uint index = group * GROUP_SIMDS + simd;
    const uint page = index % pass.pages, side = index / pass.pages % KV_HEADS, row = index / pass.pages / KV_HEADS;
    if (row >= pass.rows || page * PAGE >= entries_of(pass, row)) return;
#if CHOSEN
    // Each lane has an entry. Those past the row's last read its first token, and
    // the weights leave them out.
    const uint entry = page * PAGE + lane, entries = entries_of(pass, row);
    const uint token = entry < entries ? FOUR(entry) + entry % POOL : 0;
#else
    const uint token = page * PAGE;
#endif
    const uint slot = token % EXTENT;
    device const uchar *stored = region(extents_in, pass, token);
    device const uchar *own = stored + KEYS + (ulong(side) * EXTENT + slot) * HEAD;
    device const float *scales = (device const float *)(stored + KEY_SCALES) + side * EXTENT + slot;
#if CHOSEN
    const float scale = scales[0];
#else
    device int8_t *codes = (device int8_t *)const_cast<device uchar *>(own);
#endif

    matmul2d<PRODUCT, execution_simdgroup> op;
    auto part = op.template get_destination_cooperative_tensor<Rows, Codes, float>();
    float totals[HELD] = {};
    for (uint step = 0; step < HEAD / LANES; ++step) {
        Rows left(queries + (row * HEADS + side * SHARED) * HEAD + step * LANES, extents<int, LANES, SHARED>(), array<int, 2>{1, int(HEAD)});
#if CHOSEN
        simdgroup_barrier(mem_flags::mem_threadgroup);
        *(threadgroup uint4 *)(gathered[simd] + lane * 8) = *(device const uint4 *)(own + step * LANES);
        *(threadgroup uint4 *)(gathered[simd] + lane * 8 + 4) = *(device const uint4 *)(own + step * LANES + 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        Codes right((threadgroup int8_t *)gathered[simd], extents<int, LANES, LANES>(), array<int, 2>{1, int(LANES)});
#else
        Codes right(codes + step * LANES, extents<int, LANES, LANES>(), array<int, 2>{1, int(HEAD)});
#endif
        op.run(left, right, part);
#pragma unroll
        for (ushort e = 0; e < HELD; ++e)
            if (e < part.get_capacity()) totals[e] += float(part[e]);
    }
#pragma unroll
    for (ushort e = 0; e < HELD; ++e) {
        const ushort2 at = held_place(part, e);
#if CHOSEN
        // Every lane takes part in the shuffle, also one without a sum here.
        const float own_scale = simd_shuffle(scale, at.x);
#else
        const float own_scale = scales[at.x];
#endif
        if (at.y >= SHARED) continue;
        // The square root of a head is 16.
        scores[((row * HEADS + side * SHARED + at.y) * pass.pages + page) * PAGE + at.x] = totals[e] * own_scale * 0.0625f;
    }
}

// Turns the scores of a head into weights that hold the scales of the values. One
// group takes a head of a row. Entries past the row weigh zero.
kernel void lwie_prompt_weigh(device const Extent *extents_in [[buffer(0)]],
                              device const float *scores [[buffer(1)]],
                              device bfloat *weights [[buffer(2)]],
                              PASS(3, 4),
                              uint group [[threadgroup_position_in_grid]],
                              uint thread_index [[thread_index_in_threadgroup]],
                              uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint THREADS = GROUP_SIMDS * LANES;
    threadgroup float shared[GROUP_SIMDS];
    const uint row = group / HEADS, side = group % HEADS / SHARED, entries = entries_of(pass, row);
    device const float *own = scores + group * pass.pages * PAGE;
    device bfloat *output = weights + group * pass.pages * PAGE;
    float highest = -INFINITY;
    for (uint i = thread_index; i < entries; i += THREADS) highest = max(highest, own[i]);
    highest = simd_max(highest);
    if (lane == 0) shared[simd] = highest;
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint i = 0; i < GROUP_SIMDS; ++i) highest = max(highest, shared[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (uint i = thread_index; i < entries; i += THREADS) sum += exp(own[i] - highest);
    sum = simd_sum(sum);
    if (lane == 0) shared[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0.0f;
#pragma unroll
    for (uint i = 0; i < GROUP_SIMDS; ++i) sum += shared[i];
    for (uint i = thread_index; i < pass.pages * PAGE; i += THREADS) {
        if (i >= entries) {
            output[i] = bfloat(0.0f);
            continue;
        }
#if CHOSEN
        const uint token = FOUR(i) + i % POOL;
#else
        const uint token = i;
#endif
        const float scale = ((device const float *)(region(extents_in, pass, token) + VALUE_SCALES))[side * EXTENT + token % EXTENT];
        output[i] = bfloat(exp(own[i] - highest) / sum * scale);
    }
}

// A SIMD group adds 32 dimensions of the values for the eight heads of a side,
// and applies the gate of each head.
kernel void lwie_prompt_attend(device const Extent *extents_in [[buffer(0)]],
                               device bfloat *weights [[buffer(1)]],
                               device const float *queries_in [[buffer(2)]],
                               device bfloat *output [[buffer(3)]],
                               PASS(4, 5),
                               uint group [[threadgroup_position_in_grid]],
                               uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
#if CHOSEN
    threadgroup uint gathered[GROUP_SIMDS][LANES * LANES / 4];
#endif
    const uint side = group % KV_HEADS, row = group / KV_HEADS, first = simd * LANES;
    const uint entries = entries_of(pass, row), pages = (entries + PAGE - 1) / PAGE;
    matmul2d<PRODUCT, execution_simdgroup> op;
    auto part = op.template get_destination_cooperative_tensor<Rows, Codes, float>();
    float totals[HELD] = {};
    for (uint page = 0; page < pages; ++page) {
#if CHOSEN
        // Each lane has a dimension, whose codes lie together for four tokens of a
        // block. Entries past the row's last weigh zero.
        simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint i = 0; i < PAGE / POOL; ++i) {
            const uint entry = page * PAGE + i * POOL, token = entry < entries ? FOUR(entry) : 0, slot = token % EXTENT;
            device const uchar *stored = region(extents_in, pass, token) + VALUES + ulong(side) * EXTENT * HEAD;
            gathered[simd][lane * (PAGE / POOL) + i] =
                *(device const uint *)(stored + ulong(slot / POOL * HEAD + first + lane) * POOL);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup int8_t *codes = (threadgroup int8_t *)gathered[simd];
#else
        device const uchar *stored = extents_in[PAGED_PLACE].bytes + ulong(pass.block * KV_HEADS + side) * PAGED * HEAD;
        device int8_t *codes = (device int8_t *)const_cast<device uchar *>(stored + ulong(page * PAGE * HEAD) + first * PAGE);
#endif
        Rows left(weights + ((row * HEADS + side * SHARED) * pass.pages + page) * PAGE, extents<int, LANES, SHARED>(),
                  array<int, 2>{1, int(pass.pages * PAGE)});
        Codes right(codes, extents<int, LANES, LANES>(), array<int, 2>{1, int(PAGE)});
        op.run(left, right, part);
#pragma unroll
        for (ushort e = 0; e < HELD; ++e)
            if (e < part.get_capacity()) totals[e] += float(part[e]);
    }
#pragma unroll
    for (ushort e = 0; e < HELD; ++e) {
        const ushort2 at = held_place(part, e);
        if (at.y >= SHARED) continue;
        const uint index = row * HEADS + side * SHARED + at.y, dimension = first + at.x;
        const float gate = queries_in[(2 * index + 1) * HEAD + dimension];
        output[index * HEAD + dimension] = bfloat(totals[e] / (1.0f + exp(-gate)));
    }
}

// Keeps the raw index keys of the last tokens, by position modulo four.
struct Open {
    uint first;
    uint rows;
};

kernel void lwie_prompt_open(device const float *raw [[buffer(0)]],
                             device float *open [[buffer(1)]],
                             constant Open &pass [[buffer(2)]],
                             uint index [[thread_position_in_grid]]) {
    const uint back = index / 128, column = index % 128;
    if (back >= pass.rows) return;
    const uint row = pass.rows - 1 - back;
    open[(pass.first + row) % POOL * 128 + column] = raw[row * 128 + column];
}

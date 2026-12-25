#include <metal_stdlib>
#if TILE
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

// Attention over int8 keys and values: ../../attention.md holds the layout and
// the choices, and REFERENCE.md the formulas. attention.rs passes the bindings.
//
//   ZEROS    1 writes zeros instead of the attended rows, for the test of the stage check
//   QUERIES  query heads that one group of `lwie_attention` computes, 1 or 2
//   ROUNDED  1 stores the attended rows in BF16, the only rows that change
//   SIMDS    SIMD groups in such a group, 8, 16 or 32
//   CHAIN    1 compiles only `lwie_attention_store`, for the rows of a prompt chunk:
//            any number that follow each other. They are all kept, so the index
//            keys go to their places at once
//   RING     positions whose rotations the memory holds
//   CHOSEN   1 attends to the blocks of tokens that choice.metal lists for a row
//   LINED    1 gives a SIMD group 32 dimensions of its own tokens, and 0 all the tokens
//            of fewer dimensions. The bits are the same
//   PRECISE  1 takes the exact exponential in `lwie_attention`, and attention.rs
//            compiles that kernel in safe math
//   TILE     queries that one group of `lwie_attention_units` computes, 8 or 16.
//            attention.rs takes 16, which is never slower. The kernels then are those
//            of the matrix units: `lwie_attention_store` writes its queries in BF16,
//            one side after the other
#ifndef ZEROS
#define ZEROS 0
#endif
#ifndef QUERIES
#define QUERIES 1
#endif
#ifndef ROUNDED
#define ROUNDED 0
#endif
#ifndef SIMDS
#define SIMDS 32
#endif
#ifndef CHAIN
#define CHAIN 0
#endif
#ifndef RING
#define RING 64
#endif
#ifndef CHOSEN
#define CHOSEN 0
#endif
#ifndef LINED
#define LINED CHOSEN
#endif
#ifndef PRECISE
#define PRECISE 0
#endif
#ifndef TILE
#define TILE 0
#endif

// Stored codes have to equal those of the scalar reference. So attention.rs
// compiles the kernels that store and keep them in safe math, which leaves sums in
// the order of the source, and every product is rounded before it is added.
#pragma METAL fp contract(off)

constant constexpr uint LANES = 32;
constant constexpr uint HEADS = 16, KV_HEADS = 2, HEAD = 256, INDEX_HEAD = 128, PAIRS = 32, POOL = 4;
constant constexpr uint SHARED = HEADS / KV_HEADS;
constant constexpr uint EXTENT = 4096, PAGE = 32, BLOCKS = EXTENT / POOL;
constant constexpr uint ROWS = 16;
// Rows times parts of the history that the sums of the parts have room for.
constant constexpr uint PARTED = 64;
// A row attends to at most 512 complete blocks and three more tokens. Up to so
// many it attends to all of them. Its list of blocks takes `LIST` places.
constant constexpr uint BUDGET = 512, ATTENDED = BUDGET * POOL + POOL - 1, LIST = 520, PAGES = (ATTENDED + PAGE - 1) / PAGE;

// One block's part of an extent, in bytes from its start.
constant constexpr ulong KEYS = 0, VALUES = KEYS + ulong(KV_HEADS) * EXTENT * HEAD;
constant constexpr ulong KEY_SCALES = VALUES + ulong(KV_HEADS) * EXTENT * HEAD;
constant constexpr ulong VALUE_SCALES = KEY_SCALES + KV_HEADS * EXTENT * 4;
constant constexpr ulong INDEX = VALUE_SCALES + KV_HEADS * EXTENT * 4;
constant constexpr ulong REGION = INDEX + ulong(BLOCKS) * INDEX_HEAD * 2;

// The first tokens have their values a second time, by pages of 32 tokens, for the
// rows that attend to every token. A pass stores up to 16 rows, so some of them can
// lie past `ATTENDED`.
constant constexpr uint PAGED = PAGES * PAGE;
static_assert(PAGED >= ATTENDED + ROWS - 1, "every row of a pass that attends to all the tokens has a place");
constant constexpr ulong PAGED_REGION = ulong(KV_HEADS) * PAGED * HEAD;

// The extents of a sequence by their number.
struct Extent {
    device const uchar *bytes;
};

#if CHAIN
struct Row {
    uint depth;

    uint at(uint depth) const {
        return depth;
    }
};

Row row_of(constant uint *, uint row) {
    return {row};
}
#else
// A row of a pass: its depth below the committed tokens, and its path. Digit
// `d` of the path, four bits, is the row at depth `d`.
struct Row {
    uint depth;
    uint path[2];

    uint at(uint depth) const {
        return (path[depth / 8] >> (4 * (depth % 8))) & 15;
    }
};

Row row_of(constant uint *table, uint row) {
    return {table[3 * row], {table[3 * row + 1], table[3 * row + 2]}};
}
#endif

// Where a key head's token lies. Keys are contiguous for a token. Values are
// contiguous for a dimension over the four tokens of a block, which a row chooses
// together. In the pages they are over 32 tokens.
ulong key_at(uint token, uint dimension) {
    return ulong(token) * HEAD + dimension;
}

ulong value_at(uint token, uint dimension) {
    return ulong(token / POOL * HEAD + dimension) * POOL + token % POOL;
}

ulong paged_at(uint token, uint dimension) {
    return ulong(token / PAGE * HEAD + dimension) * PAGE + token % PAGE;
}

// A block's part of the pages, and there the part of a key head.
ulong paged_side(uint block, uint side) {
    return block * PAGED_REGION + ulong(side) * PAGED * HEAD;
}

ulong side_at(ulong part, uint side, uint width) {
    return part + ulong(side) * EXTENT * width;
}

// Lane `l` holds the values `l + 32 j` of a head. Norms the head, and rotates its
// leading pairs. The sum of squares has the 16 partial sums of the reference.
template <uint N>
void norm_and_rotate(thread float (&own)[N], device const float *weights, device const float *rotation, uint lane) {
    float sum = 0;
    for (uint j = 0; j < N; ++j) {
        const float low = simd_shuffle(own[j], ushort(lane & 15)), high = simd_shuffle(own[j], ushort(lane | 16));
        sum += low * low;
        sum += high * high;
    }
    float total = 0;
    for (uint i = 0; i < 16; ++i) {
        total += simd_shuffle(sum, ushort(i));
    }
    const float scale = precise::divide(1.0f, precise::sqrt(total / float(N * LANES) + 1e-6f));
    for (uint j = 0; j < N; ++j) {
        own[j] = own[j] * scale * weights[lane + LANES * j];
    }
    const float x = own[0], y = own[1], cosine = rotation[lane], sine = rotation[PAIRS + lane];
    own[0] = x * cosine - y * sine;
    own[1] = x * sine + y * cosine;
}

float largest_of(thread const float (&own)[HEAD / LANES]) {
    float largest = 0;
    for (uint j = 0; j < HEAD / LANES; ++j) {
        largest = max(largest, abs(own[j]));
    }
    return simd_max(largest);
}

char code_of(float value, float largest) {
    return largest == 0 ? char(0) : char(clamp(precise::rint(precise::divide(value * 127.0f, largest)), -127.0f, 127.0f));
}

// The nearest BF16 value, the even one from the middle.
ushort bf16(float value) {
    const uint bits = as_type<uint>(value);
    return ushort((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

// The index key of the block of four tokens that ends at `position`, before it is
// rounded. The raw keys of tokens before the pass are in `open`.
constant constexpr uint INDEX_PART = INDEX_HEAD / LANES;
void block_key(thread float (&own)[INDEX_PART], Row place, uint committed, uint position, device const float *open,
               device const float *index_in, device const float *index_norm, device const float *rotations, uint lane) {
    const uint first = position - (POOL - 1);
    for (uint j = 0; j < INDEX_PART; ++j) {
        float sum = 0;
        for (uint token = first; token <= position; ++token) {
            device const float *raw = token < committed ? open + token % POOL * INDEX_HEAD
                                                        : index_in + place.at(token - committed) * INDEX_HEAD;
            sum += raw[lane + LANES * j];
        }
        own[j] = sum * 0.25f;
    }
    norm_and_rotate<INDEX_PART>(own, index_norm, rotations + first % RING * 2 * PAIRS, lane);
}

// Where a head's query lies in BF16: by side, row and head.
uint query_at(uint rows, uint row, uint head) {
    return ((head / SHARED * rows + row) * SHARED + head % SHARED) * HEAD;
}

// Norms, rotates and stores the rows of a pass in one attention block. A group
// is one SIMD group with one head of a row: 16 queries, two keys, two values, and
// the index key of the block of four tokens that the row completes. A row's keys
// and values go to the place of the committed tokens plus its index in the pass.
//
//   constants: block, committed tokens, then the table of rows
kernel void lwie_attention_store(device const float *queries_in [[buffer(0)]],
                                 device const float *keys_in [[buffer(1)]],
                                 device const float *values_in [[buffer(2)]],
                                 device const float *query_norm [[buffer(3)]],
                                 device const float *key_norm [[buffer(4)]],
                                 device const float *index_norm [[buffer(5)]],
                                 device const float *rotations [[buffer(6)]],
                                 device const float *index_in [[buffer(7)]],
                                 device const float *open [[buffer(8)]],
                                 device float *queries [[buffer(9)]],
                                 device ushort *index_out [[buffer(10)]],
                                 device uchar *extent [[buffer(11)]],
                                 device uchar *next_extent [[buffer(12)]],
                                 device char *pages [[buffer(13)]],
                                 constant uint *constants [[buffer(14)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_threadgroup]]) {
    constexpr uint TASKS = HEADS + 2 * KV_HEADS + 1, N = HEAD / LANES;
    const uint block = constants[0], committed = constants[1];
    const uint row = group / TASKS, task = group % TASKS;
    const Row place = row_of(constants + 2, row);
    const uint position = committed + place.depth;
    device const float *rotation = rotations + position % RING * 2 * PAIRS;

    if (task == TASKS - 1) {
        if (position % POOL != POOL - 1) {
            return;
        }
        float own[INDEX_PART];
        block_key(own, place, committed, position, open, index_in, index_norm, rotations, lane);
#if CHAIN
        device uchar *own_extent = position / EXTENT == committed / EXTENT ? extent : next_extent;
        device ushort *indexed = (device ushort *)(own_extent + block * REGION + INDEX) + position % EXTENT / POOL * INDEX_HEAD;
#else
        device ushort *indexed = index_out + row * INDEX_HEAD;
#endif
        for (uint j = 0; j < INDEX_PART; ++j) {
            indexed[lane + LANES * j] = bf16(own[j]);
        }
        return;
    }

    float own[N];
    if (task < HEADS) {
        // A head's query, and then its gate.
        device const float *input = queries_in + (row * HEADS + task) * 2 * HEAD;
        for (uint j = 0; j < N; ++j) {
            own[j] = input[lane + LANES * j];
        }
        norm_and_rotate<N>(own, query_norm, rotation, lane);
        for (uint j = 0; j < N; ++j) {
#if TILE
            // The queries that read the same keys lie together.
            const uint rows = constants[2 + 3 * ROWS];
            ((device ushort *)queries)[query_at(rows, row, task) + lane + LANES * j] = bf16(own[j]);
#else
            queries[(row * HEADS + task) * HEAD + lane + LANES * j] = own[j];
#endif
        }
        return;
    }

    const uint side = (task - HEADS) % KV_HEADS;
    const bool is_key = task < HEADS + KV_HEADS;
    device const float *input = (is_key ? keys_in : values_in) + (row * KV_HEADS + side) * HEAD;
    for (uint j = 0; j < N; ++j) {
        own[j] = input[lane + LANES * j];
    }
    if (is_key) {
        norm_and_rotate<N>(own, key_norm, rotation, lane);
    }
    const uint slot = committed + row, token = slot % EXTENT;
    device uchar *region = (slot / EXTENT == committed / EXTENT ? extent : next_extent) + block * REGION;
    device char *codes = (device char *)(region + side_at(is_key ? KEYS : VALUES, side, HEAD));
    const float largest = largest_of(own);
    for (uint j = 0; j < N; ++j) {
        const uint dimension = lane + LANES * j;
        const char code = code_of(own[j], largest);
        codes[is_key ? key_at(token, dimension) : value_at(token, dimension)] = code;
        if (!is_key && slot < PAGED) {
            pages[paged_side(block, side) + paged_at(slot, dimension)] = code;
        }
    }
    if (lane == 0) {
        device float *scales = (device float *)(region + side_at(is_key ? KEY_SCALES : VALUE_SCALES, side, 4));
        scales[token] = precise::divide(largest, 127.0f);
    }
}

#if !CHAIN
#if ROUNDED
typedef bfloat Attended;
#else
typedef float Attended;
#endif
// Where a token that a row sees is stored.
uint slot_of(Row place, uint committed, uint token) {
    return token < committed ? token : committed + place.at(token - committed);
}

#if TILE
using namespace mpp::tensor_ops;

constant constexpr uint GROUP = 8, SEEN = GROUP * PAGE, SHARE = GROUP * LANES / TILE;
typedef tensor<device bfloat, extents<int, HEAD, TILE>, tensor_inline> Queries;
typedef tensor<device int8_t, extents<int, HEAD, PAGE>, tensor_inline> PageKeys;
typedef tensor<threadgroup bfloat, extents<int, PAGE, TILE>, tensor_inline> Weights;
typedef tensor<device int8_t, extents<int, PAGE, LANES>, tensor_inline> PageValues;
constant constexpr auto SCORE =
    matmul2d_descriptor(TILE, PAGE, HEAD, false, true, false, matmul2d_descriptor::mode::multiply);
constant constexpr auto ADD =
    matmul2d_descriptor(TILE, LANES, PAGE, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);

// The rows after the committed tokens that a row sees: one bit for each.
uint seen_by(Row place) {
    uint seen = 0;
    for (uint depth = 0; depth <= place.depth; ++depth) {
        seen |= 1u << place.at(depth);
    }
    return seen;
}

// The same attention in the matrix units, with queries and weights in BF16. A
// group multiplies the eight query heads that share a key head, for `TILE / 8`
// rows, by a part of the history, eight pages of 32 tokens at a time. The weights
// stand against the highest score so far, and the sums follow when it grows. Rows
// lie in the order of the pass, so each lane leaves out the tokens beside its path.
//
//   constants: block, committed tokens, the table of 16 rows, rows, parts
kernel void lwie_attention_units(device uchar *extent [[buffer(0)]],
                                 device bfloat *queries [[buffer(1)]],
                                 device const float *queries_in [[buffer(2)]],
                                 device Attended *output [[buffer(3)]],
                                 device float *partial [[buffer(4)]],
                                 device int8_t *paged [[buffer(5)]],
                                 constant uint *constants [[buffer(6)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint thread_index [[thread_index_in_threadgroup]],
                                 uint simd [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 scores[TILE * SEEN / 4];
    threadgroup bfloat4 weights[TILE * SEEN / 4];
    threadgroup float factors[TILE];

    const uint committed = constants[1], rows = constants[2 + 3 * ROWS], parts = constants[3 + 3 * ROWS];
    const uint side = group % KV_HEADS, part = group / KV_HEADS % parts, first_row = group / KV_HEADS / parts * (TILE / SHARED);
    const uint end = committed + rows, pages = (end + PAGE - 1) / PAGE, share = (pages + parts - 1) / parts;
    const uint first_page = part * share, last_page = min(pages, first_page + share);
    device uchar *region = extent + constants[0] * REGION;
    device int8_t *keys = (device int8_t *)(region + side_at(KEYS, side, HEAD));
    device int8_t *values = paged + paged_side(constants[0], side);
    device const float4 *key_scales = (device const float4 *)(region + side_at(KEY_SCALES, side, 4));
    device const float4 *value_scales = (device const float4 *)(region + side_at(VALUE_SCALES, side, 4));

    // `SHARE` lanes have a query, and `TILE` tokens of each turn.
    const uint query = thread_index / SHARE, own = thread_index % SHARE, own_row = first_row + query / SHARED;
    const uint seen = own_row < rows ? seen_by(row_of(constants + 2, own_row)) : 0;
    const uint whole = own_row < rows ? committed : 0;
    float highest = -MAXFLOAT, total = 0;

    matmul2d<SCORE, execution_simdgroup> score;
    matmul2d<ADD, execution_simdgroup> add;
    auto sums = add.template get_destination_cooperative_tensor<Weights, PageValues, float>();
#pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) {
        sums[e] = 0.0f;
    }
    Queries left(queries + query_at(rows, first_row, side * SHARED), extents<int, HEAD, TILE>(), array<int, 2>{1, int(HEAD)});

    for (uint start = first_page; start < last_page; start += GROUP) {
        // Each SIMD group scores a page.
        if (start + simd < last_page) {
            PageKeys right(keys + key_at((start + simd) * PAGE, 0), extents<int, HEAD, PAGE>(), array<int, 2>{1, int(HEAD)});
            auto found = score.template get_destination_cooperative_tensor<Queries, PageKeys, float>();
            score.run(left, right, found);
#pragma unroll
            for (ushort e = 0; e < found.get_capacity(); ++e) {
                if (found.is_valid_element(e)) {
                    const auto at = found.get_multidimensional_index(e);
                    ((threadgroup float *)scores)[at[1] * SEEN + simd * PAGE + at[0]] = found[e];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 held[TILE / 4];
        bool4 used[TILE / 4];
        float peak = -MAXFLOAT;
        const uint first = start * PAGE + own * TILE, limit = min(end, last_page * PAGE);
#pragma unroll
        for (uint i = 0; i < TILE / 4; ++i) {
#pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const uint slot = first + 4 * i + j;
                used[i][j] = slot < limit && (slot < whole || (slot >= committed && (seen >> (slot - committed) & 1) != 0));
            }
            held[i] = scores[(query * SEEN + own * TILE) / 4 + i] * key_scales[min(first / 4 + i, EXTENT / 4 - 1)] * 0.0625f;
            held[i] = select(float4(-MAXFLOAT), held[i], used[i]);
            peak = max(peak, max(max(held[i].x, held[i].y), max(held[i].z, held[i].w)));
        }
#pragma unroll
        for (uint step = 1; step < SHARE; step *= 2) {
            peak = max(peak, simd_shuffle_xor(peak, ushort(step)));
        }
        const float before = highest;
        highest = max(highest, peak);
        const float factor = highest == before ? 1.0f : exp(before - highest);
        float sum = 0;
#pragma unroll
        for (uint i = 0; i < TILE / 4; ++i) {
            const float4 weight = select(float4(0.0f), exp(held[i] - highest), used[i]);
            sum += (weight.x + weight.y) + (weight.z + weight.w);
            const float4 scaled = weight * value_scales[min(first / 4 + i, EXTENT / 4 - 1)];
            weights[(query * SEEN + own * TILE) / 4 + i] = bfloat4(select(float4(0.0f), scaled, used[i]));
        }
#pragma unroll
        for (uint step = 1; step < SHARE; step *= 2) {
            sum += simd_shuffle_xor(sum, ushort(step));
        }
        total = total * factor + sum;
        if (own == 0) {
            factors[query] = factor;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Each SIMD group adds 32 dimensions.
#pragma unroll
        for (ushort e = 0; e < sums.get_capacity(); ++e) {
            if (sums.is_valid_element(e)) {
                sums[e] = float(sums[e]) * factors[sums.get_multidimensional_index(e)[1]];
            }
        }
        for (uint page = start; page < min(start + GROUP, last_page); ++page) {
            Weights chosen((threadgroup bfloat *)weights + (page - start) * PAGE, extents<int, PAGE, TILE>(), array<int, 2>{1, int(SEEN)});
            PageValues right(values + paged_at(page * PAGE, simd * LANES), extents<int, PAGE, LANES>(), array<int, 2>{1, int(PAGE)});
            add.run(chosen, right, sums);
        }
    }

    // One part gives the output. Several leave their sums, and
    // `lwie_attention_join` adds them.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (own == 0) {
        factors[query] = parts == 1 ? 1.0f / total : 1.0f;
        if (parts > 1 && own_row < rows) {
            device float2 *weighed = (device float2 *)(partial + PARTED * HEADS * HEAD);
            weighed[(own_row * HEADS + side * SHARED + query % SHARED) * parts + part] = float2(highest, total);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) {
        if (!sums.is_valid_element(e)) {
            continue;
        }
        const auto at = sums.get_multidimensional_index(e);
        const uint row = first_row + at[1] / SHARED, dimension = simd * LANES + at[0];
        if (row >= rows) {
            continue;
        }
        const uint index = row * HEADS + side * SHARED + at[1] % SHARED;
        if (parts == 1) {
            const float gate = queries_in[(2 * index + 1) * HEAD + dimension];
            output[index * HEAD + dimension] = Attended(ZEROS ? 0.0f : float(sums[e]) * factors[at[1]] / (1.0f + exp(-gate)));
        } else {
            partial[(index * parts + part) * HEAD + dimension] = sums[e];
        }
    }
}

// Joins the parts of the history. A group is one SIMD group with one head of a row.
kernel void lwie_attention_join(device const float *partial [[buffer(0)]],
                                device const float *queries_in [[buffer(1)]],
                                device Attended *output [[buffer(2)]],
                                constant uint &parts [[buffer(3)]],
                                uint index [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_threadgroup]]) {
    device const float2 *weighed = (device const float2 *)(partial + PARTED * HEADS * HEAD) + index * parts;
    float highest = -MAXFLOAT, total = 0;
    for (uint part = 0; part < parts; ++part) {
        highest = max(highest, weighed[part].x);
    }
    float factors[PARTED / 8];
    for (uint part = 0; part < parts; ++part) {
        factors[part] = exp(weighed[part].x - highest);
        total += factors[part] * weighed[part].y;
    }
    for (uint i = lane; i < HEAD; i += LANES) {
        float sum = 0;
        for (uint part = 0; part < parts; ++part) {
            sum += factors[part] * partial[(index * parts + part) * HEAD + i];
        }
        output[index * HEAD + i] = Attended(ZEROS ? 0.0f : sum / total / (1.0f + exp(-queries_in[(2 * index + 1) * HEAD + i])));
    }
}
#endif

float exponential(float value) {
    return PRECISE ? precise::exp(value) : exp(value);
}

// Attends from each query head to every token that its row sees, and applies the
// gate of the head. Each step divides its work by the position of a token, never
// by the shape of the pass, so a row of a tree has the bits of a plain step.
// With `CHOSEN` the tokens are those of the row's list of blocks, in order, and
// they are counted in place of their positions.
//
//   constants: block, committed tokens, then the table of rows
kernel void lwie_attention(
#if CHOSEN
                           device const Extent *extents [[buffer(0)]],
#else
                           device const uchar *extent [[buffer(0)]],
#endif
                           device const float *queries [[buffer(1)]],
                           device const float *queries_in [[buffer(2)]],
                           device Attended *output [[buffer(3)]],
#if CHOSEN
                           device const ushort *chosen [[buffer(4)]],
#else
                           device const char *paged [[buffer(4)]],
#endif
                           constant uint *constants [[buffer(5)]],
                           uint group [[threadgroup_position_in_grid]],
                           uint thread_index [[thread_index_in_threadgroup]],
                           uint simd [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    // Four, two or one lanes share the 32 tokens of a page for one dimension.
    constexpr uint SPLIT = SIMDS * LANES / HEAD, SHARE = PAGE / SPLIT, TURNS = (PAGES + SIMDS - 1) / SIMDS;
    threadgroup float4 query[QUERIES][HEAD / 4];
    threadgroup float4 weights[QUERIES][PAGES * PAGE / 4];
    threadgroup float shared[QUERIES][SIMDS];

    const uint row = group / (HEADS / QUERIES), head = group % (HEADS / QUERIES) * QUERIES, side = head / SHARED;
    const Row place = row_of(constants + 2, row);
    const uint committed = constants[1], seen = committed + place.depth + 1;
#if CHOSEN
    // The list ends with the block after the last complete one.
    threadgroup ushort list[BUDGET + 1];
    const uint taken = min(seen / POOL, BUDGET), tokens = taken * POOL + seen % POOL;
    for (uint i = thread_index; i <= taken; i += SIMDS * LANES) {
        list[i] = chosen[row * LIST + i];
    }
    const ulong region = constants[0] * REGION;
    const ulong keys = region + side_at(KEYS, side, HEAD), values = region + side_at(VALUES, side, HEAD);
    const ulong key_scales = region + side_at(KEY_SCALES, side, 4), value_scales = region + side_at(VALUE_SCALES, side, 4);
    #define TOKEN(index) (uint(list[(index) / POOL]) * POOL + (index) % POOL)
    #define KEY(slot) ((device const char4 *)(extents[(slot) / EXTENT].bytes + keys + key_at((slot) % EXTENT, 0)))
    #define VALUE(slot) ((device const char *)(extents[(slot) / EXTENT].bytes + values + value_at((slot) % EXTENT, dimension)))
    #define SCALE(scales, slot) (((device const float *)(extents[(slot) / EXTENT].bytes + scales))[(slot) % EXTENT])
#else
    // One extent holds every token. Its addresses are taken once, because this
    // kernel loses 2% when each read computes them.
    const uint tokens = seen;
    device const uchar *region = extent + constants[0] * REGION;
    device const char *keys = (device const char *)(region + side_at(KEYS, side, HEAD));
    device const char *values = paged + paged_side(constants[0], side);
    device const float *key_scales = (device const float *)(region + side_at(KEY_SCALES, side, 4));
    device const float *value_scales = (device const float *)(region + side_at(VALUE_SCALES, side, 4));
    #define TOKEN(index) (index)
    #define KEY(slot) ((device const char4 *)(keys + key_at(slot, 0)))
    #define VALUE(slot) (values + paged_at(slot, dimension))
    #define SCALE(scales, slot) (scales[slot])
#endif
    const uint pages = (tokens + PAGE - 1) / PAGE;

    for (uint i = thread_index; i < QUERIES * HEAD; i += SIMDS * LANES) {
        ((threadgroup float *)query)[i] = queries[(row * HEADS + head) * HEAD + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each lane scores one token of the pages that its SIMD group takes.
    float scores[QUERIES][TURNS];
    float highest[QUERIES];
    for (uint q = 0; q < QUERIES; ++q) {
        highest[q] = -MAXFLOAT;
    }
    for (uint turn = 0; turn < TURNS; ++turn) {
        const uint token = (turn * SIMDS + simd) * PAGE + lane;
        if (token >= tokens) {
            break;
        }
        const uint slot = slot_of(place, committed, TOKEN(token));
        device const char4 *key = KEY(slot);
        float4 sums[QUERIES];
        for (uint q = 0; q < QUERIES; ++q) {
            sums[q] = 0;
        }
        for (uint i = 0; i < HEAD / 4; ++i) {
            const float4 codes = float4(key[i]);
            for (uint q = 0; q < QUERIES; ++q) {
                sums[q] = fma(codes, query[q][i], sums[q]);
            }
        }
        const float scale = SCALE(key_scales, slot) * 0.0625f;
        for (uint q = 0; q < QUERIES; ++q) {
            scores[q][turn] = ((sums[q].x + sums[q].y) + (sums[q].z + sums[q].w)) * scale;
            highest[q] = max(highest[q], scores[q][turn]);
        }
    }
    for (uint q = 0; q < QUERIES; ++q) {
        const float found = simd_max(highest[q]);
        if (lane == 0) {
            shared[q][simd] = found;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The weight of a token holds the scale of its value. Places past the last
    // token of the row hold zero.
    float sums[QUERIES];
    for (uint q = 0; q < QUERIES; ++q) {
        highest[q] = simd_max(lane < SIMDS ? shared[q][lane % SIMDS] : -MAXFLOAT);
        sums[q] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint turn = 0; turn < TURNS; ++turn) {
        const uint page = turn * SIMDS + simd, token = page * PAGE + lane;
        if (page >= pages) {
            break;
        }
        const uint slot = token < tokens ? slot_of(place, committed, TOKEN(token)) : 0;
        for (uint q = 0; q < QUERIES; ++q) {
            const float weight = token < tokens ? exponential(scores[q][turn] - highest[q]) : 0;
            sums[q] += weight;
            ((threadgroup float *)weights[q])[token] = weight * SCALE(value_scales, slot);
        }
    }
    for (uint q = 0; q < QUERIES; ++q) {
        const float sum = simd_sum(sums[q]);
        if (lane == 0) {
            shared[q][simd] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each lane adds its share of every page for one dimension. The four values of a
    // block lie together for all the dimensions, so there a SIMD group reads 32
    // neighbors of them, and other groups have the other shares.
#if LINED
    const uint dimension = simd / SPLIT * LANES + lane, part = simd % SPLIT;
#else
    const uint dimension = simd * (LANES / SPLIT) + lane / SPLIT, part = lane % SPLIT;
#endif
    float4 added[QUERIES];
    for (uint q = 0; q < QUERIES; ++q) {
        added[q] = 0;
    }
    for (uint page = 0; page < pages; ++page) {
        const uint first = page * PAGE + part * SHARE;
        char4 codes[SHARE / 4];
#if CHOSEN
        for (uint i = 0; i < SHARE / 4; ++i) {
            // Four tokens that follow each other. The committed ones lie together.
            const uint four = first + 4 * i, token = four < tokens ? TOKEN(four) : 0;
            if (four + 4 <= tokens && token + 4 <= committed) {
                codes[i] = *(device const char4 *)VALUE(token);
                continue;
            }
            for (uint j = 0; j < 4; ++j) {
                const uint slot = four + j < tokens ? slot_of(place, committed, token + j) : 0;
                codes[i][j] = *VALUE(slot);
            }
        }
#else
        if ((page + 1) * PAGE <= committed) {
            device const char4 *stored = (device const char4 *)VALUE(first);
            for (uint i = 0; i < SHARE / 4; ++i) {
                codes[i] = stored[i];
            }
        } else {
            for (uint i = 0; i < SHARE; ++i) {
                const uint token = first + i, slot = token < tokens ? slot_of(place, committed, token) : 0;
                codes[i / 4][i % 4] = *VALUE(slot);
            }
        }
#endif
        for (uint i = 0; i < SHARE / 4; ++i) {
            for (uint q = 0; q < QUERIES; ++q) {
                added[q] = fma(float4(codes[i]), weights[q][first / 4 + i], added[q]);
            }
        }
    }
#if LINED
    // The shares of a dimension meet where the weights were.
    static_assert(SPLIT * HEAD <= PAGES * PAGE, "the shares fit in the place of the weights");
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint q = 0; q < QUERIES; ++q) {
        ((threadgroup float *)weights[q])[part * HEAD + dimension] = (added[q].x + added[q].y) + (added[q].z + added[q].w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    for (uint q = 0; q < QUERIES; ++q) {
        const float all = simd_sum(lane < SIMDS ? shared[q][lane % SIMDS] : 0.0f);
#if LINED
        // In the order of the sums below, so that a row has the same bits.
        float parts[SPLIT];
        for (uint i = 0; i < SPLIT; ++i) {
            parts[i] = ((threadgroup const float *)weights[q])[i * HEAD + dimension];
        }
        for (uint step = 1; step < SPLIT; step *= 2) {
            for (uint i = 0; i < SPLIT; i += 2 * step) {
                parts[i] += parts[i + step];
            }
        }
        const float value = parts[0];
#else
        float value = (added[q].x + added[q].y) + (added[q].z + added[q].w);
        for (uint step = 1; step < SPLIT; step *= 2) {
            value += simd_shuffle_xor(value, ushort(step));
        }
#endif
        if (part == 0) {
            const uint index = row * HEADS + head + q;
            const float gate = queries_in[(2 * index + 1) * HEAD + dimension];
            output[index * HEAD + dimension] = Attended(ZEROS ? 0.0f : value / all / (1.0f + exponential(-gate)));
        }
    }
}

#undef TOKEN
#undef KEY
#undef VALUE
#undef SCALE

// Makes the first rows of a path committed tokens, in every attention block. The
// first groups keep the raw index keys of the open block of four tokens and the
// index keys of the blocks that the path completes. The other groups move keys
// and values. Rows go in the order of their depth: a row never moves up, so it
// lands where no later row of the path lies.
//
//   constants: attention blocks, committed tokens, kept rows, the two words of the path
kernel void lwie_attention_keep(device const uchar *rows [[buffer(0)]],
                                device float *open [[buffer(1)]],
                                device uchar *extent [[buffer(2)]],
                                device uchar *next_extent [[buffer(3)]],
                                device char *pages [[buffer(4)]],
                                constant uint *constants [[buffer(5)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_threadgroup]]) {
    const uint blocks = constants[0], committed = constants[1], kept = constants[2];
    const Row path = {kept - 1, {constants[3], constants[4]}};
    const uint block = group % blocks;
    for (uint depth = 0; depth < kept; ++depth) {
        const uint row = path.at(depth), from = committed + row, to = committed + depth;
        device uchar *target = (to / EXTENT == committed / EXTENT ? extent : next_extent) + block * REGION;
        if (group < blocks) {
            // For each row, 128 raw values in f32. Then the index key of each in BF16.
            device const float *raw = (device const float *)(rows + block * ROWS * INDEX_HEAD * 6);
            device const ushort *index = (device const ushort *)(raw + ROWS * INDEX_HEAD);
            device ushort *indexed = (device ushort *)(target + INDEX) + to % EXTENT / POOL * INDEX_HEAD;
            for (uint i = lane; i < INDEX_HEAD; i += LANES) {
                open[(block * POOL + to % POOL) * INDEX_HEAD + i] = raw[row * INDEX_HEAD + i];
                if (to % POOL == POOL - 1) {
                    indexed[i] = index[row * INDEX_HEAD + i];
                }
            }
            continue;
        }
        if (from == to) {
            continue;
        }
        const uint side = group / blocks - 1, source = from % EXTENT, place = to % EXTENT;
        device const uchar *moved = (from / EXTENT == committed / EXTENT ? extent : next_extent) + block * REGION;
        const ulong keys = side_at(KEYS, side, HEAD), values = side_at(VALUES, side, HEAD);
        for (uint i = lane; i < HEAD; i += LANES) {
            target[keys + key_at(place, i)] = moved[keys + key_at(source, i)];
            const uchar code = moved[values + value_at(source, i)];
            target[values + value_at(place, i)] = code;
            if (to < PAGED) {
                pages[paged_side(block, side) + paged_at(to, i)] = as_type<char>(code);
            }
        }
        if (lane < 2) {
            const ulong scales = side_at(lane == 0 ? KEY_SCALES : VALUE_SCALES, side, 4);
            ((device float *)(target + scales))[place] = ((device const float *)(moved + scales))[source];
        }
    }
}
#endif

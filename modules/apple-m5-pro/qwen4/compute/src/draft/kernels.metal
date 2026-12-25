#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// The DFlash2 draft of Qwen4-35B-A3B. ../../../draft.md draws the order of the
// kernels, and benchmarks/dflash.py is the scalar form.
//
//   LAYERS, TARGETS  layers of the draft, and target blocks whose rows it reads
//   CAUSAL           1: a row of the draft reads no later row of the draft
//   CACHE_BITS       bits of the window's keys and values: 32 or 16 in the general registers,
//                    and 16 or 8, that is BF16 or int8, in the matrix units
//   UNITS            1 lets the matrix units attend to the window
//   PARTS            threadgroups that share the window there, 1, 2, 4 or 8
//   STEP_COLUMNS     inputs of one product of 4-bit codes, 64 or 32: a tensor of them
//                    needs a multiple of 32
//   PIECES           SIMD groups that share 32 outputs of a product, 1, 2, 4 or 8
//   GATE_PIECES      the same for gate and up, 1, 2 or 4
//   ROW_TILES        tiles of 32 outputs that a threadgroup of lwie_draft_rows takes, 1 or 2
//   HEAD_PIECES      the same for the output head, 1, 2, 4 or 8
//   HEAD_TOKENS      the rows of the target's head
//   LISTED           those of the table of listed tokens
//   LOW_BITS         0 leaves out the two low bits of the head's codes, which then
//                    count as their middle
//   REMAINDER        0 keeps one BF16 number of each value, so a product has 8 rows and not 16
#ifndef LAYERS
#define LAYERS 5
#endif
#ifndef TARGETS
#define TARGETS 5
#endif
#ifndef CAUSAL
#define CAUSAL 1
#endif
#ifndef CACHE_BITS
#define CACHE_BITS 32
#endif
#ifndef UNITS
#define UNITS 0
#endif
#ifndef PARTS
#define PARTS 8
#endif
#ifndef STEP_COLUMNS
#define STEP_COLUMNS 32
#endif
#ifndef PIECES
#define PIECES 8
#endif
#ifndef ROW_TILES
#define ROW_TILES 1
#endif
#ifndef GATE_PIECES
#define GATE_PIECES 4
#endif
#ifndef HEAD_PIECES
#define HEAD_PIECES 4
#endif
#ifndef HEAD_TOKENS
#define HEAD_TOKENS 248320
#endif
#ifndef LISTED
#define LISTED 4096
#endif
#ifndef LOW_BITS
#define LOW_BITS 1
#endif
#ifndef REMAINDER
#define REMAINDER 1
#endif

#if CACHE_BITS == 8
typedef int8_t Cached;
#elif CACHE_BITS == 16 && UNITS
typedef bfloat Cached;
#elif CACHE_BITS == 16
typedef half Cached;
#else
typedef float Cached;
#endif
typedef vec<Cached, 4> Cached4;

constant constexpr uint WIDTH = 2048, INNER = 6144, CAPTURE = TARGETS * WIDTH;
constant constexpr uint BLOCK = 8;  // the known token and seven guesses
constant constexpr uint HEADS = 16, KV_HEADS = 2, SHARED = HEADS / KV_HEADS, HEAD = 128, WINDOW = 2048;
constant constexpr uint QKV = (HEADS + 2 * KV_HEADS) * HEAD, KV = 2 * KV_HEADS * HEAD;
constant constexpr uint DYNAMIC = 512, CONVOLUTION_GROUP = 16;
constant constexpr uint RANK = 256, LEVELS = BLOCK - 1, CANDIDATES = 16;
constant constexpr uint ROPE_ROWS = 128, MOST_ROWS = 64;
// Below every score. The compiler may take infinities as absent, so none is used.
constant constexpr float NOTHING = -3.0e38f;

// What the host writes before each run.
struct Step {
    uint known;         // rows of the window's text, so also the first position of the block
    uint rows;          // rows of the target that join the window in this run
    uint anchor;        // the known token
    float epsilon;
    float temperature;  // 0 gives the odds at temperature 1
    float cut;          // the share of the odds that stays
    uint held;          // tokens before the block whose rows the window has, without a gap
    uint idle;          // 1 in a run for nothing, which leaves the window as it is
    uint row[MOST_ROWS];  // which captured rows join, in the order of their positions
};

// ---- rows for the matrix units ----

// Eight rows of `inputs` values that a product reads. Each value is the sum of
// two BF16 numbers, so 16 bits of it survive, and the product takes 16 rows.
// Without REMAINDER the second number has its place, but nothing uses it.
// Then come the sum of each run of 64 values, and the sum of the squares that
// the norm of the row needs, both as [run][row].
constexpr uint split_bytes(uint inputs) { return 33 * inputs; }
inline device float *run_sums(device uchar *split, uint inputs) { return (device float *)(split + 32 * inputs); }
inline device const float *run_sums(device const uchar *split, uint inputs) {
    return (device const float *)(split + 32 * inputs);
}
inline device float *run_squares(device uchar *split, uint inputs) { return run_sums(split, inputs) + inputs / 64 * BLOCK; }
inline device const float *run_squares(device const uchar *split, uint inputs) {
    return run_sums(split, inputs) + inputs / 64 * BLOCK;
}

// A SIMD group stores 64 values of a row, two in each lane.
inline void store_split(device uchar *split, uint inputs, uint row, uint run, uint lane, float2 value) {
    device bfloat2 *at = (device bfloat2 *)split + (row * inputs + run * 64) / 2 + lane;
    const bfloat2 high = bfloat2(value);
    at[0] = high;
    if (REMAINDER) at[BLOCK * inputs / 2] = bfloat2(value - float2(high));
    const float sum = simd_sum(value.x + value.y);
    if (lane == 0) run_sums(split, inputs)[run * BLOCK + row] = sum;
}

inline void store_squares(device uchar *split, uint inputs, uint row, uint run, uint lane, float2 value) {
    const float sum = simd_sum(dot(value, value));
    if (lane == 0) run_squares(split, inputs)[run * BLOCK + row] = sum;
}

inline float2 load_split(device const uchar *split, uint inputs, uint row, uint run, uint lane) {
    device const bfloat2 *at = (device const bfloat2 *)split + (row * inputs + run * 64) / 2 + lane;
    return REMAINDER ? float2(at[0]) + float2(at[BLOCK * inputs / 2]) : float2(at[0]);
}

// The factor of a row's RMS norm. Rows of WIDTH values are stored without it,
// times the weights of the norm. All that reads them is linear, so the factor
// can wait until the whole row exists. WIDTH values are 32 runs, one a lane.
inline float norm_factor(device const uchar *split, uint row, uint lane, float epsilon) {
    return rsqrt(simd_sum(run_squares(split, WIDTH)[lane * BLOCK + row]) / float(WIDTH) + epsilon);
}

// ---- products with 4-bit codes ----

// 32 outputs are one tile. For each run of 64 inputs it holds 32 bytes of codes
// for each output, and then the factor and offset of each output in BF16.
constant constexpr uint RUN_BYTES = 1152, RUN_CODES = 1024;

// By row and output.
typedef float Sums[BLOCK][32];

// In registers, the remainders are rows 8 to 15. For a product of 32 outputs, sum
// e of a lane is row y + 8 (e / 4 % 2), so the lane that has a row also has its
// remainder, four sums later. A product of 8 rows leaves some sums out.
inline void multiply(device const uchar *tile, device const uchar *split, uint inputs, uint first_run, uint runs,
                     threadgroup Sums &sums) {
    constexpr int rows = REMAINDER ? 16 : 8;
    using Left = tensor<device bfloat, extents<int, STEP_COLUMNS, rows>, tensor_inline>;
    using Right = tensor<device uint4b_format, extents<int, STEP_COLUMNS, 32>, tensor_inline>;
    matmul2d<matmul2d_descriptor(rows, 32, STEP_COLUMNS, false, true, false, matmul2d_descriptor::mode::multiply),
             execution_simdgroup> op;
    auto part = op.template get_destination_cooperative_tensor<Left, Right, float>();
    ushort2 place[16];  // output and row
    float total[16];
    bool used[16];
#pragma unroll
    for (ushort e = 0; e < 16; ++e) {
        used[e] = REMAINDER || (e < part.get_capacity() && part.is_valid_element(e));
        if (!used[e]) continue;
        const auto at = part.get_multidimensional_index(e);
        place[e] = ushort2(ushort(at[0]), ushort(at[1]));
        total[e] = 0.0f;
    }
    device bfloat *values = (device bfloat *)const_cast<device uchar *>(split);
    device const float *row_sums = run_sums(split, inputs);
    for (uint run = first_run; run < first_run + runs; ++run) {
        device uchar *codes = const_cast<device uchar *>(tile) + run * RUN_BYTES;
        device const bfloat2 *scales = (device const bfloat2 *)(codes + RUN_CODES);
        float held[16] = {};
#pragma unroll
        for (uint step = 0; step < 64; step += STEP_COLUMNS) {
            Left left(values + run * 64 + step, extents<int, STEP_COLUMNS, rows>(), array<int, 2>{1, int(inputs)});
            Right right(codes + step / 2, extents<int, STEP_COLUMNS, 32>(), array<int, 2>{1, 64});
            op.run(left, right, part);
#pragma unroll
            for (ushort e = 0; e < 16; ++e) {
                if (used[e]) held[e] += float(part[e]);
            }
        }
#pragma unroll
        for (ushort e = 0; e < 16; ++e) {
            if (!used[e]) continue;
            const float2 scale = float2(scales[place[e].x]);
            total[e] += held[e] * scale.x;
            if (place[e].y < BLOCK) total[e] += scale.y * row_sums[run * BLOCK + place[e].y];
        }
    }
#pragma unroll
    for (ushort e = 0; e < 16; ++e) {
        if (REMAINDER && e / 4 % 2 == 0) sums[place[e].y][place[e].x] = total[e] + total[e + 4];
        if (!REMAINDER && used[e]) sums[place[e].y][place[e].x] = total[e];
    }
}

// A threadgroup computes 64 outputs of eight rows, two tiles, and each of its
// SIMD groups one tile over a part of the inputs. `width` is the tiles that
// the threadgroup has, and `first` the pair to join.
template <uint OWN_PIECES>
inline float joined(threadgroup const Sums *sums, uint width, uint first, uint row, uint column) {
    float total = 0.0f;
#pragma unroll
    for (uint piece = 0; piece < OWN_PIECES; ++piece) total += sums[piece * width + first + column / 32][row][column % 32];
    return total;
}

template <uint OWN_PIECES>
inline void multiply_piece(device const uchar *matrix, device const uchar *split, uint inputs, uint width, uint part,
                           uint simd, threadgroup Sums *sums) {
    const uint runs = inputs / 64 / OWN_PIECES, tile_bytes = inputs / 64 * RUN_BYTES;
    multiply(matrix + ulong(part * width + simd % width) * tile_bytes, split, inputs, simd / width * runs, runs, sums[simd]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

struct RowsShape {
    uint outputs;
    uint context;  // 1: the rows are those that join the window
};

// Products whose rows other kernels read in f32: [row][output].
kernel void lwie_draft_rows(
    device const uchar *matrix [[buffer(0)]],
    device const uchar *split [[buffer(1)]],
    device float *output [[buffer(2)]],
    device const Step &step [[buffer(3)]],
    constant RowsShape &shape [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint COLUMNS = 32 * ROW_TILES;
    threadgroup Sums sums[ROW_TILES * PIECES];
    const uint groups = shape.outputs / COLUMNS, part = group % groups, block = group / groups;
    if (shape.context && block * BLOCK >= step.rows) return;
    multiply_piece<PIECES>(matrix, split + block * split_bytes(WIDTH), WIDTH, ROW_TILES, part, simd, sums);
    for (uint i = simd * 32 + lane; i < BLOCK * COLUMNS; i += ROW_TILES * PIECES * 32)
        output[(block * BLOCK + i / COLUMNS) * shape.outputs + part * COLUMNS + i % COLUMNS] =
            joined<PIECES>(sums, ROW_TILES, 0, i / COLUMNS, i % COLUMNS);
}

// SiLU(gate x) * (up x). Two tiles of gate and the same two of up alternate.
kernel void lwie_draft_gate_up(
    device const uchar *matrix [[buffer(0)]],
    device const uchar *split [[buffer(1)]],
    device uchar *hidden [[buffer(2)]],
    uint part [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup Sums sums[4 * GATE_PIECES];
    multiply_piece<GATE_PIECES>(matrix, split, WIDTH, 4, part, simd, sums);
    for (uint row = simd; row < BLOCK; row += 4 * GATE_PIECES) {
        float2 value;
#pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const float gate = joined<GATE_PIECES>(sums, 4, 0, row, 2 * lane + j), up = joined<GATE_PIECES>(sums, 4, 2, row, 2 * lane + j);
            value[j] = gate / (1.0f + exp(min(-gate, 80.0f))) * up;
        }
        store_split(hidden, INNER, row, part, lane, value);
    }
}

// ---- the target's rows ----

// Copies the captured rows that join the window. A threadgroup copies one.
kernel void lwie_draft_gather(
    device const float *captures [[buffer(0)]],
    device uchar *split [[buffer(1)]],
    device const Step &step [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (row >= step.rows) return;
    device const float2 *source = (device const float2 *)(captures + ulong(step.row[row]) * CAPTURE);
    for (uint run = simd; run < CAPTURE / 64; run += 8)
        store_split(split + row / BLOCK * split_bytes(CAPTURE), CAPTURE, row % BLOCK, run, lane, source[run * 32 + lane]);
}

// Their projection to the draft's width.
kernel void lwie_draft_context(
    device const uchar *matrix [[buffer(0)]],
    device const uchar *split [[buffer(1)]],
    device uchar *context [[buffer(2)]],
    device const float *norm [[buffer(3)]],
    device const Step &step [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup Sums sums[2 * PIECES];
    constexpr uint groups = WIDTH / 64;
    const uint part = group % groups, block = group / groups;
    if (block * BLOCK >= step.rows) return;
    multiply_piece<PIECES>(matrix, split + block * split_bytes(CAPTURE), CAPTURE, 2, part, simd, sums);
    device uchar *output = context + block * split_bytes(WIDTH);
    for (uint row = simd; row < BLOCK; row += 2 * PIECES) {
        const float2 value = float2(joined<PIECES>(sums, 2, 0, row, 2 * lane), joined<PIECES>(sums, 2, 0, row, 2 * lane + 1));
        const float2 weight = ((device const float2 *)norm)[part * 32 + lane];
        store_squares(output, WIDTH, row, part, lane, value);
        store_split(output, WIDTH, row, part, lane, value * weight);
    }
}

// ---- attention ----

// Normed and rotated: four of a head's 128 values in each lane. The two halves
// of a head are the pairs. `rope` holds 64 cosines and 64 sines for a position.
inline float4 turned(float4 value, device const float4 *norm, device const float4 *rope, uint position, uint lane,
                     float epsilon) {
    value *= rsqrt(simd_sum(dot(value, value)) / float(HEAD) + epsilon) * norm[lane];
    const float4 other = simd_shuffle_xor(value, ushort(16));
    device const float4 *angle = rope + position % ROPE_ROWS * 32 + lane % 16;
    return lane < 16 ? value * angle[0] - other * angle[16] : value * angle[0] + other * angle[16];
}

#if UNITS
// By layer, the cache holds the keys as [head][slot][128], the values as
// [head][page of 32 slots][128][slot], and in int8 also the scale of each key and
// then of each value, as [head][slot]. The slot of a position is its remainder
// by WINDOW.
constant constexpr uint PAGE = 32;
constant constexpr uint SCALES = CACHE_BITS == 8 ? 2 * KV_HEADS * WINDOW * uint(sizeof(float)) : 0;
constant constexpr uint CACHE_LAYER = 2 * KV_HEADS * WINDOW * HEAD * uint(sizeof(Cached)) + SCALES;
inline device Cached *keys_of(device uchar *layer, uint head) { return (device Cached *)layer + head * WINDOW * HEAD; }
inline device Cached *values_of(device uchar *layer, uint head) { return keys_of(layer, KV_HEADS + head); }
inline device float *scales_of(device uchar *layer, uint kind, uint head) {
    return (device float *)(layer + CACHE_LAYER - SCALES) + (kind * KV_HEADS + head) * WINDOW;
}

inline Cached4 coded(float4 value, device float *scale, uint lane) {
#if CACHE_BITS == 8
    const float4 size = abs(value);
    const float most = max(simd_max(max(max(size.x, size.y), max(size.z, size.w))), 1.0e-30f) / 127.0f;
    if (lane == 0) *scale = most;
    return Cached4(rint(value / most));
#else
    return Cached4(value);
#endif
}

// A SIMD group stores the key and value of a head, four numbers in each lane.
inline void store_slot(device uchar *layer, uint head, uint position, uint lane, float4 key, float4 value) {
    const uint slot = position % WINDOW;
    ((device Cached4 *)(keys_of(layer, head) + slot * HEAD))[lane] = coded(key, scales_of(layer, 0, head) + slot, lane);
    const Cached4 codes = coded(value, scales_of(layer, 1, head) + slot, lane);
    device Cached *column = values_of(layer, head) + (slot / PAGE * HEAD + lane * 4) * PAGE + slot % PAGE;
#pragma unroll
    for (uint i = 0; i < 4; ++i) column[i * PAGE] = codes[i];
}
#else
// The cache holds [layer][keys, values][head][slot][128], and a position takes
// the slot of its remainder by WINDOW.
constexpr uint cache_at(uint kind, uint head, uint slot) { return ((kind * KV_HEADS + head) * WINDOW + slot) * (HEAD / 4); }
constant constexpr uint CACHE_LAYER = 2 * KV_HEADS * WINDOW * HEAD * uint(sizeof(Cached));

inline void store_slot(device uchar *layer, uint head, uint position, uint lane, float4 key, float4 value) {
    device Cached4 *own = (device Cached4 *)layer + lane;
    own[cache_at(0, head, position % WINDOW)] = Cached4(key);
    own[cache_at(1, head, position % WINDOW)] = Cached4(value);
}
#endif

// The keys and values of the rows that join, in every layer. A threadgroup
// takes a row, and a SIMD group one head of one layer. `norms` holds the query
// and then the key norm of each layer.
kernel void lwie_draft_store(
    device const float *key_values [[buffer(0)]],
    device const uchar *context [[buffer(1)]],
    device const float4 *norms [[buffer(2)]],
    device const float4 *rope [[buffer(3)]],
    device uchar *cache [[buffer(4)]],
    device const Step &step [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (row >= step.rows) return;
    const uint layer = simd / KV_HEADS, head = simd % KV_HEADS, position = step.known - step.rows + row;
    const float factor = norm_factor(context + row / BLOCK * split_bytes(WIDTH), row % BLOCK, lane, step.epsilon);
    device const float4 *source = (device const float4 *)(key_values + (layer * MOST_ROWS + row) * KV) + head * (HEAD / 4) + lane;
    const float4 key = turned(source[0] * factor, norms + (layer * 2 + 1) * (HEAD / 4), rope, position, lane, step.epsilon);
    store_slot(cache + layer * CACHE_LAYER, head, position, lane, key, source[KV_HEADS * (HEAD / 4)] * factor);
}

#if UNITS
constant constexpr uint TILES = PARTS;

// Normed and rotated, the queries of the block in BF16 as [key head][row][query
// head][128], and its keys and values in the window. The block takes the slots of
// its positions, the oldest ones, so all its rows leave those tokens out. A
// threadgroup takes a key head of a row: eight query heads, and the key and value.
kernel void lwie_draft_turn(
    device const float *qkv [[buffer(0)]],
    device const float4 *norms [[buffer(1)]],
    device const float4 *rope [[buffer(2)]],
    device uchar *cache [[buffer(3)]],
    device bfloat4 *queries [[buffer(4)]],
    device const Step &step [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (step.idle != 0) return;
    const uint side = group % KV_HEADS, row = group / KV_HEADS, position = step.known + row;
    device const float4 *source = (device const float4 *)(qkv + row * QKV) + lane;
    if (simd < SHARED) {
        const uint head = side * SHARED + simd;
        queries[((side * BLOCK + row) * SHARED + simd) * (HEAD / 4) + lane] =
            bfloat4(turned(source[head * (HEAD / 4)], norms, rope, position, lane, step.epsilon));
    } else {
        const float4 key = turned(source[(HEADS + side) * (HEAD / 4)], norms + HEAD / 4, rope, position, lane, step.epsilon);
        store_slot(cache, side, position, lane, key, source[(HEADS + KV_HEADS + side) * (HEAD / 4)]);
    }
}

// The window for 16 queries, eight heads of two rows, which share their keys. A
// threadgroup takes one of PARTS parts of the window, 256 slots at a time: its
// eight SIMD groups score a page of 32 each, then its lanes turn the scores into
// weights against the highest so far, 16 slots each, and then the SIMD groups add
// 32 dimensions over four pages each. The earlier sums follow when the highest
// score grows. lwie_draft_attention_out joins the parts.
kernel void lwie_draft_attention_units(
    device bfloat *queries [[buffer(0)]],
    device uchar *cache [[buffer(1)]],
    device float *partial [[buffer(2)]],
    device float2 *marks [[buffer(3)]],
    device const Step &step [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint QUERIES = 16, TURN = 256, SIMDS = TURN / PAGE, HALF = SIMDS / 2, OWN = 16;
    using Queries = tensor<device bfloat, extents<int, HEAD, QUERIES>, tensor_inline>;
    using Keys = tensor<device Cached, extents<int, HEAD, PAGE>, tensor_inline>;
    using Weights = tensor<threadgroup bfloat, extents<int, PAGE, QUERIES>, tensor_inline>;
    using Values = tensor<device Cached, extents<int, PAGE, 32>, tensor_inline>;
    threadgroup float4 scores[QUERIES * TURN / 4];
    threadgroup bfloat4 weights[QUERIES * TURN / 4];
    threadgroup float factors[QUERIES];

    const uint side = group % KV_HEADS, first_row = group / KV_HEADS % (BLOCK / 2) * 2, part = group / (KV_HEADS * BLOCK / 2);
    const uint query = thread_index / OWN, own = thread_index % OWN, row = first_row + query / SHARED;
    const uint mark = ((side * SHARED + query % SHARED) * BLOCK + row) * PARTS + part;
    const uint first_slot = part * (WINDOW / PARTS), end = min((part + 1) * (WINDOW / PARTS), step.known + BLOCK);
    if (first_slot >= end) {
        if (own == 0) marks[mark] = float2(NOTHING, 0.0f);
        return;
    }
    device Cached *keys = keys_of(cache, side), *values = values_of(cache, side);
#if CACHE_BITS == 8
    device const float4 *key_scales = (device const float4 *)scales_of(cache, 0, side);
    device const float4 *value_scales = (device const float4 *)scales_of(cache, 1, side);
#endif

    matmul2d<matmul2d_descriptor(QUERIES, PAGE, HEAD, false, true, false, matmul2d_descriptor::mode::multiply),
             execution_simdgroup> score;
    matmul2d<matmul2d_descriptor(QUERIES, 32, PAGE, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroup> add;
    auto sums = add.template get_destination_cooperative_tensor<Weights, Values, float>();
#pragma unroll
    for (ushort e = 0; e < 16; ++e) sums[e] = 0.0f;
    Queries left(queries + (side * BLOCK + first_row) * SHARED * HEAD, extents<int, HEAD, QUERIES>(), array<int, 2>{1, int(HEAD)});
    float highest = NOTHING, total = 0.0f;

    for (uint start = first_slot; start < end; start += TURN) {
        const uint page = start / PAGE + simd;
        if (page * PAGE < end) {
            Keys right(keys + page * PAGE * HEAD, extents<int, HEAD, PAGE>(), array<int, 2>{1, int(HEAD)});
            auto found = score.template get_destination_cooperative_tensor<Queries, Keys, float>();
            score.run(left, right, found);
#pragma unroll
            for (ushort e = 0; e < 16; ++e) {
                const auto at = found.get_multidimensional_index(e);
                ((threadgroup float *)scores)[at[1] * TURN + simd * PAGE + at[0]] = found[e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint first = start + own * OWN;
        float4 held[OWN / 4];
        bool4 seen[OWN / 4];
        float peak = NOTHING;
#pragma unroll
        for (uint i = 0; i < OWN / 4; ++i) {
            const uint4 slot = first + 4 * i + uint4(0, 1, 2, 3), back = (step.known + BLOCK - 1 - slot) % WINDOW;
            // The window has no other tokens than `held`. Of the block itself, a row sees the
            // rows up to its own.
            seen[i] = (back < step.held + BLOCK) & (back >= BLOCK | back + row >= BLOCK - 1 | bool4(!CAUSAL));
            float4 value = scores[(query * TURN + own * OWN) / 4 + i] * 0.08838834764831845f;
#if CACHE_BITS == 8
            value *= key_scales[first / 4 + i];
#endif
            held[i] = select(float4(NOTHING), value, seen[i]);
            peak = max(peak, max(max(held[i].x, held[i].y), max(held[i].z, held[i].w)));
        }
#pragma unroll
        for (ushort step = 1; step < OWN; step *= 2) peak = max(peak, simd_shuffle_xor(peak, step));
        const float before = highest;
        highest = max(highest, peak);
        const float factor = highest == before ? 1.0f : exp(before - highest);
        float sum = 0.0f;
#pragma unroll
        for (uint i = 0; i < OWN / 4; ++i) {
            float4 weight = select(float4(0.0f), exp(held[i] - highest), seen[i]);
            sum += (weight.x + weight.y) + (weight.z + weight.w);
#if CACHE_BITS == 8
            weight *= select(float4(0.0f), value_scales[first / 4 + i], seen[i]);
#endif
            weights[(query * TURN + own * OWN) / 4 + i] = bfloat4(weight);
        }
#pragma unroll
        for (ushort step = 1; step < OWN; step *= 2) sum += simd_shuffle_xor(sum, step);
        total = total * factor + sum;
        if (own == 0) factors[query] = factor;
        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
        for (ushort e = 0; e < 16; ++e) sums[e] = float(sums[e]) * factors[sums.get_multidimensional_index(e)[1]];
        const uint first_page = simd / HALF * HALF;
        for (uint i = first_page; i < first_page + HALF && start + i * PAGE < end; ++i) {
            Weights chosen((threadgroup bfloat *)weights + i * PAGE, extents<int, PAGE, QUERIES>(), array<int, 2>{1, int(TURN)});
            Values right(values + (start / PAGE + i) * HEAD * PAGE + simd % HALF * 32 * PAGE, extents<int, PAGE, 32>(),
                         array<int, 2>{1, int(PAGE)});
            add.run(chosen, right, sums);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // The two halves of the pages, by query and dimension.
    threadgroup float *halves = (threadgroup float *)scores;
#pragma unroll
    for (ushort e = 0; e < 16; ++e) {
        const auto at = sums.get_multidimensional_index(e);
        halves[(simd / HALF * QUERIES + at[1]) * HEAD + simd % HALF * 32 + at[0]] = sums[e];
    }
    if (own == 0) marks[mark] = float2(highest, total);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = thread_index; i < QUERIES * HEAD; i += TURN) {
        const uint from = i / HEAD, to = ((side * SHARED + from % SHARED) * BLOCK + first_row + from / SHARED) * PARTS + part;
        partial[to * HEAD + i % HEAD] = halves[i] + halves[QUERIES * HEAD + i];
    }
}
#else
constant constexpr uint TILE = 128, TILES = WINDOW / TILE + 1;  // the last tile is the block itself

// A threadgroup scores the eight rows of four query heads against 128 slots of
// their key head. A SIMD group takes four rows of one head. The sums keep the
// largest score apart, so that lwie_draft_attention_out can join the tiles.
kernel void lwie_draft_attention(
    device const float *qkv [[buffer(0)]],
    device const float4 *norms [[buffer(1)]],
    device const float4 *rope [[buffer(2)]],
    device const Cached4 *cache [[buffer(3)]],
    device float4 *partial [[buffer(4)]],
    device float2 *marks [[buffer(5)]],
    device const Step &step [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 scores[8][TILE];
    const uint tile = group % TILES, head = group / TILES * 4 + simd / 2, first = simd % 2 * 4;
    const uint key_head = head / SHARED, at = (head * BLOCK + first) * TILES + tile;
    const bool own_block = tile == TILES - 1;
    if (!own_block && step.known <= tile * TILE) {
        if (lane < 4) marks[at + lane * TILES] = float2(NOTHING, 0.0f);
        return;
    }
    float4 query[4];
#pragma unroll
    for (uint r = 0; r < 4; ++r) {
        const float4 value = ((device const float4 *)(qkv + (first + r) * QKV + head * HEAD))[lane];
        query[r] = turned(value, norms, rope, step.known + first + r, lane, step.epsilon);
    }
    const uint keys = own_block ? BLOCK : TILE;
    float4 most = NOTHING;
    for (uint i = 0; i < keys; ++i) {
        const uint slot = tile * TILE + i, age = (step.known - 1 - slot) % WINDOW;
        float4 key;
        bool4 seen;
        if (own_block) {
            key = ((device const float4 *)(qkv + i * QKV + (HEADS + key_head) * HEAD))[lane];
            key = turned(key, norms + HEAD / 4, rope, step.known + i, lane, step.epsilon);
            seen = CAUSAL ? i <= first + uint4(0, 1, 2, 3) : bool4(true);
        } else {
            key = float4(cache[cache_at(0, key_head, slot) + lane]);
            // A row reads the window that ends at its own position.
            seen = age < step.held ? age + first + uint4(0, 1, 2, 3) < WINDOW - 1 : bool4(false);
        }
        const float4 own = float4(dot(query[0], key), dot(query[1], key), dot(query[2], key), dot(query[3], key));
        const float4 score = select(float4(NOTHING), simd_sum(own) * 0.08838834764831845f, seen);
        most = max(most, score);
        if (lane == i % 32) scores[simd][i] = score;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float4 output[4] = {0.0f, 0.0f, 0.0f, 0.0f}, total = 0.0f;
    // A row that sees nothing here keeps NOTHING as its mark and adds zero.
    const float4 base = select(most, float4(0.0f), most == NOTHING);
    for (uint i = 0; i < keys; ++i) {
        const float4 weight = exp(scores[simd][i] - base);
        const float4 value = own_block ? ((device const float4 *)(qkv + i * QKV + (HEADS + KV_HEADS + key_head) * HEAD))[lane]
                                       : float4(cache[cache_at(1, key_head, tile * TILE + i) + lane]);
        total += weight;
#pragma unroll
        for (uint r = 0; r < 4; ++r) output[r] += weight[r] * value;
    }
#pragma unroll
    for (uint r = 0; r < 4; ++r) {
        partial[(at + r * TILES) * (HEAD / 4) + lane] = output[r];
        if (lane == 0) marks[at + r * TILES] = float2(most[r], total[r]);
    }
}
#endif

// Joins the tiles of 64 outputs, half a head, for the eight rows.
kernel void lwie_draft_attention_out(
    device const float4 *partial [[buffer(0)]],
    device const float2 *marks [[buffer(1)]],
    device uchar *split [[buffer(2)]],
    uint part [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    for (uint row = simd; row < BLOCK; row += 4) {
        const uint first = (part / 2 * BLOCK + row) * TILES;
        float most = NOTHING, total = 0.0f;
        for (uint tile = 0; tile < TILES; ++tile) most = max(most, marks[first + tile].x);
        float2 value = 0.0f;
        for (uint tile = 0; tile < TILES; ++tile) {
            const float2 mark = marks[first + tile];
            if (mark.x == NOTHING) continue;
            const float weight = exp(mark.x - most);
            total += mark.y * weight;
            value += weight * ((device const float2 *)(partial + (first + tile) * (HEAD / 4)))[part % 2 * 32 + lane];
        }
        store_split(split, WIDTH, row, part, lane, value / total);
    }
}

// ---- convolutions and residuals ----

// Two taps over the rows of the block, before attention or the feed-forward
// part. `base` holds [before, after][tap][WIDTH], and `dynamic` the same of
// each row for groups of 16 columns, still without the factor of its row.
kernel void lwie_draft_convolve(
    device const uchar *split [[buffer(0)]],
    device const float *dynamic [[buffer(1)]],
    device const float *base [[buffer(2)]],
    device uchar *output [[buffer(3)]],
    device const Step &step [[buffer(4)]],
    uint part [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint column = part * 64 + 2 * lane, tap = DYNAMIC / 4;
    for (uint row = simd; row < BLOCK; row += 4) {
        device const float *change = dynamic + row * DYNAMIC + column / CONVOLUTION_GROUP;
        const float factor = norm_factor(split, row, lane, step.epsilon);
        const float before = row > 0 ? norm_factor(split, row - 1, lane, step.epsilon) : 0.0f;
        float2 value = load_split(split, WIDTH, row, part, lane) * factor *
                       (*(device const float2 *)(base + column) + factor * change[0]);
        if (row > 0)
            value += load_split(split, WIDTH, row - 1, part, lane) * before *
                     (*(device const float2 *)(base + WIDTH + column) + factor * change[tap]);
        store_split(output, WIDTH, row, part, lane, value);
    }
}

// The last product of attention or of the feed-forward part, its convolution,
// the residual, and the input of what comes next: the stream times the weights
// of the next norm. `split` is what `dynamic` was computed from.
template <uint INPUTS>
inline void close_part(device const uchar *matrix, device const uchar *input, device const uchar *split,
                       device const float *dynamic, device const float *base, device const float *norm,
                       device const float *stream, device float *output, device uchar *next, float epsilon, uint part,
                       uint simd, uint lane, threadgroup Sums *sums) {
    multiply_piece<PIECES>(matrix, input, INPUTS, 2, part, simd, sums);
    const uint column = part * 64 + 2 * lane, tap = DYNAMIC / 4;
    for (uint row = simd; row < BLOCK; row += 2 * PIECES) {
        device const float *change = dynamic + row * DYNAMIC + 2 * tap + column / CONVOLUTION_GROUP;
        const float factor = norm_factor(split, row, lane, epsilon);
        float2 value = float2(joined<PIECES>(sums, 2, 0, row, 2 * lane), joined<PIECES>(sums, 2, 0, row, 2 * lane + 1)) *
                       (*(device const float2 *)(base + 2 * WIDTH + column) + factor * change[0]);
        if (row > 0)
            value += float2(joined<PIECES>(sums, 2, 0, row - 1, 2 * lane), joined<PIECES>(sums, 2, 0, row - 1, 2 * lane + 1)) *
                     (*(device const float2 *)(base + 3 * WIDTH + column) + factor * change[tap]);
        value += *(device const float2 *)(stream + row * WIDTH + column);
        *(device float2 *)(output + row * WIDTH + column) = value;
        store_squares(next, WIDTH, row, part, lane, value);
        store_split(next, WIDTH, row, part, lane, value * *(device const float2 *)(norm + column));
    }
}

#define CLOSE_KERNEL(NAME, INPUTS) \
    kernel void NAME( \
        device const uchar *matrix [[buffer(0)]], \
        device const uchar *input [[buffer(1)]], \
        device const uchar *split [[buffer(2)]], \
        device const float *dynamic [[buffer(3)]], \
        device const float *base [[buffer(4)]], \
        device const float *norm [[buffer(5)]], \
        device const float *stream [[buffer(6)]], \
        device float *output [[buffer(7)]], \
        device uchar *next [[buffer(8)]], \
        device const Step &step [[buffer(9)]], \
        uint part [[threadgroup_position_in_grid]], \
        uint simd [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]]) { \
        threadgroup Sums sums[2 * PIECES]; \
        close_part<INPUTS>(matrix, input, split, dynamic, base, norm, stream, output, next, step.epsilon, part, simd, \
                           lane, sums); \
    }

CLOSE_KERNEL(lwie_draft_close_attention, WIDTH)
CLOSE_KERNEL(lwie_draft_close_feed_forward, INNER)

// ---- guesses ----

// The rows of the head that a run reads, in tiles of 32: `leading` tiles from
// token 0 on, then `listed` tiles of the table of listed tokens, and then those
// from token `special` on.
struct HeadShape {
    uint tiles;
    uint leading;
    uint listed;
    uint special;
};
constant constexpr uint NOBODY = 0xFFFFFFFF;  // the token of an empty row of the table
inline uint token_of(constant HeadShape &shape, device const uint *listed, uint index) {
    const uint leading = shape.leading * 32, table = shape.listed * 32;
    if (index < leading) return index;
    return index < leading + table ? listed[index - leading] : shape.special + index - leading - table;
}

// Bytes of 32 rows of the head in the first of its two parts, which
// ../output/parts.rs explains: eight blocks of 256 inputs, each with the high bits of
// the codes, the factors and the scales. The low bits stand behind all of them.
constant constexpr uint HEAD_BLOCK = 32 * 146, HEAD_TILE = WIDTH / 256 * HEAD_BLOCK;
constant constexpr uint FACTORS = 4096, HEAD_SCALES = 4608;
constant constexpr uint HEAD_LOW = HEAD_TOKENS / 32 * HEAD_TILE, TABLE_LOW = LISTED / 32 * HEAD_TILE;
constant constexpr uint RUNS = WIDTH / 64;  // of 64 inputs, with 16 bytes of low bits

// Copies the head's rows of new listed tokens into the table. A lane takes a row,
// and a threadgroup of one SIMD group a tile.
kernel void lwie_draft_list(
    device const uchar *head [[buffer(0)]],
    device uchar *table [[buffer(1)]],
    device const uint *changed [[buffer(2)]],
    uint tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint token = changed[tile * 32 + lane];
    if (token == NOBODY) return;
    const uint from = token % 32;
    for (uint part = 0; part < WIDTH / 256; ++part) {
        device const uchar *source = head + ulong(token / 32) * HEAD_TILE + part * HEAD_BLOCK;
        device uchar *target = table + tile * HEAD_TILE + part * HEAD_BLOCK;
#pragma unroll
        for (uint run = 0; run < 4; ++run) {
            const uint a = run * 32 + from, b = run * 32 + lane;
            ((device uint4 *)target)[2 * b] = ((device const uint4 *)source)[2 * a];
            ((device uint4 *)target)[2 * b + 1] = ((device const uint4 *)source)[2 * a + 1];
        }
        ((device uint4 *)(target + FACTORS))[lane] = ((device const uint4 *)(source + FACTORS))[from];
        ((device ushort *)(target + HEAD_SCALES))[lane] = ((device const ushort *)(source + HEAD_SCALES))[from];
    }
#if LOW_BITS
    for (uint run = 0; run < RUNS; ++run)
        ((device uint4 *)(table + TABLE_LOW))[(tile * 32 + lane) * RUNS + run] = ((device const uint4 *)(head + HEAD_LOW))[token * RUNS + run];
#endif
}

// `decltype` keeps the operand's address space, which matmul2d refuses.
template <typename T>
using Operand = remove_addrspace_t<T>;

// Seven rows against 32 rows of the head, in Q6_K and in the two parts that the
// target reads too. The matrix units take the weights from registers, in FP16. The
// places of their operands are those that the device check of ../expert_pass.metal
// confirmed: for lane (x, y), left element 4 r + i is input x + i of row y + 8 r,
// right element 4 j + i is input x + i of output y + 8 j, and sum e is row
// y + 8 (e / 4 % 2) and output x + 16 (e / 8) + e % 4.
kernel void lwie_draft_head(
    device const uchar *head [[buffer(0)]],
    device const uchar *split [[buffer(1)]],
    device float *logits [[buffer(2)]],
    device float *bests [[buffer(3)]],
    device const Step &step [[buffer(4)]],
    device const uchar *table [[buffer(5)]],
    device const uint *listed [[buffer(6)]],
    constant HeadShape &shape [[buffer(7)]],
    uint tile [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint HALVES = WIDTH / 128 / HEAD_PIECES;
    threadgroup float sums[HEAD_PIECES][2 * BLOCK][32];
    const uint x = ((lane >> 3) & 1) * 8 + (lane & 1) * 4, y = ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3);
    constexpr auto descriptor =
        matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
    auto part = op.template get_destination_cooperative_tensor<Operand<decltype(left)>, Operand<decltype(right)>, float>();
#pragma unroll
    for (uint e = 0; e < 16; ++e) part[ushort(e)] = 0.0f;
    const bool in_table = tile >= shape.leading && tile < shape.leading + shape.listed;
    device const uchar *first = in_table ? table + (tile - shape.leading) * HEAD_TILE
                                         : head + ulong(token_of(shape, listed, tile * 32) / 32) * HEAD_TILE;
    device const uint4 *low_bits = in_table
        ? (device const uint4 *)(table + TABLE_LOW) + (tile - shape.leading) * 32 * RUNS
        : (device const uint4 *)(head + HEAD_LOW) + token_of(shape, listed, tile * 32) * RUNS;
    // The leading tiles already have some of the listed tokens.
    const uint token = token_of(shape, listed, tile * 32 + lane);
    const bool counts = !in_table || (token != NOBODY && token >= shape.leading * 32);
    device const bfloat4 *rows = (device const bfloat4 *)split;
    for (uint part_half = simd * HALVES; part_half < (simd + 1) * HALVES; ++part_half) {
        // 128 inputs, eight steps of 16.
        device const uchar *block = first + part_half / 2 * HEAD_BLOCK;
        const uint half_index = part_half % 2;
        half4 weights[8][4];
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint output = y + 8 * j;
            const float scale = float(*(device const half *)(block + HEAD_SCALES + output * 2));
            device const char *factors = (device const char *)(block + FACTORS + output * 16 + half_index * 8);
#pragma unroll
            for (uint run = 0; run < 2; ++run) {
                const uint place = (half_index * 2 + run) * 32 + output;
#if LOW_BITS
                const uint4 low = (low_bits[output * RUNS + part_half * 2 + run] >> (x / 2)) & 0x03030303u;
                constexpr float ZERO = 32.0f;
#else
                const uint4 low = 0u;
                constexpr float ZERO = 30.5f;
#endif
#pragma unroll
                for (uint k = 0; k < 2; ++k) {
                    // A byte has the high bits of inputs 32 apart.
                    const uint high = *(device const uint *)(block + place * 32 + k * 16 + x);
#pragma unroll
                    for (uint upper = 0; upper < 2; ++upper) {
                        const uint group = upper * 2 + k, s = run * 4 + group;
                        const uint code = ((high >> (4 * upper)) & 0x0F0F0F0Fu) << 2 | low[group];
                        const float4 value = float4(as_type<uchar4>(code)) - ZERO;
                        weights[s][j] = half4(value * (scale * float(factors[s])));
                    }
                }
            }
        }
#pragma unroll
        for (uint s = 0; s < 8; ++s) {
            const uint input = part_half * 128 + s * 16 + x;
            const bfloat4 value = rows[(y * WIDTH + input) / 4];
            const bfloat4 rest = REMAINDER ? rows[((BLOCK + y) * WIDTH + input) / 4] : bfloat4(float4(0.0f));
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                left[ushort(i)] = value[i];
                left[ushort(4 + i)] = rest[i];
#pragma unroll
                for (uint j = 0; j < 4; ++j) right[ushort(4 * j + i)] = weights[s][j][i];
            }
            op.run(left, right, part);
        }
    }
#pragma unroll
    for (uint e = 0; e < 16; ++e) sums[simd][y + e / 4 % 2 * 8][x + e / 8 * 16 + e % 4] = float(part[ushort(e)]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint level = simd; level < LEVELS; level += HEAD_PIECES) {
        const float factor = norm_factor(split, level + 1, lane, step.epsilon);
        float total = 0.0f;
#pragma unroll
        for (uint piece = 0; piece < HEAD_PIECES; ++piece)
            total += sums[piece][level + 1][lane] + sums[piece][BLOCK + level + 1][lane];
        total = counts ? total * factor : NOTHING;
        logits[(level * shape.tiles + tile) * 32 + lane] = total;
        const float best = simd_max(total);
        if (lane == 0) bests[level * shape.tiles + tile] = best;
    }
}

struct Best {
    float score;
    uint index;
};
inline bool ahead(Best a, Best b) { return a.score > b.score || (a.score == b.score && a.index < b.index); }

// The best of the threadgroup's 256 values.
inline Best best_of(Best own, uint simd, uint lane, threadgroup Best *bests) {
    const float score = simd_max(own.score);
    const uint index = simd_min(own.score == score ? own.index : ~0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) bests[simd] = {score, index};
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Best result = bests[0];
#pragma unroll
    for (uint i = 1; i < 8; ++i)
        if (ahead(bests[i], result)) result = bests[i];
    return result;
}

// The 16 best tokens of a level, the lower one first among equals. Take the 16
// tiles with the best tokens. Each has one, and those 16 are ahead of every
// token of any other tile, so no other tile matters.
kernel void lwie_draft_select(
    device const float *logits [[buffer(0)]],
    device const float *tile_bests [[buffer(1)]],
    device uint *ids [[buffer(2)]],
    device float *scores [[buffer(3)]],
    device const uint *listed [[buffer(4)]],
    constant HeadShape &shape [[buffer(5)]],
    uint level [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup Best bests[8];
    const uint thread_index = simd * 32 + lane;
    device const float *maxima = tile_bests + level * shape.tiles;
    uint tiles[CANDIDATES];
    Best last = {0.0f, 0};
    for (uint n = 0; n < CANDIDATES; ++n) {
        Best own = {NOTHING, ~0u};
        for (uint tile = thread_index; tile < shape.tiles; tile += 256) {
            const Best next = {maxima[tile], tile};
            if ((n == 0 || ahead(last, next)) && ahead(next, own)) own = next;
        }
        last = best_of(own, simd, lane, bests);
        // Only scores that are not numbers leave no place.
        tiles[n] = min(last.index, shape.tiles - 1);
    }
    const uint at[2] = {tiles[thread_index / 32] * 32 + lane, tiles[8 + thread_index / 32] * 32 + lane};
    const float score[2] = {logits[level * shape.tiles * 32 + at[0]], logits[level * shape.tiles * 32 + at[1]]};
    for (uint n = 0; n < CANDIDATES; ++n) {
        Best own = {NOTHING, ~0u};
#pragma unroll
        for (uint i = 0; i < 2; ++i) {
            const Best next = {score[i], at[i]};
            if ((n == 0 || ahead(last, next)) && ahead(next, own)) own = next;
        }
        last = best_of(own, simd, lane, bests);
        if (thread_index == 0) {
            ids[level * CANDIDATES + n] = token_of(shape, listed, min(last.index, shape.tiles * 32 - 1));
            scores[level * CANDIDATES + n] = last.score;
        }
    }
}

// Scores the 16 candidates of a level after each candidate of the level before,
// and gives their odds: [level][the one before][candidate]. The first level
// follows the known token only, in place 0.
kernel void lwie_draft_follow(
    device const uint *ids [[buffer(0)]],
    device const float *scores [[buffer(1)]],
    device const float *keys [[buffer(2)]],
    device const uchar *split [[buffer(3)]],
    device const bfloat4 *before [[buffer(4)]],
    device const bfloat4 *after [[buffer(5)]],
    device float *table [[buffer(6)]],
    device float *odds [[buffer(7)]],
    device const Step &step [[buffer(8)]],
    uint level [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const float factor = norm_factor(split, level + 1, lane, step.epsilon);
    device const float4 *key = (device const float4 *)(keys + (level + 1) * RANK) + 2 * lane;
    for (uint n = simd; n < (level == 0 ? 1u : CANDIDATES); n += 8) {
        const uint token = level == 0 ? step.anchor : ids[(level - 1) * CANDIDATES + n];
        device const bfloat4 *from = before + ulong(token) * (RANK / 4) + 2 * lane;
        const float4 left[2] = {float4(from[0]) * key[0] * factor, float4(from[1]) * key[1] * factor};
        // Every lane holds all the scores.
        float score[CANDIDATES], best = NOTHING;
        for (uint c = 0; c < CANDIDATES; ++c) {
            device const bfloat4 *to = after + ulong(ids[level * CANDIDATES + c]) * (RANK / 4) + 2 * lane;
            score[c] = scores[level * CANDIDATES + c] + simd_sum(dot(left[0], float4(to[0])) + dot(left[1], float4(to[1])));
            best = max(best, score[c]);
        }
        if (lane < CANDIDATES) {
            const float temperature = step.temperature > 0.0f ? step.temperature : 1.0f;
            float total = 0.0f, kept = 0.0f, own = 0.0f, share[CANDIDATES];
            for (uint c = 0; c < CANDIDATES; ++c) total += share[c] = exp((score[c] - best) / temperature);
            for (uint c = 0; c < CANDIDATES; ++c) {
                // What lies ahead of a candidate decides whether it stays.
                float ahead_of = 0.0f;
                for (uint d = 0; d < CANDIDATES; ++d)
                    if (score[d] > score[c] || (score[d] == score[c] && d < c)) ahead_of += share[d];
                const float stays = ahead_of <= step.cut * total ? share[c] : 0.0f;
                kept += stays;
                if (c == lane) own = stays;
            }
            const uint at = (level * CANDIDATES + n) * CANDIDATES + lane;
            table[at] = score[lane];
            odds[at] = own / kept;
        }
    }
}

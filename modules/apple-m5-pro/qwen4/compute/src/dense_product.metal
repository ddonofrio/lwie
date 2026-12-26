#include <metal_stdlib>
using namespace metal;

// Multiplies a stored matrix by 1 to 16 rows. output[r][c] is the sum over i of
// weight[c][i] * input[r][i]. The journal entry QWEN4-31 compares the choices.
//
//   FORMAT   0 F32, 1 BF16, 2 Q8_0, 3 Q5_K, 4 Q6_K, 5 the four high bits of Q6_K,
//            whose two low bits count as their middle
//   SPLIT    1 reads Q6_K in the two parts of src/output/parts.rs
//   TILES    1 reads the order of src/dense_product/arrange.rs, 0 that of the
//            file, for formats 0 to 2
//   ROWS     the most rows of a dispatch
//   SIMDS    SIMD groups in a threadgroup
//   PARTS    parts of the inputs that the threads of a group share. The group
//            computes SIMDS * 32 / PARTS outputs
//   SPREAD   1 gives a part every PARTS-th run of 64 inputs, 0 consecutive runs
//   MATRIX   0 a lane multiplies one output in registers
//            1 a SIMD group multiplies 32 outputs in the matrix units of the M5.
//              Rows round to BF16 and weights to FP16
//   ROUNDED  1 the rows are stored in BF16, 0 in FP32
//   DIRECT   1 the matrix units read stored BF16 rows from memory. They read
//            whole tiles of 16 rows, so that memory has to exist
//   SHORT    1 multiplies tiles of 8 rows in place of 16. With DIRECT or DECODE 6 or 7
//   BLOCKS   1 gives a part 256 inputs at a time, so that the place of each scale
//            in a header is known when the kernel compiles
//   SLIM     1 takes 32 inputs at a time in short code, and a part every PARTS-th 32.
//            With DIRECT, SPREAD and DECODE 8 or 9, over whole tiles of 32 outputs
//   DECODE   how the matrix units get a weight from its code. 0 takes the zero
//            point off the code, 1 leaves it to the minimum, 2 is 1 with four codes
//            unpacked at once, 3 is 1 in FP16, which rounds the scale too. Only
//            measurements use 4, no product, and 5, a product of undecoded bytes.
//            6 multiplies the codes as int8 and applies the scales to the sums,
//            and 7 does it with the codes in registers, not in threadgroup memory.
//            8 converts no integer: a code becomes the mantissa of an FP16 value, also
//            in registers. 9 is 8 with the code as a subnormal value
//   AHEAD    how a lane loads the arranged codes of its run in registers. 0 four
//            codes at a time, 1 all of them at once, 2 all of the next run while
//            it multiplies this one, 3 four codes at a time, with the rows in
//            threadgroup memory
//   ADD      1 adds each output into the four streams of its row, times the
//            weight of the stream, 0 stores it
#ifndef FORMAT
#define FORMAT 2
#endif
#ifndef SPLIT
#define SPLIT (FORMAT == 5)
#endif
#ifndef TILES
#define TILES 1
#endif
#ifndef ROWS
#define ROWS 1
#endif
#ifndef SIMDS
#define SIMDS 4
#endif
#ifndef PARTS
#define PARTS 4
#endif
#ifndef SPREAD
#define SPREAD 0
#endif
#ifndef MATRIX
#define MATRIX 0
#endif
#ifndef ROUNDED
#define ROUNDED 0
#endif
#ifndef DIRECT
#define DIRECT 0
#endif
#ifndef SHORT
#define SHORT 0
#endif
#ifndef BLOCKS
#define BLOCKS 0
#endif
#ifndef SLIM
#define SLIM 0
#endif
#ifndef DECODE
#define DECODE 0
#endif
#ifndef AHEAD
#define AHEAD 0
#endif
#ifndef ADD
#define ADD 0
#endif

#define FLOATS (FORMAT <= 1)
#if !TILES && FORMAT > 2
#error "Q5_K and Q6_K need the arranged order"
#endif
#if SPLIT && FORMAT < 4
#error "Only Q6_K has two parts"
#endif
#if FORMAT == 5 && (DECODE == 6 || DECODE == 7)
#error "The middle of the low bits is no integer"
#endif
#if AHEAD && (!TILES || MATRIX || FORMAT < 2)
#error "Only lanes over arranged codes load a run at once"
#endif
#if DIRECT && !(ROUNDED && MATRIX)
#error "Only the matrix units read rows from memory, in BF16"
#endif

// The mixes have short code of their own over arranged codes (stream_mix.metal).
#if defined(MIX_DOWN) || defined(MIX_UP)
#define SLIM_MIX SLIM
#else
#define SLIM_MIX 0
#endif
#if SLIM && !(MATRIX && (DIRECT || SLIM_MIX) && SPREAD && !BLOCKS && DECODE >= 8 && FORMAT >= 2)
#error "Short code reads stored rows and arranged codes"
#endif
#if SHORT && (!(DIRECT || SLIM_MIX || DECODE == 6 || DECODE == 7) || ROWS > 8)
#error "Tiles of 8 rows read up to 8 rows from memory"
#endif
#if ((BLOCKS || DECODE) && (!TILES || FORMAT < 2)) || ((BLOCKS || (DECODE && DECODE != 8)) && !MATRIX)
#error "Only the matrix units over arranged codes decode in another way"
#endif

constant constexpr uint THREADS = SIMDS * 32, OUTPUTS = THREADS / PARTS;
constant constexpr uint RUN = 64, WORDS = RUN / 4;  // inputs of a run, and vectors of four
constant constexpr uint STREAMS = 4;

struct Shape {
    uint inputs, outputs, rows;
    uint input_stride, output_stride;  // values between two rows
};

// ---- weights ----

// Bytes of a run of 64 inputs, for each output. Four runs share a header.
#if FORMAT == 0
constant constexpr uint CODES = 256, EXTRA = 0, HEADER = 0;
#elif FORMAT == 1
constant constexpr uint CODES = 128, EXTRA = 0, HEADER = 0;
#elif FORMAT == 2
constant constexpr uint CODES = 64, EXTRA = 0, HEADER = 16;
#elif FORMAT == 3
constant constexpr uint CODES = 32, EXTRA = 8, HEADER = 16;
#elif FORMAT == 4
constant constexpr uint CODES = 32, EXTRA = 16, HEADER = 18;
#else
constant constexpr uint CODES = 32, EXTRA = 0, HEADER = 18;
#endif
// Bytes of the second section of a run, which the split order keeps elsewhere.
constant constexpr uint PLACED = SPLIT ? 0 : EXTRA;
constant constexpr uint BLOCK = 4 * (CODES + PLACED) + HEADER;

// Vectors of four inputs that share a scale.
constant constexpr uint GROUP = FORMAT >= 4 ? 4 : 8, GROUPS = WORDS / GROUP;

struct Place {
    device const uchar *codes, *extra, *header, *scale;
};

inline Place place(device const uchar *matrix, constant Shape &shape, uint output, uint run) {
#if TILES
    // 32 outputs side by side, fewer in the last tile.
    const uint tile = output / 32, lane = output % 32, lanes = min(32u, shape.outputs - tile * 32);
    device const uchar *block = matrix + tile * 32 * (shape.inputs / 256) * BLOCK + run / 4 * lanes * BLOCK;
    const uint at = run % 4 * lanes + lane;
    device const uchar *extra = block + lanes * 4 * CODES, *header = extra + lanes * 4 * PLACED;
#if SPLIT
    // The low bits stand behind the tiles, token by token.
    extra = matrix + shape.outputs * (shape.inputs / 256) * BLOCK + (output * (shape.inputs / RUN) + run) * EXTRA;
#else
    extra += at * EXTRA;
#endif
    return {block + at * CODES, extra, header + lane * 16, header + lanes * 16 + lane * 2};
#else
    constexpr uint bytes = FORMAT == 2 ? 68 : CODES;
    device const uchar *codes = matrix + (output * (shape.inputs / RUN) + run) * bytes;
    return {codes, codes, codes, codes};
#endif
}

inline float half_at(device const uchar *from) { return float(*(device const half *)from); }

#if !FLOATS
// A weight is scale * code - minimum. Codes are signed.
struct Scales {
    float scale[GROUPS];
    float minimum[GROUPS];
};

// What the unsigned codes have too much. The two low bits of format 5 count as 1.5.
constant constexpr float ZERO = FORMAT == 2 ? 128.0f : FORMAT == 3 ? 16.0f : FORMAT == 4 ? 32.0f : 30.5f;

// Four codes of five or six bits from their first four and the others.
template <typename T>
inline T joined(T four, T others) {
    return SPLIT ? four << 2 | others : four | others << 4;
}

// Unsigned codes in the bytes of `codes`, less `zero`. Each is exact in FP16.
inline half4 centred(uint codes, half zero) {
#if DECODE == 8
    // 0x6400 is 1024 in FP16, where the last bit of a mantissa is worth 1.
#if FORMAT == 5
    // From 512 on it is worth a half, as the zero point needs.
    const uint2 pairs = ((uint2(codes, codes >> 8) & 0x00FF00FFu) << 1) | 0x60006000u;
    return as_type<half4>(pairs).xzyw - (512.0h + zero);
#else
    const uint2 pairs = (uint2(codes, codes >> 8) & 0x00FF00FFu) | 0x64006400u;
    return as_type<half4>(pairs).xzyw - (1024.0h + zero);
#endif
#else
    return half4(as_type<uchar4>(codes)) - zero;
#endif
}

#if AHEAD == 1 || AHEAD == 2 || defined(HEIGHT)
// The stored bytes of a run. Nothing computes on them here, so a lane does not
// wait for them until it uses them.
struct Stored {
    uint4 codes[CODES / 16];
    uint4 extra;
    uint4 header;
    ushort scale;
};

inline Stored stored_run(Place at, uint run) {
    Stored result;
#pragma unroll
    for (uint i = 0; i < CODES / 16; ++i) result.codes[i] = ((device const uint4 *)at.codes)[i];
#if FORMAT == 3
    const uint2 extra = *(device const uint2 *)at.extra;
    result.extra.x = extra.x;
    result.extra.y = extra.y;
    result.header = *(device const uint4 *)at.header;
#else
#if FORMAT == 4
    result.extra = *(device const uint4 *)at.extra;
#endif
#if FORMAT >= 4
    result.scale = *(device const ushort *)at.scale;
#endif
    result.header.x = ((device const uint *)at.header)[run % 4];
#endif
    return result;
}

inline Scales scales(thread const Stored &from, uint run) {
    Scales result;
#pragma unroll
    for (uint g = 0; g < GROUPS; ++g) {
        result.minimum[g] = 0.0f;
#if FORMAT == 2
        result.scale[g] = float(as_type<half>(ushort(from.header.x >> (16 * g))));
#elif FORMAT == 3
        const uint group = run % 4 * 2 + g, shift = 8 * (group % 4);
        const uint high = group < 4 ? 0u : from.header.w >> shift;
        const uint scale = group < 4 ? (from.header.y >> shift) & 63u : (high & 15u) | (((from.header.y >> (shift + 6)) & 3u) << 4);
        const uint minimum = group < 4 ? (from.header.z >> shift) & 63u : ((high >> 4) & 15u) | (((from.header.z >> (shift + 6)) & 3u) << 4);
        result.scale[g] = float(as_type<half>(ushort(from.header.x & 0xFFFFu))) * float(scale);
        result.minimum[g] = float(as_type<half>(ushort(from.header.x >> 16))) * float(minimum) - 16.0f * result.scale[g];
#else
        result.scale[g] = float(as_type<half>(from.scale)) * float(as_type<char>(uchar((from.header.x >> (8 * g)) & 0xFFu)));
#endif
    }
    return result;
}

#if FORMAT > 2
// Four codes as the file has them, without a sign, in a byte each.
inline uint raw_code(thread const Stored &from, uint w) {
    const uint low = (from.codes[w % 8 / 4][w % 4] >> (w / 8 * 4)) & 0x0F0F0F0Fu;
#if FORMAT == 3
    return joined(low, (from.extra[w / 8] >> (w % 8)) & 0x01010101u);
#elif FORMAT == 4
    return joined(low, (from.extra[w / 4] >> (w % 4 * 2)) & 0x03030303u);
#else
    return joined(low, 0u);
#endif
}
#endif

inline half4 code(thread const Stored &from, uint w) {
#if FORMAT == 2
#if DECODE == 8
    return centred(from.codes[w / 4][w % 4] ^ 0x80808080u, 128.0h);
#else
    return half4(as_type<char4>(from.codes[w / 4][w % 4]));
#endif
#else
    return centred(raw_code(from, w), half(ZERO));
#endif
}
#endif

inline Scales scales(Place at, uint run) {
    Scales result;
#pragma unroll
    for (uint g = 0; g < GROUPS; ++g) {
        result.minimum[g] = 0.0f;
#if FORMAT == 2
        result.scale[g] = half_at(TILES ? at.header + (run % 4 * 2 + g) * 2 : at.codes + g * 34);
#elif FORMAT == 3
        const uint4 header = *(device const uint4 *)at.header;
        const uint group = run % 4 * 2 + g, shift = 8 * (group % 4);
        uint scale, minimum;
        if (group < 4) {
            scale = (header.y >> shift) & 63u;
            minimum = (header.z >> shift) & 63u;
        } else {
            scale = ((header.w >> shift) & 15u) | (((header.y >> (shift + 6)) & 3u) << 4);
            minimum = ((header.w >> (shift + 4)) & 15u) | (((header.z >> (shift + 6)) & 3u) << 4);
        }
        result.scale[g] = float(as_type<half>(ushort(header.x & 0xFFFFu))) * float(scale);
        // The stored codes go from 0 to 31, and `code` takes 16 off.
        result.minimum[g] = float(as_type<half>(ushort(header.x >> 16))) * float(minimum) - 16.0f * result.scale[g];
#else
        result.scale[g] = half_at(at.scale) * float(((device const char *)at.header)[run % 4 * 4 + g]);
#endif
    }
    return result;
}

#if FORMAT > 2
// Four codes as the file has them, without a sign, in a byte each.
inline uint raw_code(Place at, uint w) {
    // A byte holds the low bits of inputs i and i + 32.
    const uint low = (((device const uint *)at.codes)[w % 8] >> (w / 8 * 4)) & 0x0F0F0F0Fu;
#if FORMAT == 3
    const uint high = (((device const uint *)at.extra)[w / 8] >> (w % 8)) & 0x01010101u;
#elif FORMAT == 4
    const uint high = (((device const uint *)at.extra)[w / 4] >> (w % 4 * 2)) & 0x03030303u;
#else
    const uint high = 0;
#endif
    return joined(low, high);
}
#endif

// Four codes of a run, inputs 4 w to 4 w + 3. Each is exact in FP16.
inline half4 code(Place at, uint w) {
#if FORMAT == 2
#if DECODE == 8
    return centred(((device const uint *)at.codes)[w] ^ 0x80808080u, 128.0h);
#elif TILES
    return half4(as_type<char4>(((device const uint *)at.codes)[w]));
#else
    device const ushort *halves = (device const ushort *)(at.codes + w / 8 * 34 + 2 + w % 8 * 4);
    return half4(as_type<char4>(uint(halves[0]) | (uint(halves[1]) << 16)));
#endif
#else
    return centred(raw_code(at, w), half(ZERO));
#endif
}

#if MATRIX
#if DECODE >= 8
// Four weights from their codes without a sign. One product and one sum for each, which
// rounds once.
inline half4 weights_of(uint codes, float scale, float minimum) {
    const uint2 pairs = uint2(codes, codes >> 8) & 0x00FF00FFu;
#if DECODE == 8
    return half4(fma(float4(as_type<half4>(pairs | 0x64006400u).xzyw), float4(scale), float4(-(minimum + (1024.0f + ZERO) * scale))));
#else
    // The value of a subnormal is its code times 2^-24. A GPU that takes subnormal FP16
    // numbers for zero loses the code here. The M5 Pro keeps them.
    return half4(fma(float4(as_type<half4>(pairs).xzyw), float4(scale * 0x1p24f), float4(-(minimum + ZERO * scale))));
#endif
}
#endif

// Four weights, for an operand of the matrix units.
inline half4 weights_of(Place at, uint w, float scale, float minimum) {
#if DECODE == 5
    return half4(as_type<char4>(((device const uint *)at.codes)[w % (CODES / 4)]));
#elif DECODE == 0 || DECODE == 4
    return half4(float4(code(at, w)) * scale - minimum);
#elif DECODE >= 8
#if FORMAT == 2
    return weights_of(((device const uint *)at.codes)[w] ^ 0x80808080u, scale, minimum);
#else
    return weights_of(raw_code(at, w), scale, minimum);
#endif
#elif FORMAT == 2
    // An FP16 scale and a code of eight bits: the product rounds once either way.
    return code(at, w) * half(scale);
#else
    // `minimum` counts from the middle of the codes.
    const float from = minimum + ZERO * scale;
#if DECODE == 1
    return half4(fma(float4(as_type<uchar4>(raw_code(at, w))), float4(scale), float4(-from)));
#elif DECODE == 2
    return half4(fma(unpack_unorm4x8_to_float(raw_code(at, w)), float4(255.0f * scale), float4(-from)));
#else
    return fma(half4(as_type<uchar4>(raw_code(at, w))), half4(half(scale)), half4(-half(from)));
#endif
#endif
}

#if SLIM || defined(HELD_INPUTS)
// The scale and the minimum of the `next` half of a group of 32 inputs in 256.
inline float2 scale_of(Place at, uint group, uint next) {
#if FORMAT == 2
    return float2(half_at(at.header + group * 2), 0.0f);
#elif FORMAT == 3
    const uint4 header = *(device const uint4 *)at.header;
    const uint shift = group % 4 * 8;
    const uint high = header.w >> shift, top = shift + 6;
    const uint2 low(header.y, header.z);
    const uint2 codes = group < 4 ? (low >> shift) & 63u : uint2(high & 15u, (high >> 4) & 15u) | ((low >> top & 3u) << 4);
    const float scale = float(as_type<half>(ushort(header.x & 0xFFFFu))) * float(codes.x);
    return float2(scale, float(as_type<half>(ushort(header.x >> 16))) * float(codes.y) - 16.0f * scale);
#else
    return float2(half_at(at.scale) * float(((device const char *)at.header)[group * 2 + next]), 0.0f);
#endif
}
#endif
#endif
#else
inline float4 weight(Place at, uint w) {
#if FORMAT == 0
    return ((device const float4 *)at.codes)[w];
#else
    return as_type<float4>(uint4(((device const ushort4 *)at.codes)[w]) << 16);
#endif
}
#endif

// ---- rows ----

#if ROUNDED
typedef ushort Value;
inline float4 row_values(device const Value *row, uint w) {
    return as_type<float4>(uint4(((device const ushort4 *)row)[w]) << 16);
}
#else
typedef float Value;
inline float4 row_values(device const Value *row, uint w) { return ((device const float4 *)row)[w]; }
#endif

#if AHEAD == 3
inline float4 row_values(threadgroup const float4 *row, uint w) { return row[w]; }
#endif

inline float across(float4 v) { return v.x + v.y + v.z + v.w; }

inline void store(device float *output, device const float *weights, constant Shape &shape, uint row, uint column, float sum) {
    if (row >= shape.rows || column >= shape.outputs) return;
#if ADD
#pragma unroll
    for (uint stream = 0; stream < STREAMS; ++stream)
        output[(row * STREAMS + stream) * shape.outputs + column] += sum * weights[row * STREAMS + stream];
#else
    output[row * shape.output_stride + column] = sum;
#endif
}

// What a part of the inputs adds to each output of the group.
typedef float Partial[ROWS][OUTPUTS];

inline void fold(threadgroup const Partial *partial, device float *output, device const float *weights,
                 constant Shape &shape, uint group, uint thread_index) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = thread_index; i < shape.rows * OUTPUTS; i += THREADS) {
        const uint row = i / OUTPUTS, column = i % OUTPUTS;
        float sum = 0.0f;
#pragma unroll
        for (uint part = 0; part < PARTS; ++part) sum += partial[part][row][column];
        store(output, weights, shape, row, group * OUTPUTS + column, sum);
    }
}

struct Span {
    uint first, last, step;
};

inline Span runs_of(uint part, uint inputs) {
    const uint runs = inputs / RUN;
#if SPREAD
    return {part, runs, PARTS};
#else
    return {part * runs / PARTS, (part + 1) * runs / PARTS, 1};
#endif
}

// The sum of each group of 32 inputs of a row, which a minimum multiplies.
constant constexpr uint MOST_GROUPS = 64;
typedef float RowSums[ROWS][MOST_GROUPS];

inline void sum_rows(device const Value *input, constant Shape &shape, threadgroup RowSums &sums, uint thread_index) {
    const uint groups = shape.inputs / 32;
    for (uint i = thread_index; i < shape.rows * groups; i += THREADS) {
        device const Value *values = input + i / groups * shape.input_stride + i % groups * 32;
        float4 sum = 0.0f;
#pragma unroll
        for (uint w = 0; w < 8; ++w) {
#if MATRIX
            sum += float4(bfloat4(row_values(values, w)));  // as the matrix units round them
#else
            sum += row_values(values, w);
#endif
        }
        sums[i / groups][i % groups] = across(sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

#if !MATRIX
// ---- products in registers ----

kernel void lwie_dense(device const uchar *matrix [[buffer(0)]],
                       device const Value *input [[buffer(1)]],
                       device float *output [[buffer(2)]],
                       device const float *weights [[buffer(3)]],
                       constant Shape &shape [[buffer(4)]],
                       uint group [[threadgroup_position_in_grid]],
                       uint thread_index [[thread_index_in_threadgroup]]) {
#if PARTS > 1
    threadgroup Partial partial[PARTS];
#endif
#if FORMAT == 3
    threadgroup RowSums sums;
    sum_rows(input, shape, sums, thread_index);
#endif
#if AHEAD == 3
    threadgroup float4 held[ROWS][512];
    for (uint i = thread_index; i < shape.rows * (shape.inputs / 4); i += THREADS) {
        const uint r = i / (shape.inputs / 4), w = i % (shape.inputs / 4);
        held[r][w] = row_values(input + r * shape.input_stride, w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    const uint column = group * OUTPUTS + thread_index % OUTPUTS, part = thread_index / OUTPUTS;
    // Past the last output, a lane repeats it and stores nothing.
    const uint stored = min(column, shape.outputs - 1);
    const Span runs = runs_of(part, shape.inputs);
    float total[ROWS];
#pragma unroll
    for (uint r = 0; r < ROWS; ++r) total[r] = 0.0f;
#if AHEAD == 2
    Stored next = stored_run(place(matrix, shape, stored, runs.first), runs.first);
#endif
    for (uint run = runs.first; run < runs.last; run += runs.step) {
#if AHEAD == 2
        const Stored at = next;
        if (run + runs.step < runs.last) next = stored_run(place(matrix, shape, stored, run + runs.step), run + runs.step);
#elif AHEAD == 1
        const Stored at = stored_run(place(matrix, shape, stored, run), run);
#else
        const Place at = place(matrix, shape, stored, run);
#endif
#if FLOATS
        float4 values[WORDS];
#pragma unroll
        for (uint w = 0; w < WORDS; ++w) values[w] = weight(at, w);
#else
        const Scales scaled = scales(at, run);
        half4 values[WORDS];
#pragma unroll
        for (uint w = 0; w < WORDS; ++w) values[w] = code(at, w);
#endif
#pragma unroll
        for (uint r = 0; r < ROWS; ++r) {
            if (r >= shape.rows) break;
#if AHEAD == 3
            threadgroup const float4 *row = held[r] + run * WORDS;
#else
            device const Value *row = input + r * shape.input_stride + run * RUN;
#endif
#pragma unroll
            for (uint g = 0; g < GROUPS; ++g) {
                float4 sum = 0.0f;
#pragma unroll
                for (uint w = g * GROUP; w < (g + 1) * GROUP; ++w)
                    sum = fma(float4(values[w]), row_values(row, w), sum);
#if FLOATS
                total[r] += across(sum);
#else
                total[r] += across(sum) * scaled.scale[g];
#endif
#if FORMAT == 3
                total[r] -= scaled.minimum[g] * sums[r][run * 2 + g];
#endif
            }
        }
    }
#if PARTS > 1
#pragma unroll
    for (uint r = 0; r < ROWS; ++r) partial[part][r][thread_index % OUTPUTS] = total[r];
    fold(partial, output, weights, shape, group, thread_index);
#else
#pragma unroll
    for (uint r = 0; r < ROWS; ++r) store(output, weights, shape, r, column, total[r]);
#endif
}

#else
// ---- products in the matrix units ----
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

#if PARTS > SIMDS
#error "A SIMD group multiplies 32 outputs"
#endif

constant constexpr uint TILE_ROWS = SHORT ? 8 : 16;

// Where matmul2d(16, 32, 16) keeps its operands on the M5, for lane (x, y): left
// element 4 r + i is input x + i of row y + 8 r, right element 4 j + i is input
// x + i of column y + 8 j, and sum e is row y + 8 (e / 4 % 2) and column
// x + 16 (e / 8) + e % 4. The device check compares all of them. A tile of 8 rows
// leaves the sums of the second row of each pair unused.
inline uint2 matrix_place(uint lane) {
    return uint2(((lane >> 3) & 1) * 8 + (lane & 1) * 4, ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
}

#if DECODE < 6 || DECODE >= 8
constant constexpr uint STEP = 16, STEPS = RUN / STEP, HELD = 16;

// `decltype` keeps the operand's address space, which matmul2d refuses.
template <typename T>
using Operand = remove_addrspace_t<T>;

constant constexpr auto MATMUL =
    matmul2d_descriptor(TILE_ROWS, 32, STEP, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);

#if !SLIM_MIX
kernel void lwie_dense(device const uchar *matrix [[buffer(0)]],
                       device const Value *input [[buffer(1)]],
                       device float *output [[buffer(2)]],
                       device const float *weights [[buffer(3)]],
                       constant Shape &shape [[buffer(4)]],
                       uint group [[threadgroup_position_in_grid]],
                       uint simd [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
#if PARTS > 1
    threadgroup Partial partial[PARTS];
#endif
    const uint part = simd * 32 / OUTPUTS, first = simd * 32 % OUTPUTS;
    const uint2 at = matrix_place(lane);
    matmul2d<MATMUL, execution_simdgroup> op;
    auto right = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
#if DIRECT
    typedef tensor<device bfloat, extents<int, STEP, TILE_ROWS>, tensor_inline> Left;
    device bfloat *rows = (device bfloat *)const_cast<device Value *>(input);
    auto sums = op.template get_destination_cooperative_tensor<Left, Operand<decltype(right)>, float>();
#else
    auto left = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
    auto sums = op.template get_destination_cooperative_tensor<Operand<decltype(left)>, Operand<decltype(right)>, float>();
#endif
#pragma unroll
    for (uint e = 0; e < HELD; ++e) sums[ushort(e)] = 0.0f;

#if SLIM && DIRECT
    // Every column of a lane is in one tile.
    constexpr uint HEADERS = 32 * 4 * (CODES + PLACED);
    device const uchar *tile = matrix + (group * OUTPUTS + first) * (shape.inputs / 256) * BLOCK;
#if SPLIT
    device const uchar *behind = matrix + shape.outputs * (shape.inputs / 256) * BLOCK;
#endif
    for (uint half_run = part; half_run < shape.inputs / 32; half_run += PARTS) {
        device const uchar *block = tile + half_run / 8 * (32 * BLOCK);
        const uint group_of = half_run % 8, line = group_of / 2 * 32 + at.y;
        half4 values[2][4];
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint column = line + 8 * j, within = at.y + 8 * j;
#if SPLIT
            device const uchar *extra = behind + ((group * OUTPUTS + first + within) * (shape.inputs / RUN) + half_run / 2) * EXTRA;
#else
            device const uchar *extra = block + 32 * 4 * CODES + column * EXTRA;
#endif
            const Place from = {block + column * CODES, extra,
                                block + HEADERS + within * 16, block + HEADERS + 32 * 16 + within * 2};
#if FORMAT < 4
            const float2 scaled = scale_of(from, group_of, 0);
#endif
#pragma unroll
            for (uint s = 0; s < 2; ++s) {
#if FORMAT >= 4
                const float2 scaled = scale_of(from, group_of, s);
#endif
                values[s][j] = weights_of(from, group_of % 2 * 8 + s * 4 + at.x / 4, scaled.x, scaled.y);
            }
        }
#pragma unroll
        for (uint s = 0; s < 2; ++s) {
#pragma unroll
            for (uint j = 0; j < 4; ++j)
#pragma unroll
                for (uint i = 0; i < 4; ++i) right[ushort(4 * j + i)] = values[s][j][i];
            Left left(rows + half_run * 32 + s * STEP, extents<int, STEP, TILE_ROWS>(), array<int, 2>{1, int(shape.input_stride)});
            op.run(left, right, sums);
        }
    }
#else
    // Runs that follow each other in the part.
    constexpr uint together = BLOCKS ? 4 : 1;
    const Span runs = runs_of(part, shape.inputs / together);
    for (uint start = runs.first; start < runs.last; start += runs.step)
#pragma unroll
    for (uint next = 0; next < together; ++next) {
        const uint run = start * together + next;
        half4 values[STEPS][4];
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint column = min(group * OUTPUTS + first + at.y + 8 * j, shape.outputs - 1);
            const Place from = place(matrix, shape, column, run);
#if !FLOATS
            const Scales scaled = scales(from, run);
#endif
#pragma unroll
            for (uint s = 0; s < STEPS; ++s) {
                const uint w = s * 4 + at.x / 4;
#if FLOATS
                values[s][j] = half4(weight(from, w));
#else
                values[s][j] = weights_of(from, w, scaled.scale[w / GROUP], scaled.minimum[w / GROUP]);
#endif
            }
        }
#pragma unroll
        for (uint s = 0; s < STEPS; ++s) {
#pragma unroll
            for (uint j = 0; j < 4; ++j)
#pragma unroll
                for (uint i = 0; i < 4; ++i) right[ushort(4 * j + i)] = values[s][j][i];
#if DECODE == 4
#pragma unroll
            for (uint e = 0; e < HELD; ++e) sums[ushort(e)] += float(right[ushort(e)]);
            continue;
#endif
#if DIRECT
            Left left(rows + run * RUN + s * STEP, extents<int, STEP, TILE_ROWS>(), array<int, 2>{1, int(shape.input_stride)});
#else
#pragma unroll
            for (uint t = 0; t < 2; ++t) {
                const uint r = at.y + 8 * t;
                float4 row = 0.0f;
                if (r < min(uint(ROWS), shape.rows))
                    row = row_values(input + r * shape.input_stride + run * RUN, s * 4 + at.x / 4);
#pragma unroll
                for (uint i = 0; i < 4; ++i) left[ushort(4 * t + i)] = bfloat(row[i]);
            }
#endif
            op.run(left, right, sums);
        }
    }
#endif
#pragma unroll
    for (uint e = 0; e < HELD; ++e) {
        const uint row = at.y + e / 4 % 2 * 8, column = at.x + e / 8 * 16 + e % 4;
        if (row >= min(uint(ROWS), TILE_ROWS)) continue;
        const float sum = float(sums[ushort(e)]);
#if PARTS > 1
        partial[part][row][first + column] = sum;
#else
        store(output, weights, shape, row, group * OUTPUTS + first + column, sum);
#endif
    }
#if PARTS > 1
    fold(partial, output, weights, shape, group, simd * 32 + lane);
#endif
}
#endif

#else
// The units multiply the codes, which int8 holds as they are. A scale and a minimum
// serve GROUP * 4 inputs of a column, so they go to the sums of these inputs, where
// a lane has at most 16 values for each and not one for each weight. A weight then
// does not round at all.
#define HELD_CODES (DECODE == 7)
constant constexpr uint STEP = HELD_CODES ? 16 : GROUP * 4, STEPS = GROUP * 4 / STEP, HELD = 16;
constant constexpr auto MATMUL =
    matmul2d_descriptor(TILE_ROWS, 32, STEP, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);

#if DIRECT
typedef tensor<device bfloat, extents<int, STEP, TILE_ROWS>, tensor_inline> Left;
#else
typedef tensor<threadgroup bfloat, extents<int, STEP, TILE_ROWS>, tensor_inline> Left;
#endif
#if HELD_CODES
// Four codes as the units multiply them, a signed byte each.
inline uint signed_code(Place at, uint w) {
#if FORMAT == 2
    return ((device const uint *)at.codes)[w];
#elif FORMAT == 3
    return raw_code(at, w);
#else
    return ((raw_code(at, w) | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
#endif
}
#elif FORMAT == 2
// The arranged codes of Q8_0 are the operand.
typedef tensor<device int8_t, extents<int, STEP, 32>, tensor_inline> Right;
#else
typedef tensor<threadgroup int8_t, extents<int, STEP, 32>, tensor_inline> Right;
// The codes of a run for one column, a byte each and without a sign, 16 inputs in
// each vector.
inline void unpack_codes(Place at, threadgroup uint4 *to) {
    const uint4 low = ((device const uint4 *)at.codes)[0], next = ((device const uint4 *)at.codes)[1];
#if FORMAT == 3
    const uint2 extra = *(device const uint2 *)at.extra;
    const uint4 first(0, 1, 2, 3), last(4, 5, 6, 7);
    to[0] = (low & 0x0F0F0F0Fu) | ((uint4(extra.x) >> first & 0x01010101u) << 4);
    to[1] = (next & 0x0F0F0F0Fu) | ((uint4(extra.x) >> last & 0x01010101u) << 4);
    to[2] = (low >> 4 & 0x0F0F0F0Fu) | ((uint4(extra.y) >> first & 0x01010101u) << 4);
    to[3] = (next >> 4 & 0x0F0F0F0Fu) | ((uint4(extra.y) >> last & 0x01010101u) << 4);
#else
    // Q6_K has no minimum, so its zero point comes off here: 32 less, byte by byte.
    const uint4 extra = *(device const uint4 *)at.extra, shift(0, 2, 4, 6);
    const uint4 codes[4] = {
        joined(low & 0x0F0F0F0Fu, uint4(extra.x) >> shift & 0x03030303u),
        joined(next & 0x0F0F0F0Fu, uint4(extra.y) >> shift & 0x03030303u),
        joined(low >> 4 & 0x0F0F0F0Fu, uint4(extra.z) >> shift & 0x03030303u),
        joined(next >> 4 & 0x0F0F0F0Fu, uint4(extra.w) >> shift & 0x03030303u),
    };
#pragma unroll
    for (uint i = 0; i < 4; ++i) to[i] = ((codes[i] | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
#endif
}
#endif

kernel void lwie_dense(device const uchar *matrix [[buffer(0)]],
                       device const Value *input [[buffer(1)]],
                       device float *output [[buffer(2)]],
                       device const float *weights [[buffer(3)]],
                       constant Shape &shape [[buffer(4)]],
                       uint group [[threadgroup_position_in_grid]],
                       uint simd [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
#if PARTS > 1
    threadgroup Partial partial[PARTS];
#endif
#if FORMAT == 3
    threadgroup RowSums row_sums;
    sum_rows(input, shape, row_sums, simd * 32 + lane);
#endif
#if FORMAT != 2 && !HELD_CODES
    threadgroup uint4 codes[SIMDS][32][WORDS / 4];
#endif
#if !DIRECT
    threadgroup bfloat4 rows[SIMDS][TILE_ROWS][WORDS];
#endif
    // The scales of the 32 columns, and their minimums where the format has them.
    threadgroup float4 scale[SIMDS][GROUPS][8];
#if FORMAT == 3
    threadgroup float4 minimum[SIMDS][GROUPS][8];
#endif

    const uint part = simd * 32 / OUTPUTS, first = group * OUTPUTS + simd * 32 % OUTPUTS;
    const uint2 at = matrix_place(lane);
    matmul2d<MATMUL, execution_simdgroup> op;
#if HELD_CODES
    auto right = op.template get_right_input_cooperative_tensor<bfloat, int8_t, float>();
    typedef remove_addrspace_t<decltype(right)> Right;
#endif
    auto sums = op.template get_destination_cooperative_tensor<Left, Right, float>();
    // For rows `at.y + 8 t` and the columns from `at.x + 16 c` on.
    float4 total[2][2] = {};

    // Runs that follow each other in the part.
    constexpr uint together = BLOCKS ? 4 : 1;
    const Span runs = runs_of(part, shape.inputs / together);
    for (uint start = runs.first; start < runs.last; start += runs.step)
#pragma unroll
    for (uint next = 0; next < together; ++next) {
        const uint run = start * together + next;
        // Each lane prepares one column and its share of the rows.
        const Place from = place(matrix, shape, first + lane, run);
        const Scales scaled = scales(from, run);
#pragma unroll
        for (uint g = 0; g < GROUPS; ++g) {
            ((threadgroup float *)scale[simd][g])[lane] = scaled.scale[g];
#if FORMAT == 3
            // `scales` counts the minimum from the middle of the codes.
            ((threadgroup float *)minimum[simd][g])[lane] = scaled.minimum[g] + 16.0f * scaled.scale[g];
#endif
        }
#if FORMAT != 2 && !HELD_CODES
        unpack_codes(from, codes[simd][lane]);
#endif
#if !DIRECT
        for (uint i = lane; i < min(uint(ROWS), shape.rows) * WORDS; i += 32)
            rows[simd][i / WORDS][i % WORDS] = bfloat4(row_values(input + i / WORDS * shape.input_stride + run * RUN, i % WORDS));
#endif
        simdgroup_barrier(mem_flags::mem_threadgroup);
#if HELD_CODES
        // A lane holds inputs at.x to at.x + 3 of each step for four columns.
        uint held[4][GROUPS * STEPS];
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const Place column = place(matrix, shape, first + at.y + 8 * j, run);
#pragma unroll
            for (uint s = 0; s < GROUPS * STEPS; ++s) held[j][s] = signed_code(column, s * (STEP / 4) + at.x / 4);
        }
#endif
#pragma unroll
        for (uint g = 0; g < GROUPS; ++g) {
#pragma unroll
            for (uint e = 0; e < HELD; ++e) sums[ushort(e)] = 0.0f;
#pragma unroll
            for (uint s = 0; s < STEPS; ++s) {
                const uint from = (g * STEPS + s) * STEP;  // the first input in the run
#if DIRECT
                Left left((device bfloat *)const_cast<device Value *>(input) + run * RUN + from,
                          extents<int, STEP, TILE_ROWS>(), array<int, 2>{1, int(shape.input_stride)});
#else
                Left left((threadgroup bfloat *)rows[simd] + from, extents<int, STEP, TILE_ROWS>(), array<int, 2>{1, int(RUN)});
#endif
#if HELD_CODES
#pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const char4 four = as_type<char4>(held[j][g * STEPS + s]);
#pragma unroll
                    for (uint i = 0; i < 4; ++i) right[ushort(4 * j + i)] = four[i];
                }
#elif FORMAT == 2
                Right right((device int8_t *)const_cast<device uchar *>(place(matrix, shape, first, run).codes) + from,
                            extents<int, STEP, 32>(), array<int, 2>{1, int(RUN)});
#else
                Right right((threadgroup int8_t *)codes[simd] + from, extents<int, STEP, 32>(), array<int, 2>{1, int(RUN)});
#endif
                op.run(left, right, sums);
            }
#pragma unroll
            for (uint t = 0; t < 2; ++t) {
                const uint row = at.y + 8 * t;
                if (row >= min(uint(ROWS), TILE_ROWS)) continue;
#pragma unroll
                for (uint c = 0; c < 2; ++c) {
                    const uint e = 8 * c + 4 * t, four = at.x / 4 + 4 * c;
                    const float4 found(sums[ushort(e)], sums[ushort(e + 1)], sums[ushort(e + 2)], sums[ushort(e + 3)]);
                    total[t][c] = fma(found, scale[simd][g][four], total[t][c]);
#if FORMAT == 3
                    total[t][c] = fma(-minimum[simd][g][four], float4(row_sums[row][run * GROUPS + g]), total[t][c]);
#endif
                }
            }
        }
        // The next run takes the place of what the units have read.
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma unroll
    for (uint e = 0; e < HELD; ++e) {
        const uint t = e / 4 % 2, c = e / 8, row = at.y + 8 * t, column = at.x + 16 * c + e % 4;
        if (row >= min(uint(ROWS), TILE_ROWS)) continue;
#if PARTS > 1
        partial[part][row][simd * 32 % OUTPUTS + column] = total[t][c][e % 4];
#else
        store(output, weights, shape, row, first + column, total[t][c][e % 4]);
#endif
    }
#if PARTS > 1
    fold(partial, output, weights, shape, group, simd * 32 + lane);
#endif
}
#endif
#endif

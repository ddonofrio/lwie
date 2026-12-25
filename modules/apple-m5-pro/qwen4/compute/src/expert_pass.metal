#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// The expert pass of Qwen4-35B-A3B: hidden = SiLU(gate x) * (up x), then
// output = down hidden, for the 1 to 8 rows that share an expert. One dispatch
// of each kernel covers every tile, an expert with its rows. The journal
// entries QWEN4-18 to QWEN4-21 compare the choices below.
//
//   LAYOUT       0 file, 1 planes, 2 columns, 3 nibbles, 4 tiles
//                (src/expert.rs). With nibbles and tiles, the matrix units read
//                the codes of down from memory
//   NIBBLE_ROWS  rows of that product, 8 or 16: matmul2d refuses fewer
//   NIBBLE_FROM  smaller tiles compute down with METHOD 0 instead. With 0 all
//                go as in a chained pass, whose lanes load the codes
//   PIECES       SIMD groups that share 32 outputs of gate and up: 1, 2, 4 or 8
//   DIRECT       1: the matrix units read the shared expert's codes from memory
//   METHOD       0 rows: a SIMD group computes one output at a time, and each
//                  lane keeps its own 64 inputs for all of them
//                1 walk: a lane computes one output over all inputs
//   MATRIX_FROM  tiles of this many rows or more use the matrix units; 9 is never
//   ONE_FORM     1: in registers, a tile of any size takes the form for 8 rows, so
//                the rows beside a row do not change its bits
//   SCALE_FIRST  matrix units: 1 scales every weight before the product, 0
//                scales the sum of 32 products
//   STAGED       1: a lane decodes the scales of one column of down for the four
//                that use them, with SCALE_FIRST 1
//   ROW_ONCE     1: with pieces, a lane finds its row of the matrix units and
//                clears the rows past the tile once, not at every step
//   INT8_CODES   matrix units, with SCALE_FIRST 0: 1 passes the codes as int8
//   HOLD         rows method: up to this many rows keep their inputs in registers
//   LOCAL_TABLE  1 copies the code pairs to threadgroup memory
//   HIDDEN_BF16  1 stores hidden rows in BF16, which the matrix units need
//   COHERENT_BF16  0 has threadgroups share hidden rows, and output rows in BF16,
//                as whole numbers with the same bits. An Apple M1 hangs in a kernel
//                that reads or writes BF16 in coherent memory (QWEN4-36)
//   CHAINED      1 builds lwie_expert_pass, both products in one dispatch. Down
//                copies its hidden rows to threadgroup memory
//                2 is the same without the copy: the lanes load the hidden
//                rows, so the matrix units take every weight from registers
//   SHARED       1 also accepts the Q8_0 shared expert, in the file's order
//   SIMDS        SIMD groups in a threadgroup, 32 outputs each
//   SYSTEM       1 lets a running kernel read a matrix that the host has just
//                written, in the order STORED. It needs a memory scope that
//                Metal's public headers leave out
//   JOINED       1 lets other threadgroups of the dispatch read the output rows
//   OUTPUT_BF16  1 stores the output rows in BF16, as Splash does
//   NARROW       1 decodes with less arithmetic and the same results: 4-bit codes
//                stay the low bits of FP16 numbers, and Q8_0 scales in FP16
//   SHARED_TILES 1 takes the shared expert in the order of `arrange_shared`
//                (src/expert.rs), 32 rows side by side
//   AHEAD        1: with walk, a lane loads the next 64 codes before it computes
//   STEP         inputs that a product of the matrix units takes, 16 or 32
//   SHORT_UNITS  1: a turn of the loops around the matrix units takes 32 inputs and
//                not 64, so that less code runs. The bits stay
//   SHORT_LANES  1: the same for the products in registers, with walk
#ifndef LAYOUT
#define LAYOUT 0
#endif
#ifndef NIBBLE_ROWS
#define NIBBLE_ROWS 16
#endif
#ifndef NIBBLE_FROM
#define NIBBLE_FROM 1
#endif
#ifndef CHAINED
#define CHAINED 0
#endif
#ifndef PIECES
#define PIECES 1
#endif
#ifndef DIRECT
#define DIRECT 0
#endif
#ifndef METHOD
#define METHOD 0
#endif
#ifndef ONE_FORM
#define ONE_FORM 0
#endif
#ifndef MATRIX_FROM
#define MATRIX_FROM 9
#endif
#ifndef SCALE_FIRST
#define SCALE_FIRST 1
#endif
#ifndef STAGED
#define STAGED 0
#endif
#ifndef ROW_ONCE
#define ROW_ONCE 0
#endif
#ifndef INT8_CODES
#define INT8_CODES 0
#endif
#ifndef HOLD
#define HOLD 2
#endif
#ifndef LOCAL_TABLE
#define LOCAL_TABLE 0
#endif
#ifndef HIDDEN_BF16
#define HIDDEN_BF16 1
#endif
#ifndef COHERENT_BF16
#define COHERENT_BF16 1
#endif
#ifndef SHARED
#define SHARED 0
#endif
#ifndef SIMDS
#define SIMDS 4
#endif

#ifndef JOINED
#define JOINED 0
#endif
#ifndef OUTPUT_BF16
#define OUTPUT_BF16 0
#endif
#ifndef NARROW
#define NARROW 0
#endif
#ifndef SHARED_TILES
#define SHARED_TILES 0
#endif
#ifndef AHEAD
#define AHEAD 0
#endif
#ifndef SHORT_UNITS
#define SHORT_UNITS 0
#endif
#ifndef SHORT_LANES
#define SHORT_LANES 0
#endif
#ifndef STEP
#define STEP 16
#endif
#ifndef SYSTEM
#define SYSTEM 0
#endif
#if SYSTEM
// After the headers above, which turn the qualifier `coherent(system)` off again.
#pragma METAL internals : enable
#endif

#define COLUMNS (LAYOUT == 2 || LAYOUT == 4)
#define NIBBLES (LAYOUT == 3 || LAYOUT == 4)
// matmul2d reads operands from memory only where that memory is not coherent.
#define DOWN_FROM_MEMORY (NIBBLES && CHAINED != 2 && NIBBLE_FROM >= 1 && NIBBLE_FROM <= 8)

#if HIDDEN_BF16
typedef bfloat Hidden;
#else
typedef float Hidden;
#endif

// In a chained pass, other threadgroups of the dispatch write the hidden rows.
// `HiddenBits` is how they lie in that memory, and `HiddenIn` what down reads.
#if CHAINED && HIDDEN_BF16 && !COHERENT_BF16
typedef ushort HiddenBits;
#define TO_BITS(value) as_type<ushort>(value)
#define FROM_BITS(four) as_type<bfloat4>(four)
#else
typedef Hidden HiddenBits;
#define TO_BITS(value) value
#define FROM_BITS(four) four
#endif
#if CHAINED == 1
#define HIDDEN_SPACE threadgroup
typedef Hidden HiddenIn;
#elif CHAINED == 2
#define HIDDEN_SPACE device coherent(device)
typedef HiddenBits HiddenIn;
#else
#define HIDDEN_SPACE device
typedef Hidden HiddenIn;
#endif
#if CHAINED
typedef device coherent(device) HiddenBits *HiddenOut;
#else
typedef device HiddenBits *HiddenOut;
#endif

// The kernel that adds the output rows can read them while others are written.
#if OUTPUT_BF16 && !COHERENT_BF16
typedef ushort Output;
#define TO_OUTPUT(value) as_type<ushort>(bfloat(value))
#define FROM_OUTPUT(value) float(as_type<bfloat>(value))
#elif OUTPUT_BF16
typedef bfloat Output;
#define TO_OUTPUT(value) bfloat(value)
#define FROM_OUTPUT(value) float(value)
#else
typedef float Output;
#define TO_OUTPUT(value) value
#define FROM_OUTPUT(value) value
#endif
#if JOINED
typedef device coherent(device) Output *OutputRows;
#else
typedef device Output *OutputRows;
#endif

#if LOCAL_TABLE
typedef threadgroup const half2 *Pairs;
#else
typedef constant half2 *Pairs;
#endif

constant constexpr uint WIDTH = 2048, INNER = 512;
constant constexpr uint IQ4_XS = 0, Q4_K = 1, Q8_0 = 2;
// Added to a format, a matrix in the order of the file whatever LAYOUT says.
constant constexpr uint STORED = 4;
// Added to a format, a matrix that other threadgroups of the same dispatch write.
constant constexpr uint FRESH = 8;
// Whether a matrix has its 4-bit codes in tiles.
template <uint F>
constant constexpr bool TILED = (F & 3) == Q4_K && !(F & STORED);
// Whether a matrix is the shared expert's, in the order of `arrange_shared`.
template <uint F>
constant constexpr bool SHARED_TILED = SHARED_TILES && F == Q8_0;
constant constexpr uint GATE_BYTES = 557056, EXPERT_BYTES = 1703936, SHARED_GATE_BYTES = 1114112;

struct Tile {
    uint slot;         // the expert's place in the store
    uint first_route;  // its rows are consecutive in `routes`, `hidden` and `output`
    uint rows;         // 1 to 8
    uint shared;       // 1 for the shared expert
};

// ---- weights ----

// Where a matrix lies. A running kernel sees what the host has written meanwhile
// only through the memory scope of the system: other loads can find older bytes in
// the caches of the device. So with SYSTEM a matrix in the order STORED uses it.
// Other threadgroups of a dispatch need the scope of the device in the same way.
template <uint WRITER>
struct Memory {
    typedef device const uchar *Bytes;
    template <typename T>
    static T load(Bytes at) { return *(device const T *)at; }
};
template <>
struct Memory<FRESH> {
    typedef device coherent(device) const uchar *Bytes;
    template <typename T>
    static T load(Bytes at) { return *(device coherent(device) const T *)at; }
};
#if SYSTEM
template <>
struct Memory<STORED> {
    typedef coherent(system) device const uchar *Bytes;
    template <typename T>
    static T load(Bytes at) { return *(coherent(system) device const T *)at; }
};
#endif

template <uint F>
using Bytes = typename Memory<F & (STORED | FRESH)>::Bytes;

template <uint F, typename T>
inline T load(Bytes<F> at) {
    return Memory<F & (STORED | FRESH)>::template load<T>(at);
}

// The 32 bytes of codes of 64 consecutive inputs of a row, and their header.
// Q8_0 has no such run: `codes` is then the first of two blocks of 34 bytes, or
// the first of two groups of 32 bytes with SHARED_TILES.
template <uint F>
struct Place {
    Bytes<F> codes;
    Bytes<F> header;
};

// In `nibbles` and `tiles`, 32 rows of down hold their codes and then their headers, in the
// bytes that the same rows fill in the file.
constant constexpr uint DOWN_TILE = 9216, DOWN_CODES = 8192;

template <uint F>
inline Place<F> place(Bytes<F> matrix, uint rows, uint inputs, uint row, uint run) {
    if (SHARED_TILED<F>) {
        const uint groups = inputs / 32, at = (row / 32 * groups + run * 2) * 32 + row % 32;
        return {matrix + at * 32, matrix + rows * groups * 32 + at * 2};
    }
    if ((F & 3) == Q8_0) {
        const Bytes<F> codes = matrix + (row * (inputs / 64) + run) * 68;
        return {codes, codes};
    }
    const uint header = (F & 3) == Q4_K ? 16 : 8, blocks = inputs / 256, block = run / 4;
    const uint index = row * blocks + block;
    if (F & STORED) {
        const Bytes<F> start = matrix + index * (header + 128);
        return {start + header + (run % 4) * 32, start};
    }
#if NIBBLES
    if ((F & 3) == Q4_K) {
        const Bytes<F> tile = matrix + row / 32 * DOWN_TILE;
        return {tile + (run * 64 + row % 32) * 16, tile + DOWN_CODES + (block * 32 + row % 32) * 16};
    }
#endif
#if LAYOUT == 0 || LAYOUT == 3
    const Bytes<F> start = matrix + index * (header + 128);
    return {start + header + (run % 4) * 32, start};
#elif LAYOUT == 1
    return {matrix + index * 128 + (run % 4) * 32, matrix + rows * blocks * 128 + index * header};
#else
    const uint tile = row / 32 * blocks, lane = row % 32;
    return {matrix + ((tile * 4 + run) * 32 + lane) * 32,
            matrix + rows * blocks * 128 + ((tile + block) * 32 + lane) * header};
#endif
}

// What a code of one is worth beside what `codes` returns. NARROW leaves the
// codes of Q4_K as the low bits of FP16 numbers, each 2^-24 of its value. Those
// are subnormal, so the device must not take them for zero. An Apple M5 Pro
// keeps them, and tests/expert_forms.rs fails on a device that does not.
template <uint F>
constant constexpr float CODE_UNIT = NARROW && TILED<F> ? 0x1p24f : 1.0f;

// The two groups of 32 inputs of a run: a weight is scale * code - minimum.
struct Scales {
    float scale[2];
    float minimum[2];
};

// The bytes of a run's header: of Q8_0 the two scales, each in the low half of a word.
template <uint F>
inline uint4 header_of(Place<F> at) {
    if ((F & 3) == Q8_0)
        return uint4(load<F, ushort>(at.header), load<F, ushort>(at.header + (SHARED_TILED<F> ? 64 : 34)), 0, 0);
    if ((F & 3) == IQ4_XS) return uint4(uint2(load<F, packed_uint2>(at.header)), 0, 0);
    return uint4(load<F, packed_uint4>(at.header));
}

template <uint F>
inline Scales scales(uint4 h, uint run) {
    Scales result;
    if ((F & 3) == Q8_0) {
        result.scale[0] = float(as_type<half>(ushort(h.x)));
        result.scale[1] = float(as_type<half>(ushort(h.y)));
        result.minimum[0] = result.minimum[1] = 0.0f;
        return result;
    }
    const uint first = (run % 4) * 2;
    if ((F & 3) == IQ4_XS) {
        const float scale = float(as_type<half>(ushort(h.x & 0xFFFFu)));
        for (uint j = 0; j < 2; ++j) {
            const uint group = first + j;
            const uint low = (h.y >> (4 * group)) & 15u, high = (h.x >> (16 + 2 * group)) & 3u;
            result.scale[j] = scale * float(int(low | (high << 4)) - 32);
            result.minimum[j] = 0.0f;
        }
        return result;
    }
    const float scale = float(as_type<half>(ushort(h.x & 0xFFFFu)));
    const float minimum = float(as_type<half>(ushort(h.x >> 16)));
    for (uint j = 0; j < 2; ++j) {
        const uint group = first + j, shift = 8 * (group % 4);
        uint s, m;
        if (group < 4) {
            s = (h.y >> shift) & 63u;
            m = (h.z >> shift) & 63u;
        } else {
            s = ((h.w >> shift) & 15u) | (((h.y >> (shift + 6)) & 3u) << 4);
            m = ((h.w >> (shift + 4)) & 15u) | (((h.z >> (shift + 6)) & 3u) << 4);
        }
        result.scale[j] = scale * float(s) * CODE_UNIT<F>;
        result.minimum[j] = minimum * float(m);
    }
    return result;
}

template <uint F>
inline Scales scales(Place<F> at, uint run) {
    return scales<F>(header_of<F>(at), run);
}

// As `header_of` and `scales` for one group of 32 inputs of a run.
template <uint F>
inline uint4 group_header(Place<F> at, uint half_run) {
    if ((F & 3) == Q8_0) return uint4(load<F, ushort>(at.header + half_run * (SHARED_TILED<F> ? 64 : 34)), 0, 0, 0);
    return header_of<F>(at);
}

// The scale and the minimum of a group, counted along the row.
template <uint F>
inline float2 group_scale(uint4 h, uint group) {
    group %= 8;
    const float scale = float(as_type<half>(ushort(h.x & 0xFFFFu)));
    if ((F & 3) == Q8_0) return float2(scale, 0.0f);
    if ((F & 3) == IQ4_XS) {
        const uint low = (h.y >> (4 * group)) & 15u, high = (h.x >> (16 + 2 * group)) & 3u;
        return float2(scale * float(int(low | (high << 4)) - 32), 0.0f);
    }
    const float minimum = float(as_type<half>(ushort(h.x >> 16)));
    const uint shift = 8 * (group % 4);
    const uint2 six = uint2(h.y, h.z) >> shift;
    const uint2 both = group < 4 ? six & 63u : ((uint2(h.w) >> (shift + uint2(0, 4))) & 15u) | ((six >> 6 & 3u) << 4);
    return float2(scale * float(both.x) * CODE_UNIT<F>, minimum * float(both.y));
}

inline half4 signed_codes(uint word) { return half4(as_type<char4>(word)); }

template <uint F>
inline uint q8_word(Bytes<F> codes) {
    return uint(load<F, ushort>(codes)) | (uint(load<F, ushort>(codes + 2)) << 16);
}

inline void iq4_pairs(uint word, Pairs pairs, thread half4 &low, thread half4 &high) {
    const half2 a = pairs[word & 255u], b = pairs[(word >> 8) & 255u], c = pairs[(word >> 16) & 255u], d = pairs[word >> 24];
    low = half4(a.x, b.x, c.x, d.x);
    high = half4(a.y, b.y, c.y, d.y);
}

// Eight codes of four bytes, the even input in the low half, in units of CODE_UNIT.
inline void nibble_pairs(uint word, thread half4 &first, thread half4 &second) {
#if NARROW
    const ushort2 halves = as_type<ushort2>(word);
    first = as_type<half4>((ushort4(halves.x) >> ushort4(0, 4, 8, 12)) & ushort(15));
    second = as_type<half4>((ushort4(halves.y) >> ushort4(0, 4, 8, 12)) & ushort(15));
    return;
#endif
    const half4 even = half4(as_type<uchar4>(word & 0x0F0F0F0Fu)), odd = half4(as_type<uchar4>((word >> 4) & 0x0F0F0F0Fu));
    first = half4(even.x, odd.x, even.y, odd.y);
    second = half4(even.z, odd.z, even.w, odd.w);
}

// All 64 codes of a run, in input order. Every code value is exact in FP16.
struct Codes {
    half4 v[16];
};

// The bytes of those codes, for formats that keep them in words.
struct Words {
    uint4 v[4];
};

template <uint F>
inline Words words(Place<F> at) {
    Words result;
    result.v[0] = uint4(load<F, packed_uint4>(at.codes));
    result.v[1] = uint4(load<F, packed_uint4>(at.codes + (TILED<F> ? 512 : 16)));
    if (SHARED_TILED<F>) {
        result.v[2] = uint4(load<F, packed_uint4>(at.codes + 1024));
        result.v[3] = uint4(load<F, packed_uint4>(at.codes + 1040));
    }
    return result;
}

template <uint F>
inline Codes codes(Words from, Pairs pairs) {
    Codes result;
    if (SHARED_TILED<F>) {
#pragma unroll
        for (uint w = 0; w < 16; ++w) result.v[w] = signed_codes(from.v[w / 8 * 2 + w % 4 / 2][w % 4 % 2 * 2 + w / 4 % 2]);
        return result;
    }
    const uint4 a = from.v[0], b = from.v[1];
#if NIBBLES
    if (TILED<F>) {
#pragma unroll
        for (uint w = 0; w < 4; ++w) {
            nibble_pairs(a[w], result.v[2 * w], result.v[2 * w + 1]);
            nibble_pairs(b[w], result.v[8 + 2 * w], result.v[9 + 2 * w]);
        }
        return result;
    }
#endif
#pragma unroll
    for (uint w = 0; w < 4; ++w) {
        if ((F & 3) == IQ4_XS) {
            iq4_pairs(a[w], pairs, result.v[w], result.v[4 + w]);
            iq4_pairs(b[w], pairs, result.v[8 + w], result.v[12 + w]);
        } else {
            result.v[w] = half4(as_type<uchar4>(a[w] & 0x0F0F0F0Fu));
            result.v[4 + w] = half4(as_type<uchar4>(b[w] & 0x0F0F0F0Fu));
            result.v[8 + w] = half4(as_type<uchar4>((a[w] >> 4) & 0x0F0F0F0Fu));
            result.v[12 + w] = half4(as_type<uchar4>((b[w] >> 4) & 0x0F0F0F0Fu));
        }
    }
    return result;
}

// Whether the codes have words: the blocks of Q8_0 in the file's order do not.
template <uint F>
constant constexpr bool IN_WORDS = (F & 3) != Q8_0 || SHARED_TILED<F>;

template <uint F>
inline Codes codes(Place<F> at, Pairs pairs) {
    if (IN_WORDS<F>) return codes<F>(words<F>(at), pairs);
    Codes result;
#pragma unroll
    for (uint w = 0; w < 16; ++w) result.v[w] = signed_codes(q8_word<F>(at.codes + w / 8 * 34 + 2 + w % 8 * 4));
    return result;
}

// The codes and scales of a row's runs, one after another. With AHEAD the bytes
// of the next run are on their way while a lane computes with this one.
template <uint F>
struct Runs {
    Bytes<F> matrix;
    uint rows, inputs, row, end;
    Words next;
    uint4 next_header;

    void fetch(uint run) thread {
        const Place<F> at = place<F>(matrix, rows, inputs, row, run);
        next = words<F>(at);
        next_header = header_of<F>(at);
    }
    void begin(uint run) thread {
        if (AHEAD && IN_WORDS<F>) fetch(run);
    }
    void take(uint run, Pairs pairs, thread Codes &run_codes, thread Scales &run_scales) thread {
        if (AHEAD && IN_WORDS<F>) {
            run_codes = codes<F>(next, pairs);
            run_scales = scales<F>(next_header, run);
            if (run + 1 < end) fetch(run + 1);
            return;
        }
        const Place<F> at = place<F>(matrix, rows, inputs, row, run);
        run_codes = codes<F>(at, pairs);
        run_scales = scales<F>(at, run);
    }
};

// The codes and the scale of a row's groups of 32 inputs, one after another, as
// `Runs` gives those of 64.
template <uint F>
struct Groups {
    Bytes<F> matrix;
    uint rows, inputs, row, end;
    uint4 next[2];
    uint4 next_header;

    void fetch(uint group) thread {
        const Place<F> at = place<F>(matrix, rows, inputs, row, group / 2);
        const uint half_run = group % 2;
        next_header = group_header<F>(at, half_run);
        if (SHARED_TILED<F>) {
            next[0] = uint4(load<F, packed_uint4>(at.codes + half_run * 1024));
            next[1] = uint4(load<F, packed_uint4>(at.codes + half_run * 1024 + 16));
        } else if ((F & 3) == Q8_0) {
#pragma unroll
            for (uint w = 0; w < 8; ++w) next[w / 4][w % 4] = q8_word<F>(at.codes + half_run * 34 + 2 + w * 4);
        } else if ((F & 3) == IQ4_XS || TILED<F>) {
            next[0] = uint4(load<F, packed_uint4>(at.codes + half_run * (TILED<F> ? 512 : 16)));
        } else {
            next[0] = uint4(load<F, packed_uint4>(at.codes)) >> (4 * half_run);
            next[1] = uint4(load<F, packed_uint4>(at.codes + 16)) >> (4 * half_run);
        }
    }
    void begin(uint group) thread {
        if (AHEAD && IN_WORDS<F>) fetch(group);
    }
    // Returns the scale and the minimum.
    float2 take(uint group, Pairs pairs, thread half4 (&codes)[8]) thread {
        if (!(AHEAD && IN_WORDS<F>)) fetch(group);
#pragma unroll
        for (uint w = 0; w < 4; ++w) {
            if (SHARED_TILED<F>) {
                codes[w] = signed_codes(next[w / 2][w % 2 * 2]);
                codes[4 + w] = signed_codes(next[w / 2][w % 2 * 2 + 1]);
            } else if ((F & 3) == Q8_0) {
                codes[w] = signed_codes(next[0][w]);
                codes[4 + w] = signed_codes(next[1][w]);
            } else if ((F & 3) == IQ4_XS) {
                iq4_pairs(next[0][w], pairs, codes[w], codes[4 + w]);
            } else if (TILED<F>) {
                nibble_pairs(next[0][w], codes[2 * w], codes[2 * w + 1]);
            } else {
                codes[w] = half4(as_type<uchar4>(next[0][w] & 0x0F0F0F0Fu));
                codes[4 + w] = half4(as_type<uchar4>(next[1][w] & 0x0F0F0F0Fu));
            }
        }
        const float2 scale = group_scale<F>(next_header, group);
        if (AHEAD && IN_WORDS<F> && group + 1 < end) fetch(group + 1);
        return scale;
    }
};

// ---- products in registers ----

template <typename T>
struct HeldInputs {
    vec<T, 4> v[16];
    float4 at(uint w) const thread { return float4(v[w]); }
};

// Inputs that stay in memory: those of gate and up, and the hidden rows.
struct GateInputs {
    typedef bfloat Value;
    device const bfloat *start;
    bfloat4 stored(uint w) const thread { return ((device const bfloat4 *)start)[w]; }
    float4 at(uint w) const thread { return float4(stored(w)); }
};

struct DownInputs {
    typedef Hidden Value;
    HIDDEN_SPACE const HiddenIn *start;
    vec<Hidden, 4> stored(uint w) const thread { return FROM_BITS(((HIDDEN_SPACE const vec<HiddenIn, 4> *)start)[w]); }
    float4 at(uint w) const thread { return float4(stored(w)); }
};

inline float across(float4 v) { return v.x + v.y + v.z + v.w; }

// The products of a run's 64 weights with one row. Each group of 32 is summed
// before its scale. `sums` holds the row's own sums of both groups, for Q4_K.
template <uint F, typename Inputs>
inline float product(thread const Codes &codes, thread const Scales &scales, thread const Inputs &inputs, float2 sums) {
    float4 first = 0.0f, second = 0.0f;
#pragma unroll
    for (uint w = 0; w < 8; ++w) {
        first = fma(float4(codes.v[w]), inputs.at(w), first);
        second = fma(float4(codes.v[8 + w]), inputs.at(8 + w), second);
    }
    float result = across(first) * scales.scale[0] + across(second) * scales.scale[1];
    if ((F & 3) == Q4_K) result -= scales.minimum[0] * sums.x + scales.minimum[1] * sums.y;
    return result;
}

// The product of a lane's row with R rows of inputs, 32 inputs a turn. `Sums` gives
// a row's own sums of both groups of a run. The two groups of a run are added to
// each other before the total, as in `product`.
template <uint F, uint R, typename Inputs, typename Start, typename Sums>
inline void product_of_groups(thread Groups<F> &groups, uint begin, uint end, thread const Start (&start)[R], Pairs pairs, Sums sums,
                              thread float (&total)[R]) {
    float held[R];
    float2 held_scale = 0.0f;
    groups.begin(begin);
#pragma nounroll
    for (uint group = begin; group < end; ++group) {
        half4 codes[8];
        const float2 scale = groups.take(group, pairs, codes);
        float all[R];
#pragma unroll
        for (uint r = 0; r < R; ++r) {
            Inputs x;
            x.start = start[r] + group * 32;
            float4 sum = 0.0f;
#pragma unroll
            for (uint w = 0; w < 8; ++w) sum = fma(float4(codes[w]), x.at(w), sum);
            all[r] = across(sum);
        }
        if (group % 2 == 0) {
#pragma unroll
            for (uint r = 0; r < R; ++r) held[r] = all[r];
            held_scale = scale;
            continue;
        }
#pragma unroll
        for (uint r = 0; r < R; ++r) {
            float result = held[r] * held_scale.x + all[r] * scale.x;
            if ((F & 3) == Q4_K) {
                const float2 own = sums(r, group / 2);
                result -= held_scale.y * own.x + scale.y * own.y;
            }
            total[r] += result;
        }
    }
}

struct NoSums {
    float2 operator()(uint, uint) const thread { return 0.0f; }
};

template <typename Inputs>
inline float2 input_sums(thread const Inputs &inputs) {
    float4 first = 0.0f, second = 0.0f;
#pragma unroll
    for (uint w = 0; w < 8; ++w) {
        first += inputs.at(w);
        second += inputs.at(8 + w);
    }
    return float2(across(first), across(second));
}

inline float activation(float gate, float up) { return gate / (1.0f + exp(-gate)) * up; }

// Row r of a tile, or its last row past the end.
struct GateRows {
    device const bfloat *input;
    device const uint *routes;
    uint rows;
    device const bfloat *at(uint r) const thread { return input + routes[min(r, rows - 1)] * WIDTH; }
    bfloat4 four(uint r, uint x) const thread { return ((device const bfloat4 *)(at(r) + x))[0]; }
    static bfloat4 load(device const bfloat *at) { return ((device const bfloat4 *)at)[0]; }
};

struct HiddenRows {
    HIDDEN_SPACE const HiddenIn *hidden;
    uint rows;
    HIDDEN_SPACE const HiddenIn *at(uint r) const thread { return hidden + min(r, rows - 1) * INNER; }
#if HIDDEN_BF16
    bfloat4 four(uint r, uint x) const thread { return FROM_BITS(((HIDDEN_SPACE const vec<HiddenIn, 4> *)(at(r) + x))[0]); }
    static bfloat4 load(HIDDEN_SPACE const HiddenIn *at) { return FROM_BITS(((HIDDEN_SPACE const vec<HiddenIn, 4> *)at)[0]); }
#endif
};

template <typename Inputs, uint R>
struct Rows {
    HeldInputs<typename Inputs::Value> held[R <= HOLD ? R : 1];
    Inputs direct[R];
};

template <typename Inputs, uint R, typename Source>
inline void take(Source source, uint run, thread Rows<Inputs, R> &rows) {
#pragma unroll
    for (uint r = 0; r < R; ++r) {
        rows.direct[r].start = source.at(r) + run * 64;
        if (R <= HOLD) {
#pragma unroll
            for (uint w = 0; w < 16; ++w) rows.held[r <= HOLD - 1 ? r : 0].v[w] = rows.direct[r].stored(w);
        }
    }
}

template <uint F, uint R, typename Inputs>
inline float row_product(thread const Codes &codes, thread const Scales &scales, thread const Rows<Inputs, R> &rows, uint r, float2 sums) {
    if (R <= HOLD) return product<F>(codes, scales, rows.held[r], sums);
    return product<F>(codes, scales, rows.direct[r], sums);
}

template <uint F, uint R>
inline void gate_up_rows(Bytes<F> gate, Bytes<F> up, GateRows source, HiddenOut hidden,
                         uint first, Pairs pairs, uint lane) {
    Rows<GateInputs, R> rows;
    take<GateInputs, R>(source, lane, rows);
    for (uint c = 0; c < 32 / PIECES; ++c) {
        const Place<F> g = place<F>(gate, INNER, WIDTH, first + c, lane), u = place<F>(up, INNER, WIDTH, first + c, lane);
        const Codes gate_codes = codes<F>(g, pairs), up_codes = codes<F>(u, pairs);
        const Scales gate_scales = scales<F>(g, lane), up_scales = scales<F>(u, lane);
#pragma unroll
        for (uint r = 0; r < R; ++r) {
            const float gate_sum = simd_sum(row_product<F, R>(gate_codes, gate_scales, rows, r, float2(0.0f)));
            const float up_sum = simd_sum(row_product<F, R>(up_codes, up_scales, rows, r, float2(0.0f)));
            if (lane == c && r < source.rows) hidden[r * INNER + first + c] = TO_BITS(Hidden(activation(gate_sum, up_sum)));
        }
    }
}

// 512 inputs are 8 runs, so a SIMD group computes four outputs at a time.
template <uint F, uint R>
inline void down_rows(Bytes<F> down, HiddenRows source, OutputRows output, uint first, Pairs pairs, uint lane) {
    const uint run = lane % 8, quarter = lane / 8;
    Rows<DownInputs, R> rows;
    take<DownInputs, R>(source, run, rows);
    float2 sums[R];
#pragma unroll
    for (uint r = 0; r < R; ++r) sums[r] = (F & 3) != Q4_K ? float2(0.0f) : R <= HOLD ? input_sums(rows.held[R <= HOLD ? r : 0]) : input_sums(rows.direct[r]);
    for (uint c = 0; c < 8; ++c) {
        const uint n = first + c * 4 + quarter;
        const Place<F> d = place<F>(down, WIDTH, INNER, n, run);
        const Codes down_codes = codes<F>(d, pairs);
        const Scales down_scales = scales<F>(d, run);
#pragma unroll
        for (uint r = 0; r < R; ++r) {
            float sum = row_product<F, R>(down_codes, down_scales, rows, r, sums[r]);
            sum += simd_shuffle_xor(sum, ushort(1));
            sum += simd_shuffle_xor(sum, ushort(2));
            sum += simd_shuffle_xor(sum, ushort(4));
            if (run == 0 && r < source.rows) output[r * WIDTH + n] = TO_OUTPUT(sum);
        }
    }
}

template <uint F, uint R>
inline void gate_up_walk(Bytes<F> gate, Bytes<F> up, GateRows source, HiddenOut hidden,
                         uint n, Pairs pairs) {
    float gate_sum[R], up_sum[R];
    device const bfloat *start[R];
#pragma unroll
    for (uint r = 0; r < R; ++r) {
        gate_sum[r] = up_sum[r] = 0.0f;
        start[r] = source.at(r);
    }
    for (uint run = 0; run < WIDTH / 64; ++run) {
        const Place<F> g = place<F>(gate, INNER, WIDTH, n, run), u = place<F>(up, INNER, WIDTH, n, run);
        const Codes gate_codes = codes<F>(g, pairs), up_codes = codes<F>(u, pairs);
        const Scales gate_scales = scales<F>(g, run), up_scales = scales<F>(u, run);
#pragma unroll
        for (uint r = 0; r < R; ++r) {
            HeldInputs<bfloat> x;
#pragma unroll
            for (uint w = 0; w < 16; ++w) x.v[w] = ((device const vec<bfloat, 4> *)(start[r] + run * 64))[w];
            gate_sum[r] += product<F>(gate_codes, gate_scales, x, float2(0.0f));
            up_sum[r] += product<F>(up_codes, up_scales, x, float2(0.0f));
        }
    }
#pragma unroll
    for (uint r = 0; r < R; ++r)
        if (r < source.rows) hidden[r * INNER + n] = TO_BITS(Hidden(activation(gate_sum[r], up_sum[r])));
}

// The sums of each group of 32 hidden values, which every output of Q4_K needs.
typedef float2 RowSums[8][INNER / 64];

inline void hidden_sums(HiddenRows source, threadgroup RowSums &sums, uint lane) {
    for (uint index = lane; index < source.rows * (INNER / 64); index += 32) {
        const uint r = index / (INNER / 64), run = index % (INNER / 64);
        DownInputs x;
        x.start = source.at(r) + run * 64;
        sums[r][run] = input_sums(x);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

struct TileSums {
    const threadgroup RowSums &sums;
    uint rows;
    float2 operator()(uint r, uint run) const thread { return sums[min(r, rows - 1)][run]; }
};

template <uint F, uint R>
inline void down_walk(Bytes<F> down, HiddenRows source, OutputRows output, uint n, Pairs pairs,
                      threadgroup const RowSums &sums) {
    float sum[R];
    HIDDEN_SPACE const HiddenIn *start[R];
#pragma unroll
    for (uint r = 0; r < R; ++r) {
        sum[r] = 0.0f;
        start[r] = source.at(r);
    }
#if SHORT_LANES
    Groups<F> groups{down, WIDTH, INNER, n, INNER / 32};
    product_of_groups<F, R, DownInputs>(groups, 0, INNER / 32, start, pairs, TileSums{sums, source.rows}, sum);
#else
    Runs<F> runs{down, WIDTH, INNER, n, INNER / 64};
    runs.begin(0);
    for (uint run = 0; run < INNER / 64; ++run) {
        Codes down_codes;
        Scales down_scales;
        runs.take(run, pairs, down_codes, down_scales);
#pragma unroll
        for (uint r = 0; r < R; ++r) {
            DownInputs x;
            x.start = start[r] + run * 64;
            const float2 row_sums = (F & 3) == Q4_K ? sums[min(r, source.rows - 1)][run] : float2(0.0f);
            sum[r] += product<F>(down_codes, down_scales, x, row_sums);
        }
    }
#endif
#pragma unroll
    for (uint r = 0; r < R; ++r)
        if (r < source.rows) output[r * WIDTH + n] = TO_OUTPUT(sum[r]);
}

// ---- products in the matrix units ----

// The scale and minimum of the eight groups of a block, for the 32 columns of a
// SIMD group. Each lane decodes those of its own column for the others.
typedef float2 GroupScales[8][32];
constant constexpr bool STAGES = DOWN_FROM_MEMORY || DIRECT || STAGED || (MATRIX_FROM <= 8 && !SCALE_FIRST);

// The sums of a SIMD group, by row and column, for the others that share its
// outputs.
typedef float Exchange[8][32];

template <typename Header>
inline void stage_scales(Header header, uint block, threadgroup GroupScales &staged, uint lane) {
    simdgroup_barrier(mem_flags::mem_threadgroup);  // the last block's readers are done
#if SHORT_UNITS
    header.stage(block, staged, lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    return;
#endif
#pragma unroll
    for (uint pair = 0; pair < 4; ++pair) {
        const Scales decoded = header(block * 4 + pair);
        staged[2 * pair][lane] = float2(decoded.scale[0], decoded.minimum[0]);
        staged[2 * pair + 1][lane] = float2(decoded.scale[1], decoded.minimum[1]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint F>
struct Header {
    Bytes<F> matrix;
    uint rows, inputs, row;
    Scales operator()(uint run) const thread { return scales<F>(place<F>(matrix, rows, inputs, row, run), run); }
    void stage(uint block, threadgroup GroupScales &staged, uint lane) const thread {
        uint4 words = 0;
#pragma nounroll
        for (uint group = 0; group < 8; ++group) {
            if ((F & 3) == Q8_0 || group == 0) words = group_header<F>(place<F>(matrix, rows, inputs, row, block * 4 + group / 2), group % 2);
            staged[group][lane] = group_scale<F>(words, group);
        }
    }
};

#if PIECES > 1
// Ends an output of gate and up from the sums of the SIMD groups that share it.
// Even pieces hold gate and odd ones up, each over its part of the inputs.
inline void join_pieces(uint rows, HiddenOut hidden, uint first, uint piece, uint lane, threadgroup Exchange *exchange) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = lane / 4;
    if (row >= rows) return;
    for (uint c = piece * (32 / PIECES) + lane % 4; c < (piece + 1) * (32 / PIECES); c += 4) {
        float gate_sum = 0.0f, up_sum = 0.0f;
#pragma unroll
        for (uint p = 0; p < PIECES; p += 2) {
            gate_sum += exchange[p][row][c];
            up_sum += exchange[p + 1][row][c];
        }
        hidden[row * INNER + first + c] = TO_BITS(Hidden(activation(gate_sum, up_sum)));
    }
}

// As `gate_up_walk`, with gate and up in separate SIMD groups.
template <uint F, uint R>
inline void gate_up_walk_pieces(Bytes<F> gate, Bytes<F> up, GateRows source, HiddenOut hidden,
                                uint first, uint piece, Pairs pairs, uint lane, threadgroup Exchange *exchange) {
    const Bytes<F> matrix = piece % 2 == 0 ? gate : up;
    constexpr uint runs = WIDTH / 64 / (PIECES / 2);
    float sum[R];
    device const bfloat *start[R];
#pragma unroll
    for (uint r = 0; r < R; ++r) {
        sum[r] = 0.0f;
        start[r] = source.at(r);
    }
    const uint begin = piece / 2 * runs, end = begin + runs;
#if SHORT_LANES
    Groups<F> groups{matrix, INNER, WIDTH, first + lane, end * 2};
    product_of_groups<F, R, GateInputs>(groups, begin * 2, end * 2, start, pairs, NoSums(), sum);
#else
    Runs<F> row{matrix, INNER, WIDTH, first + lane, end};
    row.begin(begin);
    for (uint run = begin; run < end; ++run) {
        Codes run_codes;
        Scales run_scales;
        row.take(run, pairs, run_codes, run_scales);
#pragma unroll
        for (uint r = 0; r < R; ++r) {
            GateInputs x;
            x.start = start[r] + run * 64;
            sum[r] += product<F>(run_codes, run_scales, x, float2(0.0f));
        }
    }
#endif
#pragma unroll
    for (uint r = 0; r < R; ++r) exchange[piece][r][lane] = sum[r];
    join_pieces(source.rows, hidden, first, piece, lane, exchange);
}
#endif

#if MATRIX_FROM <= 8
#if !HIDDEN_BF16
#error "The matrix units read 16-bit rows"
#endif
#if STEP != 16 && !(ROW_ONCE && SCALE_FIRST && PIECES > 1)
#error "Products of 32 inputs need ROW_ONCE, SCALE_FIRST and pieces"
#endif
#if NARROW && (DOWN_FROM_MEMORY || !SCALE_FIRST)
#error "NARROW changes the unit of the codes, which these choices take from memory or as integers"
#endif
#if SHORT_UNITS && !(STEP == 32 && ROW_ONCE && SCALE_FIRST && PIECES > 1)
#error "Turns of 32 inputs belong to products of 32 inputs in pieces"
#endif
#if SHARED_TILES && DIRECT
#error "DIRECT reads the shared expert in the order of the file"
#endif

// Where matmul2d(16, 32, 16) keeps its operands on the M5, for lane (x, y):
// left element 4 r + i is input x + i of row y + 8 r, right element 4 j + i is
// input x + i of column y + 8 j, and sum e is row y + 8 (e / 4 % 2) and column
// x + 16 (e / 8) + e % 4. A product of 32 inputs keeps the operands of the second
// 16 after those of the first. The device check compares every one of them.
inline uint2 matrix_place(uint lane) {
    return uint2(((lane >> 3) & 1) * 8 + (lane & 1) * 4, ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
}

// `decltype` keeps the operand's address space, which matmul2d refuses.
template <typename T>
using Operand = remove_addrspace_t<T>;

constant constexpr auto MATRIX = matmul2d_descriptor(16, 32, STEP, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);

#if INT8_CODES
#if SCALE_FIRST
#error "A scaled weight is no int8 code"
#endif
typedef int8_t Weight;
#else
typedef half Weight;
#endif

// The codes of inputs x to x + 3 of a run's four steps of 16 inputs.
struct Steps {
    half4 v[4];
};

template <uint F>
inline Steps steps(Place<F> at, uint x, Pairs pairs) {
    Steps result;
    if (SHARED_TILED<F>) {
#pragma unroll
        for (uint s = 0; s < 4; s += 2) {
            const uint2 both = uint2(load<F, packed_uint2>(at.codes + s / 2 * 1024 + x * 2));
            result.v[s] = signed_codes(both.x);
            result.v[s + 1] = signed_codes(both.y);
        }
        return result;
    }
    if ((F & 3) == Q8_0) {
#pragma unroll
        for (uint s = 0; s < 4; ++s) result.v[s] = signed_codes(q8_word<F>(at.codes + s / 2 * 34 + 2 + s % 2 * 16 + x));
        return result;
    }
#if NIBBLES
    if (TILED<F>) {
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            const uint two = load<F, ushort>(at.codes + s / 2 * 512 + s % 2 * 8 + x / 2);
#if NARROW
            result.v[s] = as_type<half4>((ushort4(two) >> ushort4(0, 4, 8, 12)) & ushort(15));
            continue;
#endif
            result.v[s] = half4(half(two & 15u), half((two >> 4) & 15u), half((two >> 8) & 15u), half(two >> 12));
        }
        return result;
    }
#endif
    const uint a = load<F, uint>(at.codes + x), b = load<F, uint>(at.codes + 16 + x);
    if ((F & 3) == IQ4_XS) {
        iq4_pairs(a, pairs, result.v[0], result.v[1]);
        iq4_pairs(b, pairs, result.v[2], result.v[3]);
    } else {
        result.v[0] = half4(as_type<uchar4>(a & 0x0F0F0F0Fu));
        result.v[1] = half4(as_type<uchar4>(b & 0x0F0F0F0Fu));
        result.v[2] = half4(as_type<uchar4>((a >> 4) & 0x0F0F0F0Fu));
        result.v[3] = half4(as_type<uchar4>((b >> 4) & 0x0F0F0F0Fu));
    }
    return result;
}

// The weights of a run that a lane holds, for its four columns.
template <uint F>
inline void matrix_weights(Bytes<F> matrix, uint rows, uint inputs, uint first, uint run, uint2 at, Pairs pairs,
                           thread half4 (&weights)[4][4], threadgroup const GroupScales *staged = nullptr) {
#pragma unroll
    for (uint j = 0; j < 4; ++j) {
        const Place<F> column = place<F>(matrix, rows, inputs, first + at.y + 8 * j, run);
        const Steps codes = steps<F>(column, at.x, pairs);
#if SCALE_FIRST
#if STAGED
        if (TILED<F>) {
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                const float2 scale = staged[0][run % 4 * 2 + s / 2][at.y + 8 * j];
                weights[s][j] = half4(float4(codes.v[s]) * scale.x - scale.y);
            }
            continue;
        }
#endif
        const Scales scale = scales<F>(column, run);
#if NARROW
        // Eight bits times the eleven of an FP16 scale: exact until the one rounding to FP16.
        if ((F & 3) == Q8_0) {
#pragma unroll
            for (uint s = 0; s < 4; ++s) weights[s][j] = codes.v[s] * half(scale.scale[s / 2]);
            continue;
        }
#endif
#pragma unroll
        for (uint s = 0; s < 4; ++s)
            weights[s][j] = half4(float4(codes.v[s]) * scale.scale[s / 2] - scale.minimum[s / 2]);
#else
#pragma unroll
        for (uint s = 0; s < 4; ++s) weights[s][j] = codes.v[s];
#endif
    }
}

#if SHORT_UNITS
// The codes of inputs x to x + 3 of both steps of 16 inputs of a group.
template <uint F>
inline void group_steps(Place<F> at, uint half_run, uint x, Pairs pairs, thread half4 (&result)[2]) {
    if (SHARED_TILED<F>) {
        const uint2 both = uint2(load<F, packed_uint2>(at.codes + half_run * 1024 + x * 2));
        result[0] = signed_codes(both.x);
        result[1] = signed_codes(both.y);
        return;
    }
    if ((F & 3) == IQ4_XS) {
        iq4_pairs(load<F, uint>(at.codes + half_run * 16 + x), pairs, result[0], result[1]);
        return;
    }
#pragma unroll
    for (uint t = 0; t < 2; ++t) {
        if ((F & 3) == Q8_0) {
            result[t] = signed_codes(q8_word<F>(at.codes + half_run * 34 + 2 + t * 16 + x));
        } else if (TILED<F>) {
            const ushort4 four = ushort4(load<F, ushort>(at.codes + half_run * 512 + t * 8 + x / 2)) >> ushort4(0, 4, 8, 12) & ushort(15);
            result[t] = NARROW ? as_type<half4>(four) : half4(four);
        } else {
            result[t] = half4(as_type<uchar4>(load<F, uint>(at.codes + t * 16 + x) >> (4 * half_run) & 0x0F0F0F0Fu));
        }
    }
}

// As `matrix_weights` for one group of 32 inputs, straight into the operand.
template <uint F, typename Right>
inline void set_group(thread Right &right, Bytes<F> matrix, uint rows, uint inputs, uint first, uint group, uint2 at, Pairs pairs,
                      threadgroup const GroupScales *staged = nullptr) {
#pragma unroll
    for (uint j = 0; j < 4; ++j) {
        const Place<F> column = place<F>(matrix, rows, inputs, first + at.y + 8 * j, group / 2);
        half4 codes[2];
        group_steps<F>(column, group % 2, at.x, pairs, codes);
        const float2 scale = STAGED && TILED<F> ? staged[0][group % 8][at.y + 8 * j] : group_scale<F>(group_header<F>(column, group % 2), group);
#pragma unroll
        for (uint t = 0; t < 2; ++t) {
            const half4 weights = NARROW && (F & 3) == Q8_0 ? codes[t] * half(scale.x) : half4(float4(codes[t]) * scale.x - scale.y);
#pragma unroll
            for (uint i = 0; i < 4; ++i) right[ushort(16 * t + 4 * j + i)] = Weight(weights[i]);
        }
    }
}
#endif

template <typename Right>
inline void set_right(thread Right &right, thread const half4 (&weights)[4], uint t = 0) {
#pragma unroll
    for (uint j = 0; j < 4; ++j)
#pragma unroll
        for (uint i = 0; i < 4; ++i) right[ushort(16 * t + 4 * j + i)] = Weight(weights[j][i]);
}

template <typename Left, typename Source>
inline void set_left(thread Left &left, Source source, uint2 at, uint input) {
    const bfloat4 low = source.four(at.y, input + at.x);
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
        left[ushort(i)] = low[i];
        left[ushort(4 + i)] = bfloat(0.0f);  // a tile has at most eight rows
    }
}

// As `set_left`, for a row that the caller found and a lower half that is zero.
template <typename Left, typename Source, typename Row>
inline void set_left_row(thread Left &left, Source source, Row row, uint input, uint t = 0) {
    const bfloat4 values = source.load(row + input);
#pragma unroll
    for (uint i = 0; i < 4; ++i) left[ushort(8 * t + i)] = values[i];
}

template <typename Left>
inline void clear_lower_rows(thread Left &left) {
#pragma unroll
    for (uint t = 0; t < STEP / 16; ++t)
#pragma unroll
        for (uint i = 4; i < 8; ++i) left[ushort(8 * t + i)] = bfloat(0.0f);
}

// The eight sums of a lane that belong to rows 0 to 7.
inline uint matrix_element(uint index) { return index / 4 * 8 + index % 4; }
inline uint matrix_column(uint2 at, uint index) { return at.x + index / 4 * 16 + index % 4; }

// Adds the sums of one group of 32 inputs, times each column's scale.
template <typename Sums>
inline void add_scaled(thread const Sums &part, threadgroup const GroupScales &staged, uint group, uint2 at, float row_sum,
                       thread float (&total)[8]) {
#pragma unroll
    for (uint index = 0; index < 8; ++index) {
        const float2 scale = staged[group][matrix_column(at, index)];
        total[index] += float(part[ushort(matrix_element(index))]) * scale.x - scale.y * row_sum;
    }
}

template <typename Sums>
inline void clear(thread Sums &sums) {
#pragma unroll
    for (uint e = 0; e < 16; ++e) sums[ushort(e)] = 0.0f;
}

template <uint F>
inline void gate_up_matrix(Bytes<F> gate, Bytes<F> up, GateRows source, HiddenOut hidden,
                           uint first, Pairs pairs, uint lane, threadgroup GroupScales *staged) {
    matmul2d<MATRIX, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<bfloat, Weight, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, Weight, float>();
    auto gate_part = op.template get_destination_cooperative_tensor<Operand<decltype(left)>, Operand<decltype(right)>, float>();
    auto up_part = op.template get_destination_cooperative_tensor<Operand<decltype(left)>, Operand<decltype(right)>, float>();
    const uint2 at = matrix_place(lane);
    float gate_sum[8] = {}, up_sum[8] = {};
    clear(gate_part);
    clear(up_part);
    for (uint run = 0; run < WIDTH / 64; ++run) {
#if !SCALE_FIRST
        if (run % 4 == 0) {
            stage_scales(Header<F>{gate, INNER, WIDTH, first + lane}, run / 4, staged[0], lane);
            stage_scales(Header<F>{up, INNER, WIDTH, first + lane}, run / 4, staged[1], lane);
        }
#endif
        half4 gate_weights[4][4], up_weights[4][4];
        matrix_weights<F>(gate, INNER, WIDTH, first, run, at, pairs, gate_weights);
        matrix_weights<F>(up, INNER, WIDTH, first, run, at, pairs, up_weights);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            set_left(left, source, at, run * 64 + s * 16);
            set_right(right, gate_weights[s]);
            op.run(left, right, gate_part);
            set_right(right, up_weights[s]);
            op.run(left, right, up_part);
#if !SCALE_FIRST
            if (s % 2 == 1) {
                add_scaled(gate_part, staged[0], run % 4 * 2 + s / 2, at, 0.0f, gate_sum);
                add_scaled(up_part, staged[1], run % 4 * 2 + s / 2, at, 0.0f, up_sum);
                clear(gate_part);
                clear(up_part);
            }
#endif
        }
    }
#pragma unroll
    for (uint index = 0; index < 8; ++index) {
#if SCALE_FIRST
        gate_sum[index] = float(gate_part[ushort(matrix_element(index))]);
        up_sum[index] = float(up_part[ushort(matrix_element(index))]);
#endif
        if (at.y < source.rows)
            hidden[at.y * INNER + first + matrix_column(at, index)] = TO_BITS(Hidden(activation(gate_sum[index], up_sum[index])));
    }
}

#if PIECES > 1
#if !SCALE_FIRST
#error "Pieces scale every weight"
#endif
// One SIMD group multiplies gate and another up. With four pieces, each takes
// half of the inputs.
template <uint F>
inline void gate_up_pieces(Bytes<F> gate, Bytes<F> up, GateRows source, HiddenOut hidden,
                           uint first, uint piece, Pairs pairs, uint lane, threadgroup Exchange *exchange) {
    matmul2d<MATRIX, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<bfloat, Weight, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, Weight, float>();
    auto part = op.template get_destination_cooperative_tensor<Operand<decltype(left)>, Operand<decltype(right)>, float>();
    const uint2 at = matrix_place(lane);
    const Bytes<F> matrix = piece % 2 == 0 ? gate : up;
    constexpr uint runs = WIDTH / 64 / (PIECES / 2);
    clear(part);
#if ROW_ONCE
    const auto row = source.at(at.y) + at.x;
    clear_lower_rows(left);
#endif
#if SHORT_UNITS
#pragma nounroll
    for (uint group = piece / 2 * runs * 2, end = group + runs * 2; group < end; ++group) {
        set_group<F>(right, matrix, INNER, WIDTH, first, group, at, pairs);
#pragma unroll
        for (uint t = 0; t < 2; ++t) set_left_row(left, source, row, group * 32 + t * 16, t);
        op.run(left, right, part);
    }
#else
    for (uint run = piece / 2 * runs, end = run + runs; run < end; ++run) {
        half4 weights[4][4];
        matrix_weights<F>(matrix, INNER, WIDTH, first, run, at, pairs, weights);
#pragma unroll
        for (uint s = 0; s < 4; s += STEP / 16) {
#pragma unroll
            for (uint t = 0; t < STEP / 16; ++t) {
#if ROW_ONCE
                set_left_row(left, source, row, run * 64 + (s + t) * 16, t);
#else
                set_left(left, source, at, run * 64 + s * 16);
#endif
                set_right(right, weights[s + t], t);
            }
            op.run(left, right, part);
        }
    }
#endif
#pragma unroll
    for (uint index = 0; index < 8; ++index)
        exchange[piece][at.y][matrix_column(at, index)] = float(part[ushort(matrix_element(index))]);
    join_pieces(source.rows, hidden, first, piece, lane, exchange);
}
#endif

template <uint F>
inline void down_matrix(Bytes<F> down, HiddenRows source, OutputRows output, uint first, Pairs pairs, uint lane,
                        threadgroup const RowSums &sums, threadgroup GroupScales *staged) {
    matmul2d<MATRIX, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<bfloat, Weight, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, Weight, float>();
    auto part = op.template get_destination_cooperative_tensor<Operand<decltype(left)>, Operand<decltype(right)>, float>();
    const uint2 at = matrix_place(lane);
    float sum[8] = {};
    clear(part);
#if ROW_ONCE
    const auto row = source.at(at.y) + at.x;
    clear_lower_rows(left);
#endif
#if SHORT_UNITS
#pragma nounroll
    for (uint group = 0; group < INNER / 32; ++group) {
        if (STAGED && TILED<F> && group % 8 == 0)
            stage_scales(Header<F>{down, WIDTH, INNER, first + lane}, group / 8, staged[0], lane);
        set_group<F>(right, down, WIDTH, INNER, first, group, at, pairs, staged);
#pragma unroll
        for (uint t = 0; t < 2; ++t) set_left_row(left, source, row, group * 32 + t * 16, t);
        op.run(left, right, part);
    }
#else
    for (uint run = 0; run < INNER / 64; ++run) {
        if ((!SCALE_FIRST || STAGED && TILED<F>) && run % 4 == 0)
            stage_scales(Header<F>{down, WIDTH, INNER, first + lane}, run / 4, staged[0], lane);
        half4 weights[4][4];
        matrix_weights<F>(down, WIDTH, INNER, first, run, at, pairs, weights, staged);
#pragma unroll
        for (uint s = 0; s < 4; s += STEP / 16) {
#pragma unroll
            for (uint t = 0; t < STEP / 16; ++t) {
#if ROW_ONCE
                set_left_row(left, source, row, run * 64 + (s + t) * 16, t);
#else
                set_left(left, source, at, run * 64 + s * 16);
#endif
                set_right(right, weights[s + t], t);
            }
            op.run(left, right, part);
#if !SCALE_FIRST
            if (s % 2 == 1) {
                const float2 row_sums = (F & 3) == Q4_K ? sums[min(at.y, source.rows - 1)][run] : float2(0.0f);
                add_scaled(part, staged[0], run % 4 * 2 + s / 2, at, s == 1 ? row_sums.x : row_sums.y, sum);
                clear(part);
            }
#endif
        }
    }
#endif
#pragma unroll
    for (uint index = 0; index < 8; ++index) {
#if SCALE_FIRST
        sum[index] = float(part[ushort(matrix_element(index))]);
#endif
        if (at.y < source.rows) output[at.y * WIDTH + first + matrix_column(at, index)] = TO_OUTPUT(sum[index]);
    }
}
#endif

// ---- codes that the matrix units read from memory ----

#if DOWN_FROM_MEMORY || DIRECT
#if !HIDDEN_BF16
#error "The matrix units read 16-bit rows"
#endif

// The sums that a lane holds of a product of N rows and C columns.
constant constexpr ushort MOST_HELD = 16;
struct Held {
    ushort2 place[MOST_HELD];  // column and row
    float total[MOST_HELD];
};

template <typename Code>
struct CodeBytes {
    typedef Code type;
};
template <>
struct CodeBytes<uint4b_format> {
    typedef uchar type;
};

// Each group of 32 inputs is a product of its codes, times each column's scale.
// `group_bytes` separates two groups of a row and `stride` two rows, in codes.
// Rows past the tile's last belong to other tiles or to the end of a buffer,
// and their sums are dropped. `sums` holds the sums of each row for a minimum.
template <typename Code, uint N, uint C, bool MINIMUM, typename Header>
inline void direct_product(device const uchar *codes, uint group_bytes, int stride, uint inputs, Header header,
                           HIDDEN_SPACE const bfloat *input, uint rows, threadgroup const RowSums *sums,
                           threadgroup GroupScales *staged, uint lane, thread Held &held) {
    using Left = tensor<HIDDEN_SPACE bfloat, extents<int, 32, N>, tensor_inline>;
    using Right = tensor<device Code, extents<int, 32, C>, tensor_inline>;
    matmul2d<matmul2d_descriptor(N, C, 32, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroup> op;
    auto part = op.template get_destination_cooperative_tensor<Left, Right, float>();
#pragma unroll
    for (ushort e = 0; e < MOST_HELD; ++e) {
        held.total[e] = 0.0f;
        // With 16 rows, the device check shows that every element is valid.
        if (N * C == 512 || e < part.get_capacity() && part.is_valid_element(e)) {
            const auto at = part.get_multidimensional_index(e);
            held.place[e] = ushort2(ushort(at[0]), ushort(at[1]));
        } else {
            held.place[e] = ushort2(0, 255);
        }
    }
    device typename CodeBytes<Code>::type *first = (device typename CodeBytes<Code>::type *)const_cast<device uchar *>(codes);
    HIDDEN_SPACE bfloat *left_rows = const_cast<HIDDEN_SPACE bfloat *>(input);
    for (uint group = 0; group < inputs / 32; ++group) {
        if (group % 8 == 0) stage_scales(header, group / 8, staged[0], lane);
        Left left(left_rows + group * 32, extents<int, 32, N>(), array<int, 2>{1, int(inputs)});
        Right right(first + group * group_bytes, extents<int, 32, C>(), array<int, 2>{1, stride});
        op.run(left, right, part);
#pragma unroll
        for (ushort e = 0; e < MOST_HELD; ++e) {
            const float2 scale = staged[0][group % 8][held.place[e].x];
            held.total[e] += float(part[e]) * scale.x;
            if (MINIMUM) {
                const float2 both = sums[0][min(uint(held.place[e].y), rows - 1)][group / 2];
                held.total[e] -= scale.y * (group % 2 == 0 ? both.x : both.y);
            }
        }
    }
}

template <uint N>
inline void down_nibbles(device const uchar *down, HiddenRows source, OutputRows output, uint first, uint lane,
                         threadgroup const RowSums &sums, threadgroup GroupScales *staged) {
    Held held;
    direct_product<uint4b_format, N, 32, true>(down + first / 32 * DOWN_TILE, 512, 32, INNER,
                                               Header<Q4_K>{down, WIDTH, INNER, first + lane}, source.hidden, source.rows,
                                               &sums, staged, lane, held);
#pragma unroll
    for (ushort e = 0; e < MOST_HELD; ++e)
        if (held.place[e].y < source.rows) output[held.place[e].y * WIDTH + first + held.place[e].x] = TO_OUTPUT(held.total[e]);
}
#endif

#if DIRECT
#if CHAINED
#error "A chained pass keeps its hidden rows in threadgroup memory"
#endif
#if PIECES > 2
#error "matmul2d needs 16 columns or more"
#endif
// The shared expert takes every row of a step, so its rows are consecutive.
template <uint N>
inline void shared_gate_up(device const uchar *gate, device const uchar *up, GateRows source, HiddenOut hidden,
                           uint first, uint lane, threadgroup GroupScales *staged) {
    constexpr uint C = 32 / PIECES, row_bytes = WIDTH / 32 * 34;
    Held gate_held, up_held;
    direct_product<int8_t, N, C, false>(gate + first * row_bytes + 2, 34, row_bytes, WIDTH,
                                        Header<Q8_0>{gate, INNER, WIDTH, first + lane % C}, source.at(0), source.rows,
                                        nullptr, staged, lane, gate_held);
    direct_product<int8_t, N, C, false>(up + first * row_bytes + 2, 34, row_bytes, WIDTH,
                                        Header<Q8_0>{up, INNER, WIDTH, first + lane % C}, source.at(0), source.rows,
                                        nullptr, staged, lane, up_held);
#pragma unroll
    for (ushort e = 0; e < MOST_HELD; ++e) {
        const ushort2 at = gate_held.place[e];
        if (at.y < source.rows) hidden[at.y * INNER + first + at.x] = TO_BITS(Hidden(activation(gate_held.total[e], up_held.total[e])));
    }
}

template <uint N>
inline void shared_down(device const uchar *down, HiddenRows source, OutputRows output, uint first, uint lane,
                        threadgroup GroupScales *staged) {
    constexpr uint row_bytes = INNER / 32 * 34;
    Held held;
    direct_product<int8_t, N, 32, false>(down + first * row_bytes + 2, 34, row_bytes, INNER,
                                         Header<Q8_0>{down, WIDTH, INNER, first + lane}, source.hidden, source.rows,
                                         nullptr, staged, lane, held);
#pragma unroll
    for (ushort e = 0; e < MOST_HELD; ++e)
        if (held.place[e].y < source.rows) output[held.place[e].y * WIDTH + first + held.place[e].x] = TO_OUTPUT(held.total[e]);
}
#endif

// ---- kernels ----

static_assert(!ONE_FORM || (MATRIX_FROM > 8 && (NIBBLE_FROM == 0 || NIBBLE_FROM > 8)), "tiles of any size need the form for 8 rows");

// The rows that choose the form of a product in registers.
inline uint form_rows(uint rows) { return ONE_FORM ? 8 : rows; }

template <uint F>
inline void gate_up_tile(Bytes<F> gate, Bytes<F> up, GateRows source, HiddenOut hidden,
                         uint simd_group, Pairs pairs, uint lane, threadgroup GroupScales *staged,
                         threadgroup Exchange *exchange) {
    const uint first = simd_group * (32 / PIECES);
#if PIECES > 1
    const uint piece = simd_group % PIECES, shared_first = simd_group / PIECES * 32;
    threadgroup Exchange *own = exchange + simd_group % SIMDS / PIECES * PIECES;
#endif
#if MATRIX_FROM <= 8
    if (source.rows >= MATRIX_FROM) {
#if PIECES > 1
        gate_up_pieces<F>(gate, up, source, hidden, shared_first, piece, pairs, lane, own);
#else
        gate_up_matrix<F>(gate, up, source, hidden, first, pairs, lane, staged);
#endif
        return;
    }
#endif
#if MATRIX_FROM > 1
    const uint rows = form_rows(source.rows);
#if METHOD == 0
    if (rows == 1) gate_up_rows<F, 1>(gate, up, source, hidden, first, pairs, lane);
    else if (rows == 2) gate_up_rows<F, 2>(gate, up, source, hidden, first, pairs, lane);
    else if (rows <= 4) gate_up_rows<F, 4>(gate, up, source, hidden, first, pairs, lane);
    else gate_up_rows<F, 8>(gate, up, source, hidden, first, pairs, lane);
#elif PIECES > 1
    if (rows == 1) gate_up_walk_pieces<F, 1>(gate, up, source, hidden, shared_first, piece, pairs, lane, own);
    else if (rows == 2) gate_up_walk_pieces<F, 2>(gate, up, source, hidden, shared_first, piece, pairs, lane, own);
    else if (rows <= 4) gate_up_walk_pieces<F, 4>(gate, up, source, hidden, shared_first, piece, pairs, lane, own);
    else gate_up_walk_pieces<F, 8>(gate, up, source, hidden, shared_first, piece, pairs, lane, own);
#else
    if (rows == 1) gate_up_walk<F, 1>(gate, up, source, hidden, first + lane, pairs);
    else if (rows == 2) gate_up_walk<F, 2>(gate, up, source, hidden, first + lane, pairs);
    else if (rows <= 4) gate_up_walk<F, 4>(gate, up, source, hidden, first + lane, pairs);
    else gate_up_walk<F, 8>(gate, up, source, hidden, first + lane, pairs);
#endif
#endif
}

template <uint F>
inline void down_tile(Bytes<F> down, HiddenRows source, OutputRows output, uint first, Pairs pairs, uint lane,
                      threadgroup RowSums &sums, threadgroup GroupScales *staged) {
    const bool matrix = source.rows >= MATRIX_FROM;
    if ((F & 3) == Q4_K && (matrix ? !SCALE_FIRST : METHOD == 1)) hidden_sums(source, sums, lane);
#if MATRIX_FROM <= 8
    if (matrix) {
        down_matrix<F>(down, source, output, first, pairs, lane, sums, staged);
        return;
    }
#endif
#if MATRIX_FROM > 1
    const uint rows = form_rows(source.rows);
#if METHOD == 0
    if (rows == 1) down_rows<F, 1>(down, source, output, first, pairs, lane);
    else if (rows == 2) down_rows<F, 2>(down, source, output, first, pairs, lane);
    else if (rows <= 4) down_rows<F, 4>(down, source, output, first, pairs, lane);
    else down_rows<F, 8>(down, source, output, first, pairs, lane);
#else
    if (rows == 1) down_walk<F, 1>(down, source, output, first + lane, pairs, sums);
    else if (rows == 2) down_walk<F, 2>(down, source, output, first + lane, pairs, sums);
    else if (rows <= 4) down_walk<F, 4>(down, source, output, first + lane, pairs, sums);
    else down_walk<F, 8>(down, source, output, first + lane, pairs, sums);
#endif
#endif
}

#if LOCAL_TABLE
#define TAKE_PAIRS \
    threadgroup half2 local_pairs[256]; \
    for (uint i = simd * 32 + lane; i < 256; i += SIMDS * 32) local_pairs[i] = pairs[i]; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    const Pairs table = local_pairs;
#else
#define TAKE_PAIRS const Pairs table = pairs;
#endif

constant constexpr uint GATE_UP_GROUPS = INNER / 32 * PIECES / SIMDS, DOWN_GROUPS = WIDTH / 32 / SIMDS;

// One threadgroup's part of gate and up of a tile. `rows` holds its hidden rows.
inline void gate_up_part(device const uchar *store, device const uchar *shared, Tile tile, uint part, GateRows source,
                         HiddenOut rows, Pairs table, uint simd, uint lane, threadgroup GroupScales *own,
                         threadgroup Exchange *exchange) {
    const uint simd_group = part * SIMDS + simd;
#if SHARED
    if (tile.shared) {
#if DIRECT
        shared_gate_up<8>(shared, shared + SHARED_GATE_BYTES, source, rows, simd_group * (32 / PIECES), lane, own);
#else
        gate_up_tile<Q8_0>(shared, shared + SHARED_GATE_BYTES, source, rows, simd_group, table, lane, own, exchange);
#endif
        return;
    }
#endif
    device const uchar *expert = store + ulong(tile.slot) * EXPERT_BYTES;
    gate_up_tile<IQ4_XS>(expert, expert + GATE_BYTES, source, rows, simd_group, table, lane, own, exchange);
}

// One threadgroup's part of down.
inline void down_part(device const uchar *store, device const uchar *shared, Tile tile, uint part, HiddenRows source,
                      OutputRows rows, uint simd, uint lane, threadgroup RowSums &sums, threadgroup GroupScales *own) {
    const uint first = (part * SIMDS + simd) * 32;
    const Pairs none = nullptr;  // Q4_K and Q8_0 codes are plain integers
#if SHARED
    if (tile.shared) {
#if DIRECT
        shared_down<8>(shared + 2 * SHARED_GATE_BYTES, source, rows, first, lane, own);
#else
        down_tile<Q8_0>(shared + 2 * SHARED_GATE_BYTES, source, rows, first, none, lane, sums, own);
#endif
        return;
    }
#endif
    device const uchar *expert = store + ulong(tile.slot) * EXPERT_BYTES;
#if NIBBLES
    device const uchar *down = expert + 2 * GATE_BYTES;
    if (tile.rows < NIBBLE_FROM) {
        const uint form = form_rows(tile.rows);
        if (form == 1) down_rows<Q4_K, 1>(down, source, rows, first, none, lane);
        else if (form == 2) down_rows<Q4_K, 2>(down, source, rows, first, none, lane);
#if NIBBLE_FROM > 3
        else if (form <= 4) down_rows<Q4_K, 4>(down, source, rows, first, none, lane);
        else down_rows<Q4_K, 8>(down, source, rows, first, none, lane);
#endif
        return;
    }
#endif
#if DOWN_FROM_MEMORY
    hidden_sums(source, sums, lane);
    down_nibbles<NIBBLE_ROWS>(down, source, rows, first, lane, sums, own);
#else
    down_tile<Q4_K>(expert + 2 * GATE_BYTES, source, rows, first, none, lane, sums, own);
#endif
}

#if !CHAINED
// The grid is GATE_UP_GROUPS threadgroups for each tile. `routes` names each
// route's row of `input`.
kernel void lwie_expert_gate_up(
    device const uchar *store [[buffer(0)]],
    device const uchar *shared [[buffer(1)]],
    device const Tile *tiles [[buffer(2)]],
    device const uint *routes [[buffer(3)]],
    device const bfloat *input [[buffer(4)]],
    device Hidden *hidden [[buffer(5)]],
    constant half2 *pairs [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const Tile tile = tiles[group / GATE_UP_GROUPS];
    TAKE_PAIRS
    threadgroup GroupScales staged[STAGES ? SIMDS * 2 : 1];
    threadgroup Exchange exchange[PIECES > 1 ? SIMDS : 1];
    const GateRows source{input, routes + tile.first_route, tile.rows};
    gate_up_part(store, shared, tile, group % GATE_UP_GROUPS, source, hidden + tile.first_route * INNER, table, simd, lane,
                 staged + (STAGES ? simd * 2 : 0), exchange);
}

// The grid is DOWN_GROUPS threadgroups for each tile.
kernel void lwie_expert_down(
    device const uchar *store [[buffer(0)]],
    device const uchar *shared [[buffer(1)]],
    device const Tile *tiles [[buffer(2)]],
    device const Hidden *hidden [[buffer(3)]],
    OutputRows output [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const Tile tile = tiles[group / DOWN_GROUPS];
    threadgroup RowSums sums[SIMDS];
    threadgroup GroupScales staged[STAGES ? SIMDS : 1];
    const HiddenRows source{hidden + tile.first_route * INNER, tile.rows};
    down_part(store, shared, tile, group % DOWN_GROUPS, source, output + tile.first_route * WIDTH, simd, lane, sums[simd],
              staged + (STAGES ? simd : 0));
}
#else
#if !HIDDEN_BF16 || (!SCALE_FIRST && MATRIX_FROM <= 8)
#error "A chained pass has no memory for these choices"
#endif

// What the parts of a chained pass keep.
struct GateUpMemory {
    Exchange exchange[PIECES > 1 ? SIMDS : 1];
    half2 pairs[LOCAL_TABLE ? 256 : 1];
};
// With CHAINED 1, a product of 16 rows also reads the memory after the hidden rows,
// and its sums are dropped.
struct DownMemory {
#if CHAINED == 1
    Hidden hidden[8 * INNER];
#endif
    GroupScales staged[STAGES ? SIMDS : 1];
    RowSums sums[SIMDS];
};
struct PassMemory {
    GateUpMemory gate_up;
    DownMemory down;
};

constant constexpr uint READY = 1, LEFT = 2, POLLS = 4096;

// Both products of every tile in one dispatch, so down starts beside the last
// threadgroups of gate and up. The idea is Splash's. The grid is GATE_UP_GROUPS
// threadgroups for each tile, and then DOWN_GROUPS for each. `states` starts at
// zero and holds, for each tile, the parts of gate and up that ended and then a
// mark for each part of down. A part of down polls its mark a bounded number of
// times. If it is not READY, the part leaves its work to the threadgroup that
// ends gate and up, which sees LEFT when it sets the mark.
kernel void lwie_expert_pass(
    device const uchar *store [[buffer(0)]],
    device const uchar *shared [[buffer(1)]],
    device const Tile *tiles [[buffer(2)]],
    device const uint *routes [[buffer(3)]],
    device const bfloat *input [[buffer(4)]],
    HiddenOut hidden [[buffer(5)]],
    constant half2 *pairs [[buffer(6)]],
    OutputRows output [[buffer(7)]],
    device atomic_uint *states [[buffer(8)]],
    constant uint &count [[buffer(9)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const bool begins = group < count * GATE_UP_GROUPS;
    const uint index = begins ? group / GATE_UP_GROUPS : (group - count * GATE_UP_GROUPS) / DOWN_GROUPS;
    const Tile tile = tiles[index];
    device atomic_uint *state = states + index * (1 + DOWN_GROUPS);
    const HiddenOut stored = hidden + tile.first_route * INNER;
    const uint thread_index = simd * 32 + lane;
    threadgroup uint marks[DOWN_GROUPS];
    uint part = (group - count * GATE_UP_GROUPS) % DOWN_GROUPS, end = part + 1;
    threadgroup PassMemory memory;
    if (begins) {
#if LOCAL_TABLE
        for (uint i = thread_index; i < 256; i += SIMDS * 32) memory.gate_up.pairs[i] = pairs[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const Pairs table = memory.gate_up.pairs;
#else
        const Pairs table = pairs;
#endif
        const GateRows source{input, routes + tile.first_route, tile.rows};
        gate_up_part(store, shared, tile, group % GATE_UP_GROUPS, source, stored, table, simd, lane, memory.down.staged,
                     memory.gate_up.exchange);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (thread_index == 0) marks[0] = atomic_fetch_add_explicit(state, 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (marks[0] != GATE_UP_GROUPS - 1) return;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (thread_index < DOWN_GROUPS)
            marks[thread_index] = atomic_exchange_explicit(state + 1 + thread_index, READY, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        part = 0;
        end = DOWN_GROUPS;
    } else {
        if (thread_index == 0) {
            uint mark = 0;
            for (uint poll = 0; poll < POLLS && mark != READY; ++poll)
                mark = atomic_load_explicit(state + 1 + part, memory_order_relaxed);
            if (mark != READY) mark = atomic_exchange_explicit(state + 1 + part, LEFT, memory_order_relaxed);
            marks[part] = mark == READY ? LEFT : 0;  // LEFT: this threadgroup computes the part
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (marks[part] != LEFT) return;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
#if CHAINED == 1
    device coherent(device) const vec<HiddenBits, 4> *from = (device coherent(device) const vec<HiddenBits, 4> *)stored;
    for (uint at = thread_index; at < tile.rows * INNER / 4; at += SIMDS * 32)
        ((threadgroup bfloat4 *)memory.down.hidden)[at] = FROM_BITS(from[at]);
    const HiddenRows source{memory.down.hidden, tile.rows};
#else
    const HiddenRows source{stored, tile.rows};
#endif
    for (; part < end; ++part) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (marks[part] != LEFT) continue;
        down_part(store, shared, tile, part, source, output + tile.first_route * WIDTH, simd, lane,
                  memory.down.sums[simd], memory.down.staged + (STAGES ? simd : 0));
    }
}
#endif

constant constexpr uint DOWN_VECTORS = DOWN_TILE / 16;

// Rewrites 32 rows of down from the file's order to that of `nibbles` and
// `tiles`, which can be the same bytes. The threads share the work and `copy`.
template <uint THREADS = 128, typename Stored, typename Out>
inline void convert_down_rows(Stored stored_tile, Out tile, threadgroup uint4 *copy, uint thread_index) {
    constexpr uint block = 144 / 16;
    for (uint at = thread_index; at < DOWN_VECTORS; at += THREADS) copy[at] = uint4(stored_tile[at]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint at = thread_index; at < DOWN_VECTORS; at += THREADS) {
        if (at >= DOWN_CODES / 16) {
            const uint header = at - DOWN_CODES / 16;
            tile[at] = packed_uint4(copy[(header % 32 * 2 + header / 32) * block]);
            continue;
        }
        const uint row = at % 32, input_group = at / 32, stored = (row * 2 + input_group / 8) * block + 1 + input_group % 8 / 2 * 2;
        uint out[4];
#pragma unroll
        for (uint half_run = 0; half_run < 2; ++half_run) {
            uint4 codes = (copy[stored + half_run] >> (4 * (input_group % 2))) & 0x0F0F0F0Fu;
            codes = (codes | (codes >> 4)) & 0x00FF00FFu;
            codes = (codes | (codes >> 8)) & 0x0000FFFFu;
            out[2 * half_run] = codes.x | (codes.y << 16);
            out[2 * half_run + 1] = codes.z | (codes.w << 16);
        }
        tile[at] = packed_uint4(out[0], out[1], out[2], out[3]);
    }
}

// Rewrites 32 rows of gate or up from the file's order to that of `columns` and
// `tiles`, from other bytes: 32 rows exceed the memory of a threadgroup. `from`
// is the first of the rows, and `to` the matrix. The threads share the work.
template <uint THREADS = 128, typename Stored>
inline void convert_gate_up_rows(Stored from, device uchar *to, uint tile, uint thread_index) {
    constexpr uint blocks = WIDTH / 256, codes = INNER * blocks * 128;
    const uint row = thread_index % 32;
    for (uint item = thread_index / 32; item < blocks * 4; item += THREADS / 32) {
        const uint block = item / 4, run = item % 4;
        const Stored stored = from + (row * blocks + block) * (136 / 8);
        device packed_uint2 *out = (device packed_uint2 *)(to + (((tile * blocks + block) * 4 + run) * 32 + row) * 32);
#pragma unroll
        for (uint part = 0; part < 4; ++part) out[part] = stored[1 + run * 4 + part];
        if (run == 0) *(device packed_uint2 *)(to + codes + ((tile * blocks + block) * 32 + row) * 8) = stored[0];
    }
}

// Expert e comes from slot sources[e] of `source` and goes to slot slots[e] of
// `store`, which can be the same bytes, so a read from the SSD can land in the
// expert's slot. The grid is 64 threadgroups of 128 threads an expert, 32 rows each.
kernel void lwie_expert_convert_down(
    device uchar *store [[buffer(0)]],
    device const uint *slots [[buffer(1)]],
    device const uchar *source [[buffer(2)]],
    device const uint *sources [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
    const uint base = 2 * GATE_BYTES + group % 64 * DOWN_TILE;
    threadgroup uint4 copy[DOWN_VECTORS];
    convert_down_rows((device const packed_uint4 *)(source + ulong(sources[group / 64]) * EXPERT_BYTES + base),
                      (device packed_uint4 *)(store + ulong(slots[group / 64]) * EXPERT_BYTES + base), copy, thread_index);
}

// The grid is 32 threadgroups of 128 threads an expert, 32 rows of one matrix each.
kernel void lwie_expert_convert_gate_up(
    device uchar *store [[buffer(0)]],
    device const uint *slots [[buffer(1)]],
    device const uchar *source [[buffer(2)]],
    device const uint *sources [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
    const uint matrix = group % 32 / 16 * GATE_BYTES, tile = group % 16;
    convert_gate_up_rows((device const packed_uint2 *)(source + ulong(sources[group / 32]) * EXPERT_BYTES + matrix + tile * GATE_BYTES / 16),
                         store + ulong(slots[group / 32]) * EXPERT_BYTES + matrix, tile, thread_index);
}

// Reads every byte of each routed expert and computes nothing else: the least
// time a pass can take. The grid is 16 threadgroups of 128 threads for each tile.
kernel void lwie_expert_read(
    device const uchar *store [[buffer(0)]],
    device const Tile *tiles [[buffer(1)]],
    device uint *output [[buffer(2)]],
    uint group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    device const uint4 *expert = (device const uint4 *)(store + ulong(tiles[group / 16].slot) * EXPERT_BYTES);
    uint4 seen = 0;
    for (uint at = (group % 16) * 128 + thread_index; at < EXPERT_BYTES / 16; at += 2048) seen ^= expert[at];
    const uint all = simd_xor(seen.x ^ seen.y ^ seen.z ^ seen.w);
    if (lane == 0) output[group * 4 + simd] = all;
}

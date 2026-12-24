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
//   LAYOUT       0 file, 1 planes, 2 columns, 3 nibbles (src/expert.rs). With
//                nibbles, the matrix units read the codes of down from memory
//   NIBBLE_ROWS  rows of that product, 8 or 16
//   METHOD       0 rows: a SIMD group computes one output at a time, and each
//                  lane keeps its own 64 inputs for all of them
//                1 walk: a lane computes one output over all inputs
//   MATRIX_FROM  tiles of this many rows or more use the matrix units; 9 is never
//   SCALE_FIRST  matrix units: 1 scales every weight before the product, 0
//                scales the sum of 32 products
//   INT8_CODES   matrix units, with SCALE_FIRST 0: 1 passes the codes as int8
//   HOLD         rows method: up to this many rows keep their inputs in registers
//   LOCAL_TABLE  1 copies the code pairs to threadgroup memory
//   HIDDEN_BF16  1 stores hidden rows in BF16, which the matrix units need
//   SHARED       1 also accepts the Q8_0 shared expert, in the file's order
//   SIMDS        SIMD groups in a threadgroup, 32 outputs each
#ifndef LAYOUT
#define LAYOUT 0
#endif
#ifndef NIBBLE_ROWS
#define NIBBLE_ROWS 8
#endif
#ifndef METHOD
#define METHOD 0
#endif
#ifndef MATRIX_FROM
#define MATRIX_FROM 9
#endif
#ifndef SCALE_FIRST
#define SCALE_FIRST 1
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
#ifndef SHARED
#define SHARED 0
#endif
#ifndef SIMDS
#define SIMDS 4
#endif

#if HIDDEN_BF16
typedef bfloat Hidden;
#else
typedef float Hidden;
#endif

#if LOCAL_TABLE
typedef threadgroup const half2 *Pairs;
#else
typedef constant half2 *Pairs;
#endif

constant constexpr uint WIDTH = 2048, INNER = 512;
constant constexpr uint IQ4_XS = 0, Q4_K = 1, Q8_0 = 2;
constant constexpr uint GATE_BYTES = 557056, EXPERT_BYTES = 1703936, SHARED_GATE_BYTES = 1114112;

struct Tile {
    uint slot;         // the expert's place in the store
    uint first_route;  // its rows are consecutive in `routes`, `hidden` and `output`
    uint rows;         // 1 to 8
    uint shared;       // 1 for the shared expert
};

// ---- weights ----

// The 32 bytes of codes of 64 consecutive inputs of a row, and their header.
// Q8_0 has no such run: `codes` is then the first of two blocks of 34 bytes.
struct Place {
    device const uchar *codes;
    device const uchar *header;
};

#if LAYOUT == 3
// The header of a down row in the `nibbles` layout, whose codes are elsewhere.
inline Place nibble_header(device const uchar *matrix, uint row, uint run) {
    return {matrix, matrix + WIDTH * 2 * 128 + ((row / 32 * 2 + run / 4) * 32 + row % 32) * 16};
}
#endif

template <uint F>
inline Place place(device const uchar *matrix, uint rows, uint inputs, uint row, uint run) {
    if (F == Q8_0) {
        device const uchar *codes = matrix + (row * (inputs / 64) + run) * 68;
        return {codes, codes};
    }
    const uint header = F == Q4_K ? 16 : 8, blocks = inputs / 256, block = run / 4;
    const uint index = row * blocks + block;
#if LAYOUT == 0 || LAYOUT == 3
    device const uchar *start = matrix + index * (header + 128);
    return {start + header + (run % 4) * 32, start};
#elif LAYOUT == 1
    return {matrix + index * 128 + (run % 4) * 32, matrix + rows * blocks * 128 + index * header};
#else
    const uint tile = row / 32 * blocks, lane = row % 32;
    return {matrix + ((tile * 4 + run) * 32 + lane) * 32,
            matrix + rows * blocks * 128 + ((tile + block) * 32 + lane) * header};
#endif
}

// The two groups of 32 inputs of a run: a weight is scale * code - minimum.
struct Scales {
    float scale[2];
    float minimum[2];
};

template <uint F>
inline Scales scales(Place at, uint run) {
    Scales result;
    if (F == Q8_0) {
        result.scale[0] = float(as_type<half>(*(device const ushort *)at.header));
        result.scale[1] = float(as_type<half>(*(device const ushort *)(at.header + 34)));
        result.minimum[0] = result.minimum[1] = 0.0f;
        return result;
    }
    const uint first = (run % 4) * 2;
    if (F == IQ4_XS) {
        const uint2 h = uint2(*(device const packed_uint2 *)at.header);
        const float scale = float(as_type<half>(ushort(h.x & 0xFFFFu)));
        for (uint j = 0; j < 2; ++j) {
            const uint group = first + j;
            const uint low = (h.y >> (4 * group)) & 15u, high = (h.x >> (16 + 2 * group)) & 3u;
            result.scale[j] = scale * float(int(low | (high << 4)) - 32);
            result.minimum[j] = 0.0f;
        }
        return result;
    }
    const uint4 h = uint4(*(device const packed_uint4 *)at.header);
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
        result.scale[j] = scale * float(s);
        result.minimum[j] = minimum * float(m);
    }
    return result;
}

inline half4 signed_codes(uint word) { return half4(as_type<char4>(word)); }

inline uint q8_word(device const uchar *codes) {
    device const ushort *half_words = (device const ushort *)codes;
    return uint(half_words[0]) | (uint(half_words[1]) << 16);
}

inline void iq4_pairs(uint word, Pairs pairs, thread half4 &low, thread half4 &high) {
    const half2 a = pairs[word & 255u], b = pairs[(word >> 8) & 255u], c = pairs[(word >> 16) & 255u], d = pairs[word >> 24];
    low = half4(a.x, b.x, c.x, d.x);
    high = half4(a.y, b.y, c.y, d.y);
}

// All 64 codes of a run, in input order. Every code value is exact in FP16.
struct Codes {
    half4 v[16];
};

template <uint F>
inline Codes codes(Place at, Pairs pairs) {
    Codes result;
    if (F == Q8_0) {
#pragma unroll
        for (uint w = 0; w < 16; ++w) result.v[w] = signed_codes(q8_word(at.codes + w / 8 * 34 + 2 + w % 8 * 4));
        return result;
    }
    const uint4 a = uint4(*(device const packed_uint4 *)at.codes);
    const uint4 b = uint4(*(device const packed_uint4 *)(at.codes + 16));
#pragma unroll
    for (uint w = 0; w < 4; ++w) {
        if (F == IQ4_XS) {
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

// ---- products in registers ----

template <typename T>
struct HeldInputs {
    vec<T, 4> v[16];
    float4 at(uint w) const thread { return float4(v[w]); }
};

template <typename T>
struct DeviceInputs {
    device const T *start;
    float4 at(uint w) const thread { return float4(((device const vec<T, 4> *)start)[w]); }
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
    if (F == Q4_K) result -= scales.minimum[0] * sums.x + scales.minimum[1] * sums.y;
    return result;
}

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
};

struct HiddenRows {
    device const Hidden *hidden;
    uint rows;
    device const Hidden *at(uint r) const thread { return hidden + min(r, rows - 1) * INNER; }
};

template <typename T, uint R>
struct Rows {
    HeldInputs<T> held[R <= HOLD ? R : 1];
    DeviceInputs<T> direct[R];
};

template <typename T, uint R, typename Source>
inline void take(Source source, uint run, thread Rows<T, R> &rows) {
#pragma unroll
    for (uint r = 0; r < R; ++r) {
        rows.direct[r].start = source.at(r) + run * 64;
        if (R <= HOLD) {
#pragma unroll
            for (uint w = 0; w < 16; ++w) rows.held[r <= HOLD - 1 ? r : 0].v[w] = ((device const vec<T, 4> *)rows.direct[r].start)[w];
        }
    }
}

template <uint F, uint R, typename T>
inline float row_product(thread const Codes &codes, thread const Scales &scales, thread const Rows<T, R> &rows, uint r, float2 sums) {
    if (R <= HOLD) return product<F>(codes, scales, rows.held[r], sums);
    return product<F>(codes, scales, rows.direct[r], sums);
}

template <uint F, uint R>
inline void gate_up_rows(device const uchar *gate, device const uchar *up, GateRows source, device Hidden *hidden,
                         uint first, Pairs pairs, uint lane) {
    Rows<bfloat, R> rows;
    take<bfloat, R>(source, lane, rows);
    for (uint c = 0; c < 32; ++c) {
        const Place g = place<F>(gate, INNER, WIDTH, first + c, lane), u = place<F>(up, INNER, WIDTH, first + c, lane);
        const Codes gate_codes = codes<F>(g, pairs), up_codes = codes<F>(u, pairs);
        const Scales gate_scales = scales<F>(g, lane), up_scales = scales<F>(u, lane);
#pragma unroll
        for (uint r = 0; r < R; ++r) {
            const float gate_sum = simd_sum(row_product<F, R>(gate_codes, gate_scales, rows, r, float2(0.0f)));
            const float up_sum = simd_sum(row_product<F, R>(up_codes, up_scales, rows, r, float2(0.0f)));
            if (lane == c && r < source.rows) hidden[r * INNER + first + c] = Hidden(activation(gate_sum, up_sum));
        }
    }
}

// 512 inputs are 8 runs, so a SIMD group computes four outputs at a time.
template <uint F, uint R>
inline void down_rows(device const uchar *down, HiddenRows source, device float *output, uint first, Pairs pairs, uint lane) {
    const uint run = lane % 8, quarter = lane / 8;
    Rows<Hidden, R> rows;
    take<Hidden, R>(source, run, rows);
    float2 sums[R];
#pragma unroll
    for (uint r = 0; r < R; ++r) sums[r] = F != Q4_K ? float2(0.0f) : R <= HOLD ? input_sums(rows.held[R <= HOLD ? r : 0]) : input_sums(rows.direct[r]);
    for (uint c = 0; c < 8; ++c) {
        const uint n = first + c * 4 + quarter;
        const Place d = place<F>(down, WIDTH, INNER, n, run);
        const Codes down_codes = codes<F>(d, pairs);
        const Scales down_scales = scales<F>(d, run);
#pragma unroll
        for (uint r = 0; r < R; ++r) {
            float sum = row_product<F, R>(down_codes, down_scales, rows, r, sums[r]);
            sum += simd_shuffle_xor(sum, ushort(1));
            sum += simd_shuffle_xor(sum, ushort(2));
            sum += simd_shuffle_xor(sum, ushort(4));
            if (run == 0 && r < source.rows) output[r * WIDTH + n] = sum;
        }
    }
}

template <uint F, uint R>
inline void gate_up_walk(device const uchar *gate, device const uchar *up, GateRows source, device Hidden *hidden,
                         uint n, Pairs pairs) {
    float gate_sum[R], up_sum[R];
    device const bfloat *start[R];
#pragma unroll
    for (uint r = 0; r < R; ++r) {
        gate_sum[r] = up_sum[r] = 0.0f;
        start[r] = source.at(r);
    }
    for (uint run = 0; run < WIDTH / 64; ++run) {
        const Place g = place<F>(gate, INNER, WIDTH, n, run), u = place<F>(up, INNER, WIDTH, n, run);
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
        if (r < source.rows) hidden[r * INNER + n] = Hidden(activation(gate_sum[r], up_sum[r]));
}

// The sums of each group of 32 hidden values, which every output of Q4_K needs.
typedef float2 RowSums[8][INNER / 64];

inline void hidden_sums(HiddenRows source, threadgroup RowSums &sums, uint lane) {
    for (uint index = lane; index < source.rows * (INNER / 64); index += 32) {
        const uint r = index / (INNER / 64), run = index % (INNER / 64);
        DeviceInputs<Hidden> x;
        x.start = source.at(r) + run * 64;
        sums[r][run] = input_sums(x);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint F, uint R>
inline void down_walk(device const uchar *down, HiddenRows source, device float *output, uint n, Pairs pairs,
                      threadgroup const RowSums &sums) {
    float sum[R];
    device const Hidden *start[R];
#pragma unroll
    for (uint r = 0; r < R; ++r) {
        sum[r] = 0.0f;
        start[r] = source.at(r);
    }
    for (uint run = 0; run < INNER / 64; ++run) {
        const Place d = place<F>(down, WIDTH, INNER, n, run);
        const Codes down_codes = codes<F>(d, pairs);
        const Scales down_scales = scales<F>(d, run);
#pragma unroll
        for (uint r = 0; r < R; ++r) {
            DeviceInputs<Hidden> x;
            x.start = start[r] + run * 64;
            const float2 row_sums = F == Q4_K ? sums[min(r, source.rows - 1)][run] : float2(0.0f);
            sum[r] += product<F>(down_codes, down_scales, x, row_sums);
        }
    }
#pragma unroll
    for (uint r = 0; r < R; ++r)
        if (r < source.rows) output[r * WIDTH + n] = sum[r];
}

// ---- products in the matrix units ----

// The scale and minimum of the eight groups of a block, for the 32 columns of a
// SIMD group. Each lane decodes those of its own column for the others.
typedef float2 GroupScales[8][32];
constant constexpr bool STAGES = LAYOUT == 3 || (MATRIX_FROM <= 8 && !SCALE_FIRST);

template <typename Header>
inline void stage_scales(Header header, uint block, threadgroup GroupScales &staged, uint lane) {
    simdgroup_barrier(mem_flags::mem_threadgroup);  // the last block's readers are done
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
    device const uchar *matrix;
    uint rows, inputs, row;
    Scales operator()(uint run) const thread { return scales<F>(place<F>(matrix, rows, inputs, row, run), run); }
};

#if MATRIX_FROM <= 8
#if !HIDDEN_BF16
#error "The matrix units read 16-bit rows"
#endif

// Where matmul2d(16, 32, 16) keeps its operands on the M5, for lane (x, y):
// left element 4 r + i is input x + i of row y + 8 r, right element 4 j + i is
// input x + i of column y + 8 j, and sum e is row y + 8 (e / 4 % 2) and column
// x + 16 (e / 8) + e % 4. The device check compares every one of them.
inline uint2 matrix_place(uint lane) {
    return uint2(((lane >> 3) & 1) * 8 + (lane & 1) * 4, ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
}

// `decltype` keeps the operand's address space, which matmul2d refuses.
template <typename T>
using Operand = remove_addrspace_t<T>;

constant constexpr auto MATRIX = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);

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
inline Steps steps(Place at, uint x, Pairs pairs) {
    Steps result;
    if (F == Q8_0) {
#pragma unroll
        for (uint s = 0; s < 4; ++s) result.v[s] = signed_codes(q8_word(at.codes + s / 2 * 34 + 2 + s % 2 * 16 + x));
        return result;
    }
    const uint a = *(device const uint *)(at.codes + x), b = *(device const uint *)(at.codes + 16 + x);
    if (F == IQ4_XS) {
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
inline void matrix_weights(device const uchar *matrix, uint rows, uint inputs, uint first, uint run, uint2 at, Pairs pairs,
                           thread half4 (&weights)[4][4]) {
#pragma unroll
    for (uint j = 0; j < 4; ++j) {
        const Place column = place<F>(matrix, rows, inputs, first + at.y + 8 * j, run);
        const Steps codes = steps<F>(column, at.x, pairs);
#if SCALE_FIRST
        const Scales scale = scales<F>(column, run);
#pragma unroll
        for (uint s = 0; s < 4; ++s)
            weights[s][j] = half4(float4(codes.v[s]) * scale.scale[s / 2] - scale.minimum[s / 2]);
#else
#pragma unroll
        for (uint s = 0; s < 4; ++s) weights[s][j] = codes.v[s];
#endif
    }
}

template <typename Right>
inline void set_right(thread Right &right, thread const half4 (&weights)[4]) {
#pragma unroll
    for (uint j = 0; j < 4; ++j)
#pragma unroll
        for (uint i = 0; i < 4; ++i) right[ushort(4 * j + i)] = Weight(weights[j][i]);
}

template <typename Left, typename Source>
inline void set_left(thread Left &left, Source source, uint2 at, uint input) {
    const bfloat4 low = ((device const bfloat4 *)(source.at(at.y) + input + at.x))[0];
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
        left[ushort(i)] = low[i];
        left[ushort(4 + i)] = bfloat(0.0f);  // a tile has at most eight rows
    }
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
inline void gate_up_matrix(device const uchar *gate, device const uchar *up, GateRows source, device Hidden *hidden,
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
            hidden[at.y * INNER + first + matrix_column(at, index)] = Hidden(activation(gate_sum[index], up_sum[index]));
    }
}

template <uint F>
inline void down_matrix(device const uchar *down, HiddenRows source, device float *output, uint first, Pairs pairs, uint lane,
                        threadgroup const RowSums &sums, threadgroup GroupScales *staged) {
    matmul2d<MATRIX, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<bfloat, Weight, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, Weight, float>();
    auto part = op.template get_destination_cooperative_tensor<Operand<decltype(left)>, Operand<decltype(right)>, float>();
    const uint2 at = matrix_place(lane);
    float sum[8] = {};
    clear(part);
    for (uint run = 0; run < INNER / 64; ++run) {
#if !SCALE_FIRST
        if (run % 4 == 0) stage_scales(Header<F>{down, WIDTH, INNER, first + lane}, run / 4, staged[0], lane);
#endif
        half4 weights[4][4];
        matrix_weights<F>(down, WIDTH, INNER, first, run, at, pairs, weights);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            set_left(left, source, at, run * 64 + s * 16);
            set_right(right, weights[s]);
            op.run(left, right, part);
#if !SCALE_FIRST
            if (s % 2 == 1) {
                const float2 row_sums = F == Q4_K ? sums[min(at.y, source.rows - 1)][run] : float2(0.0f);
                add_scaled(part, staged[0], run % 4 * 2 + s / 2, at, s == 1 ? row_sums.x : row_sums.y, sum);
                clear(part);
            }
#endif
        }
    }
#pragma unroll
    for (uint index = 0; index < 8; ++index) {
#if SCALE_FIRST
        sum[index] = float(part[ushort(matrix_element(index))]);
#endif
        if (at.y < source.rows) output[at.y * WIDTH + first + matrix_column(at, index)] = sum[index];
    }
}
#endif

// ---- 4-bit weights in the matrix units ----

#if LAYOUT == 3
#if !HIDDEN_BF16
#error "The matrix units read 16-bit rows"
#endif

constant constexpr auto NIBBLES = matmul2d_descriptor(NIBBLE_ROWS, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);

// Rows past the tile's last belong to other tiles or to the end of `hidden`,
// which holds 15 rows more than its routes. Their sums are dropped.
inline void down_nibbles(device const uchar *down, HiddenRows source, device float *output, uint first, uint lane,
                         threadgroup const RowSums &sums, threadgroup GroupScales *staged) {
    using Left = tensor<device bfloat, extents<int, 32, NIBBLE_ROWS>, tensor_inline>;
    using Right = tensor<device uint4b_format, extents<int, 32, 32>, tensor_inline>;
    matmul2d<NIBBLES, execution_simdgroup> op;
    auto part = op.template get_destination_cooperative_tensor<Left, Right, float>();
    constexpr ushort held = NIBBLE_ROWS;  // 32 columns of the rows, over 32 lanes
    ushort2 place[held];
    float total[held];
#pragma unroll
    for (ushort e = 0; e < held; ++e) {
        const auto at = part.get_multidimensional_index(e);
        place[e] = ushort2(ushort(at[0]), ushort(at[1]));
        total[e] = 0.0f;
    }
    device uchar *codes = const_cast<device uchar *>(down) + first / 32 * 16 * 512;
    device bfloat *rows = const_cast<device bfloat *>(source.hidden);
    for (uint group = 0; group < INNER / 32; ++group) {
        if (group % 8 == 0) {
            stage_scales([&](uint run) { return scales<Q4_K>(nibble_header(down, first + lane, run), run); }, group / 8,
                         staged[0], lane);
        }
        Left left(rows + group * 32, extents<int, 32, NIBBLE_ROWS>(), array<int, 2>{1, int(INNER)});
        Right right(codes + group * 512, extents<int, 32, 32>(), array<int, 2>{1, 32});
        op.run(left, right, part);
#pragma unroll
        for (ushort e = 0; e < held; ++e) {
            const float2 scale = staged[0][group % 8][place[e].x], both = sums[min(uint(place[e].y), source.rows - 1)][group / 2];
            total[e] += float(part[e]) * scale.x - scale.y * (group % 2 == 0 ? both.x : both.y);
        }
    }
#pragma unroll
    for (ushort e = 0; e < held; ++e)
        if (place[e].y < source.rows) output[place[e].y * WIDTH + first + place[e].x] = total[e];
}
#endif

// ---- kernels ----

template <uint F>
inline void gate_up_tile(device const uchar *gate, device const uchar *up, GateRows source, device Hidden *hidden,
                         uint first, Pairs pairs, uint lane, threadgroup GroupScales *staged) {
#if MATRIX_FROM <= 8
    if (source.rows >= MATRIX_FROM) {
        gate_up_matrix<F>(gate, up, source, hidden, first, pairs, lane, staged);
        return;
    }
#endif
#if MATRIX_FROM > 1
#if METHOD == 0
    if (source.rows == 1) gate_up_rows<F, 1>(gate, up, source, hidden, first, pairs, lane);
    else if (source.rows == 2) gate_up_rows<F, 2>(gate, up, source, hidden, first, pairs, lane);
    else if (source.rows <= 4) gate_up_rows<F, 4>(gate, up, source, hidden, first, pairs, lane);
    else gate_up_rows<F, 8>(gate, up, source, hidden, first, pairs, lane);
#else
    if (source.rows == 1) gate_up_walk<F, 1>(gate, up, source, hidden, first + lane, pairs);
    else if (source.rows == 2) gate_up_walk<F, 2>(gate, up, source, hidden, first + lane, pairs);
    else if (source.rows <= 4) gate_up_walk<F, 4>(gate, up, source, hidden, first + lane, pairs);
    else gate_up_walk<F, 8>(gate, up, source, hidden, first + lane, pairs);
#endif
#endif
}

template <uint F>
inline void down_tile(device const uchar *down, HiddenRows source, device float *output, uint first, Pairs pairs, uint lane,
                      threadgroup RowSums &sums, threadgroup GroupScales *staged) {
    const bool matrix = source.rows >= MATRIX_FROM;
    if (F == Q4_K && (matrix ? !SCALE_FIRST : METHOD == 1)) hidden_sums(source, sums, lane);
#if MATRIX_FROM <= 8
    if (matrix) {
        down_matrix<F>(down, source, output, first, pairs, lane, sums, staged);
        return;
    }
#endif
#if MATRIX_FROM > 1
#if METHOD == 0
    if (source.rows == 1) down_rows<F, 1>(down, source, output, first, pairs, lane);
    else if (source.rows == 2) down_rows<F, 2>(down, source, output, first, pairs, lane);
    else if (source.rows <= 4) down_rows<F, 4>(down, source, output, first, pairs, lane);
    else down_rows<F, 8>(down, source, output, first, pairs, lane);
#else
    if (source.rows == 1) down_walk<F, 1>(down, source, output, first + lane, pairs, sums);
    else if (source.rows == 2) down_walk<F, 2>(down, source, output, first + lane, pairs, sums);
    else if (source.rows <= 4) down_walk<F, 4>(down, source, output, first + lane, pairs, sums);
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

// The grid is 512 / 32 / SIMDS threadgroups for each tile. `routes` names each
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
    constexpr uint each = INNER / 32 / SIMDS;
    const Tile tile = tiles[group / each];
    const uint first = (group % each * SIMDS + simd) * 32;
    TAKE_PAIRS
    threadgroup GroupScales staged[STAGES ? SIMDS * 2 : 1];
    threadgroup GroupScales *own = staged + (STAGES ? simd * 2 : 0);
    const GateRows source{input, routes + tile.first_route, tile.rows};
    device Hidden *rows = hidden + tile.first_route * INNER;
#if SHARED
    if (tile.shared) {
        gate_up_tile<Q8_0>(shared, shared + SHARED_GATE_BYTES, source, rows, first, table, lane, own);
        return;
    }
#endif
    device const uchar *expert = store + ulong(tile.slot) * EXPERT_BYTES;
    gate_up_tile<IQ4_XS>(expert, expert + GATE_BYTES, source, rows, first, table, lane, own);
}

// The grid is 2,048 / 32 / SIMDS threadgroups for each tile.
kernel void lwie_expert_down(
    device const uchar *store [[buffer(0)]],
    device const uchar *shared [[buffer(1)]],
    device const Tile *tiles [[buffer(2)]],
    device const Hidden *hidden [[buffer(3)]],
    device float *output [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint each = WIDTH / 32 / SIMDS;
    const Tile tile = tiles[group / each];
    const uint first = (group % each * SIMDS + simd) * 32;
    threadgroup RowSums sums[SIMDS];
    threadgroup GroupScales staged[STAGES ? SIMDS : 1];
    threadgroup GroupScales *own = staged + (STAGES ? simd : 0);
    const HiddenRows source{hidden + tile.first_route * INNER, tile.rows};
    device float *rows = output + tile.first_route * WIDTH;
    const Pairs none = nullptr;  // Q4_K and Q8_0 codes are plain integers
#if SHARED
    if (tile.shared) {
        down_tile<Q8_0>(shared + 2 * SHARED_GATE_BYTES, source, rows, first, none, lane, sums[simd], own);
        return;
    }
#endif
    device const uchar *expert = store + ulong(tile.slot) * EXPERT_BYTES;
#if LAYOUT == 3
    hidden_sums(source, sums[simd], lane);
    down_nibbles(expert + 2 * GATE_BYTES, source, rows, first, lane, sums[simd], own);
#else
    down_tile<Q4_K>(expert + 2 * GATE_BYTES, source, rows, first, none, lane, sums[simd], own);
#endif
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

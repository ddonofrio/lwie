#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Q8_0 projections of several positions in the matrix units of the M5:
// Y = W X, in the weight layouts of spec_q8.metal. One read of the weights
// serves up to 32 positions, so 8 cost about what 4 do.
//
// Unlike those kernels, these round. The units take positions in BF16 or FP16
// and weights in FP16 (code times scale, rounded once), and add in FP32. The
// results stay near those of the single-position kernel and differ in their bits.
//
// A threadgroup computes 32 outputs. LANES position groups share it, each with
// POSITIONS positions, and in each group PARTS SIMD groups split the inputs:
// part p takes every PARTS-th block of 32 inputs. The parts then add their sums
// in threadgroup memory.
//
// HOLD says how the units get the positions:
//   2: lanes round FP32 values to BF16, in registers
//   3: lanes round FP32 values to FP16, in registers. A value past 65,504
//      becomes 65,504 and not infinity
//   4: the units read stored BF16 values from memory (lwie_matrix_round writes
//      them). They read whole tiles of 8 or 16 positions, so that memory must exist
//   7: as 4 with FP16 values, which lwie_matrix_round_half writes with the same cut
//   5: free. The units take FP32 values and place them in another way (SPEC-03)
//   6: SIMD-group matrices of 8 by 8 in place of the units, as llama.cpp
//      multiplies: FP32 values and FP16 weights
struct LwieMatrixParams { uint rows; uint blocks; uint x_stride; uint y_stride; };

constant constexpr uint OUTPUTS = 32, STEP = 16, HELD = 16;

// Where matmul2d(16, 32, 16) keeps its operands, for the place (x, y) of a lane:
// left element 4 t + i is input x + i of position y + 8 t, right element 4 j + i
// is input x + i of output y + 8 j, and sum e is position y + 8 (e / 4 % 2) and
// output x + 16 (e / 8) + e % 4. A tile of 8 positions leaves the sums with
// e / 4 % 2 = 1 unused. lwie_matrix_probe checks these places before any use.
inline uint2 lwie_matrix_place(uint lane) {
    return uint2(((lane >> 3) & 1) * 8 + (lane & 1) * 4, ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
}

// ---- weights ----

// One output's blocks: block b has its codes at codes + b * code_step and its
// scale at scale + b * scale_step.
struct LwieMatrixLine {
    device const uchar *codes;
    device const uchar *low;
    device const uchar *scale;
};

// Four weights, inputs 4 w to 4 w + 3 of a block, from their codes plus 128.
// 0x6400 is 1024 in FP16, whose last mantissa bit is worth 1, so a code becomes
// 1024 + code without an integer conversion, and the product is exact in FP32.
inline half4 lwie_matrix_weights(uint codes, float scale) {
    const uint2 pairs = (uint2(codes, codes >> 8) & 0x00FF00FFu) | 0x64006400u;
    return half4(fma(float4(as_type<half4>(pairs).xzyw), float4(scale), float4(-1152.0f * scale)));
}

inline float lwie_matrix_half(device const uchar *from) {
    return float(as_type<half>(*(device const ushort *)from));
}

// Q8_0 row blocks of 34 bytes, as GGUF stores them.
struct LwieMatrixRowBlocks {
    device const uchar *w;
    LwieMatrixLine line(uint, uint output, constant LwieMatrixParams &p) const {
        device const uchar *row = w + ulong(output) * p.blocks * 34;
        return {row + 2, row, row};
    }
    static float scale(LwieMatrixLine at, uint b) { return lwie_matrix_half(at.scale + b * 34); }
    static uint codes(LwieMatrixLine at, uint b, uint word) {
        device const ushort *q = (device const ushort *)(at.codes + b * 34 + word * 4);
        return (uint(q[0]) | (uint(q[1]) << 16)) ^ 0x80808080u;
    }
};

// Signed-value plane then scale plane, four rows to a tile.
struct LwieMatrixDown {
    device const uchar *w;
    LwieMatrixLine line(uint, uint output, constant LwieMatrixParams &p) const {
        const ulong first = ulong(output >> 2) * p.blocks * 4 + (output & 3);
        return {w + first * 32, w, w + ulong(p.rows) * p.blocks * 32 + first * 2};
    }
    static float scale(LwieMatrixLine at, uint b) { return lwie_matrix_half(at.scale + b * 8); }
    static uint codes(LwieMatrixLine at, uint b, uint word) {
        return *(device const uint *)(at.codes + b * 128 + word * 4) ^ 0x80808080u;
    }
};

// split-ffn gate and up planes, row after row.
struct LwieMatrixGateUp {
    device const uchar *gate;
    device const uchar *up;
    LwieMatrixLine line(uint plane, uint output, constant LwieMatrixParams &p) const {
        device const uchar *w = plane ? up : gate;
        const ulong first = ulong(output) * p.blocks;
        return {w + first * 32, w, w + ulong(p.rows) * p.blocks * 32 + first * 2};
    }
    static float scale(LwieMatrixLine at, uint b) { return lwie_matrix_half(at.scale + b * 2); }
    static uint codes(LwieMatrixLine at, uint b, uint word) {
        return *(device const uint *)(at.codes + b * 32 + word * 4) ^ 0x80808080u;
    }
};

// vocab-prune planes: 18-byte high blocks (scale, high nibbles), 16-byte low.
struct LwieMatrixVocab {
    device const uchar *high;
    device const uchar *low;
    LwieMatrixLine line(uint, uint output, constant LwieMatrixParams &p) const {
        const ulong first = ulong(output) * p.blocks;
        return {high + first * 18 + 2, low + first * 16, high + first * 18};
    }
    static float scale(LwieMatrixLine at, uint b) { return lwie_matrix_half(at.scale + b * 18); }
    // Byte i of a plane holds inputs 2 i (low nibble) and 2 i + 1. The high
    // nibbles already carry the 128.
    static uint codes(LwieMatrixLine at, uint b, uint word) {
        const uint high = *(device const ushort *)(at.codes + b * 18 + word * 2);
        const uint low = *(device const ushort *)(at.low + b * 16 + word * 2);
        const uint h = (high | (high << 8)) & 0x00FF00FFu, l = (low | (low << 8)) & 0x00FF00FFu;
        return ((h & 0x000F000Fu) << 4) | ((h & 0x00F000F0u) << 8) | (l & 0x000F000Fu) | ((l & 0x00F000F0u) << 4);
    }
};

// ---- products ----

template<uint HOLD> struct LwieMatrixValue { typedef bfloat type; };
template<> struct LwieMatrixValue<3> { typedef half type; };
template<> struct LwieMatrixValue<5> { typedef float type; };
template<> struct LwieMatrixValue<7> { typedef half type; };

constant constexpr auto LWIE_MATRIX_TILE_8 =
    matmul2d_descriptor(8, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
constant constexpr auto LWIE_MATRIX_TILE_16 =
    matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);

// The sums of a SIMD group over its share of the blocks, written to
// partial[plane][position][output]. PLANES is 2 for gate and up.
template<uint POSITIONS, uint PLANES, uint PARTS, uint HOLD, typename L>
inline void lwie_matrix_held(L layout, device const float *x, threadgroup float *partial,
    constant LwieMatrixParams &p, uint first, uint part, uint lane) {
    typedef typename LwieMatrixValue<HOLD>::type Value;
    const uint2 at = lwie_matrix_place(lane);
    matmul2d<LWIE_MATRIX_TILE_16, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<Value, half, float>();
    auto right = op.template get_right_input_cooperative_tensor<Value, half, float>();
    auto sums = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(left)>, remove_addrspace_t<decltype(right)>, float>();
    auto more = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(left)>, remove_addrspace_t<decltype(right)>, float>();
    #pragma unroll
    for (uint e = 0; e < HELD; ++e) { sums[ushort(e)] = 0.0f; more[ushort(e)] = 0.0f; }

    LwieMatrixLine lines[PLANES][4];
    #pragma unroll
    for (uint v = 0; v < PLANES; ++v)
        #pragma unroll
        for (uint j = 0; j < 4; ++j) lines[v][j] = layout.line(v, first + at.y + 8 * j, p);
    for (uint b = part; b < p.blocks; b += PARTS) {
        half4 weights[2][PLANES][4];
        #pragma unroll
        for (uint v = 0; v < PLANES; ++v)
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const float scale = L::scale(lines[v][j], b);
                #pragma unroll
                for (uint s = 0; s < 2; ++s)
                    weights[s][v][j] = lwie_matrix_weights(L::codes(lines[v][j], b, s * 4 + at.x / 4), scale);
            }
        #pragma unroll
        for (uint s = 0; s < 2; ++s) {
            #pragma unroll
            for (uint t = 0; t < 2; ++t) {
                const uint position = at.y + 8 * t;
                float4 values = float4(0.0f);
                if (position < POSITIONS)
                    values = *(device const float4 *)(x + ulong(position) * p.x_stride + b * 32 + s * STEP + at.x);
                if (HOLD == 3) values = clamp(values, float4(-65504.0f), float4(65504.0f));
                #pragma unroll
                for (uint i = 0; i < 4; ++i) left[ushort(4 * t + i)] = Value(values[i]);
            }
            #pragma unroll
            for (uint v = 0; v < PLANES; ++v) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j)
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) right[ushort(4 * j + i)] = weights[s][v][j][i];
                if (v == 0) op.run(left, right, sums);
                else op.run(left, right, more);
            }
        }
    }
    #pragma unroll
    for (uint e = 0; e < HELD; ++e) {
        const uint position = at.y + e / 4 % 2 * 8, output = at.x + e / 8 * 16 + e % 4;
        if (position >= POSITIONS) continue;
        partial[position * OUTPUTS + output] = sums[ushort(e)];
        if (PLANES == 2) partial[(POSITIONS + position) * OUTPUTS + output] = more[ushort(e)];
    }
}

// The same over positions stored in BF16 or FP16, which the units read by themselves.
template<uint POSITIONS, uint PLANES, uint PARTS, uint HOLD, typename L>
inline void lwie_matrix_stored(L layout, device const ushort *x, threadgroup float *partial,
    constant LwieMatrixParams &p, uint first, uint part, uint lane) {
    constexpr uint TILE = POSITIONS <= 8 ? 8 : 16;
    typedef typename LwieMatrixValue<HOLD>::type Value;
    typedef tensor<device Value, extents<int, 16, TILE>, tensor_inline> Left;
    const uint2 at = lwie_matrix_place(lane);
    matmul2d<TILE == 8 ? LWIE_MATRIX_TILE_8 : LWIE_MATRIX_TILE_16, execution_simdgroup> op;
    auto right = op.template get_right_input_cooperative_tensor<Value, half, float>();
    auto sums = op.template get_destination_cooperative_tensor<Left, remove_addrspace_t<decltype(right)>, float>();
    auto more = op.template get_destination_cooperative_tensor<Left, remove_addrspace_t<decltype(right)>, float>();
    #pragma unroll
    for (uint e = 0; e < HELD; ++e) { sums[ushort(e)] = 0.0f; more[ushort(e)] = 0.0f; }

    device Value *values = (device Value *)const_cast<device ushort *>(x);
    LwieMatrixLine lines[PLANES][4];
    #pragma unroll
    for (uint v = 0; v < PLANES; ++v)
        #pragma unroll
        for (uint j = 0; j < 4; ++j) lines[v][j] = layout.line(v, first + at.y + 8 * j, p);
    for (uint b = part; b < p.blocks; b += PARTS) {
        half4 weights[2][PLANES][4];
        #pragma unroll
        for (uint v = 0; v < PLANES; ++v)
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const float scale = L::scale(lines[v][j], b);
                #pragma unroll
                for (uint s = 0; s < 2; ++s)
                    weights[s][v][j] = lwie_matrix_weights(L::codes(lines[v][j], b, s * 4 + at.x / 4), scale);
            }
        #pragma unroll
        for (uint s = 0; s < 2; ++s) {
            Left left(values + b * 32 + s * STEP, extents<int, 16, TILE>(), array<int, 2>{1, int(p.x_stride)});
            #pragma unroll
            for (uint v = 0; v < PLANES; ++v) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j)
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) right[ushort(4 * j + i)] = weights[s][v][j][i];
                if (v == 0) op.run(left, right, sums);
                else op.run(left, right, more);
            }
        }
    }
    #pragma unroll
    for (uint e = 0; e < HELD; ++e) {
        const uint position = at.y + e / 4 % 2 * 8, output = at.x + e / 8 * 16 + e % 4;
        if (position >= POSITIONS) continue;
        partial[position * OUTPUTS + output] = sums[ushort(e)];
        if (PLANES == 2) partial[(POSITIONS + position) * OUTPUTS + output] = more[ushort(e)];
    }
}

// The same with SIMD-group matrices. `held` keeps 32 inputs of 32 outputs.
template<uint POSITIONS, uint PLANES, uint PARTS, typename L>
inline void lwie_matrix_simd(L layout, device const float *x, threadgroup float *partial, threadgroup half *held,
    constant LwieMatrixParams &p, uint first, uint part, uint lane) {
    constexpr uint ROWS = POSITIONS / 8;
    simdgroup_float8x8 sums[PLANES][ROWS][4];
    #pragma unroll
    for (uint v = 0; v < PLANES; ++v)
        #pragma unroll
        for (uint t = 0; t < ROWS; ++t)
            #pragma unroll
            for (uint j = 0; j < 4; ++j) sums[v][t][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    // A lane decodes one output.
    LwieMatrixLine lines[PLANES];
    #pragma unroll
    for (uint v = 0; v < PLANES; ++v) lines[v] = layout.line(v, first + lane, p);
    for (uint b = part; b < p.blocks; b += PARTS) {
        simdgroup_float8x8 left[ROWS][4];
        #pragma unroll
        for (uint t = 0; t < ROWS; ++t)
            #pragma unroll
            for (uint k = 0; k < 4; ++k)
                simdgroup_load(left[t][k], x + ulong(t * 8) * p.x_stride + b * 32 + k * 8, ulong(p.x_stride));
        #pragma unroll
        for (uint v = 0; v < PLANES; ++v) {
            const float scale = L::scale(lines[v], b);
            #pragma unroll
            for (uint word = 0; word < 8; ++word)
                *(threadgroup half4 *)(held + lane * 32 + word * 4) = lwie_matrix_weights(L::codes(lines[v], b, word), scale);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint j = 0; j < 4; ++j)
                #pragma unroll
                for (uint k = 0; k < 4; ++k) {
                    simdgroup_half8x8 right;
                    simdgroup_load(right, held + j * 8 * 32 + k * 8, 32, ulong2(0), true);
                    #pragma unroll
                    for (uint t = 0; t < ROWS; ++t)
                        simdgroup_multiply_accumulate(sums[v][t][j], left[t][k], right, sums[v][t][j]);
                }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #pragma unroll
    for (uint v = 0; v < PLANES; ++v)
        #pragma unroll
        for (uint t = 0; t < ROWS; ++t)
            #pragma unroll
            for (uint j = 0; j < 4; ++j)
                simdgroup_store(sums[v][t][j], partial + (v * POSITIONS + t * 8) * OUTPUTS + j * 8, ulong(OUTPUTS));
}

// One output of one position, from every part.
template<uint PARTS, uint SHARE>
inline float lwie_matrix_total(threadgroup const float *partial, uint at) {
    float total = 0.0f;
    #pragma unroll
    for (uint part = 0; part < PARTS; ++part) total += partial[part * SHARE + at];
    return total;
}

// SIMD group sg is part sg % PARTS of position group sg / PARTS.
#define LWIE_MATRIX_KERNEL(NAME, POSITIONS, PLANES, PARTS, LANES, ARGS, B, HELD_WEIGHTS, RUN, RESULT) \
kernel void NAME(ARGS, constant LwieMatrixParams &p [[buffer(B)]], uint group [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    constexpr uint SHARE = PLANES * POSITIONS * OUTPUTS; \
    threadgroup float shared_sums[LANES * PARTS * SHARE]; \
    const uint first = group * OUTPUTS, part = sg % PARTS, own = sg / PARTS * POSITIONS; \
    HELD_WEIGHTS(LANES * PARTS) \
    threadgroup float *sums = shared_sums + sg / PARTS * PARTS * SHARE; \
    RUN; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint i = part * 32 + lane; i < POSITIONS * OUTPUTS; i += PARTS * 32) { \
        const float total = lwie_matrix_total<PARTS, SHARE>(sums, i); \
        y[ulong(own + i / OUTPUTS) * p.y_stride + first + i % OUTPUTS] = RESULT; \
    } \
}

#define LWIE_MATRIX_ONE(X) device const uchar *w [[buffer(0)]], device const X *x [[buffer(1)]], device float *y [[buffer(2)]]
#define LWIE_MATRIX_TWO(X) device const uchar *a [[buffer(0)]], device const uchar *c [[buffer(1)]], \
    device const X *x [[buffer(2)]], device float *y [[buffer(3)]]
#define LWIE_MATRIX_HELD(LAYOUT, POSITIONS, PLANES, PARTS, HOLD) \
    lwie_matrix_held<POSITIONS, PLANES, PARTS, HOLD>(LAYOUT, x + ulong(own) * p.x_stride, sums + part * SHARE, p, first, part, lane)
#define LWIE_MATRIX_STORED(LAYOUT, POSITIONS, PLANES, PARTS, HOLD) \
    lwie_matrix_stored<POSITIONS, PLANES, PARTS, HOLD>(LAYOUT, x + ulong(own) * p.x_stride, sums + part * SHARE, p, first, part, lane)

#define LWIE_MATRIX_SIMD(LAYOUT, POSITIONS, PLANES, PARTS, HOLD) \
    lwie_matrix_simd<POSITIONS, PLANES, PARTS>(LAYOUT, x + ulong(own) * p.x_stride, sums + part * SHARE, held_weights + sg * 1024, \
        p, first, part, lane)
// Threadgroup memory of a form beside the sums.
#define LWIE_MATRIX_BESIDE_HELD(GROUPS)
#define LWIE_MATRIX_BESIDE_STORED(GROUPS)
#define LWIE_MATRIX_BESIDE_SIMD(GROUPS) threadgroup half held_weights[(GROUPS) * 1024];

// SiLU(gate) * up.
inline float lwie_matrix_activate(float gate, float up) {
    const float t = exp(-abs(gate));
    return (gate >= 0.0f ? gate : gate * t) / (1.0f + t) * up;
}

// The host appends one line for each kernel: name, positions of a SIMD group,
// parts, position groups, X (float or ushort), HELD, STORED or SIMD, HOLD.
#define LWIE_MATRIX_ROWS_KERNEL(NAME, N, PARTS, LANES, X, FORM, HOLD) \
    LWIE_MATRIX_KERNEL(NAME, N, 1, PARTS, LANES, LWIE_MATRIX_ONE(X), 3, LWIE_MATRIX_BESIDE_##FORM, \
        LWIE_MATRIX_##FORM(LwieMatrixRowBlocks{w}, N, 1, PARTS, HOLD), total)
#define LWIE_MATRIX_DOWN_KERNEL(NAME, N, PARTS, LANES, X, FORM, HOLD) \
    LWIE_MATRIX_KERNEL(NAME, N, 1, PARTS, LANES, LWIE_MATRIX_ONE(X), 3, LWIE_MATRIX_BESIDE_##FORM, \
        LWIE_MATRIX_##FORM(LwieMatrixDown{w}, N, 1, PARTS, HOLD), total)
#define LWIE_MATRIX_VOCAB_KERNEL(NAME, N, PARTS, LANES, X, FORM, HOLD) \
    LWIE_MATRIX_KERNEL(NAME, N, 1, PARTS, LANES, LWIE_MATRIX_TWO(X), 4, LWIE_MATRIX_BESIDE_##FORM, \
        LWIE_MATRIX_##FORM((LwieMatrixVocab{a, c}), N, 1, PARTS, HOLD), total)
#define LWIE_MATRIX_GATE_UP_KERNEL(NAME, N, PARTS, LANES, X, FORM, HOLD) \
    LWIE_MATRIX_KERNEL(NAME, N, 2, PARTS, LANES, LWIE_MATRIX_TWO(X), 4, LWIE_MATRIX_BESIDE_##FORM, \
        LWIE_MATRIX_##FORM((LwieMatrixGateUp{a, c}), N, 2, PARTS, HOLD), \
        lwie_matrix_activate(total, lwie_matrix_total<PARTS, SHARE>(sums, N * OUTPUTS + i)))

// Rounds positions of `blocks` * 32 values to the BF16 that HOLD 4 reads.
// `rows` counts positions, and both strides are values.
kernel void lwie_matrix_round(device const float4 *x [[buffer(0)]], device ushort4 *out [[buffer(1)]],
    constant LwieMatrixParams &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const uint width = p.blocks * 8, position = i / width, at = i % width;
    if (position >= p.rows) return;
    const float4 value = x[position * (p.x_stride / 4) + at];
    ushort4 stored;
    #pragma unroll
    for (uint k = 0; k < 4; ++k) stored[k] = as_type<ushort>(bfloat(value[k]));
    out[position * (p.y_stride / 4) + at] = stored;
}

// The same to the FP16 that HOLD 7 reads, where a value past 65,504 becomes 65,504.
kernel void lwie_matrix_round_half(device const float4 *x [[buffer(0)]], device half4 *out [[buffer(1)]],
    constant LwieMatrixParams &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const uint width = p.blocks * 8, position = i / width, at = i % width;
    if (position >= p.rows) return;
    out[position * (p.y_stride / 4) + at] = half4(clamp(x[position * (p.x_stride / 4) + at], float4(-65504.0f), float4(65504.0f)));
}

// ---- the places of the operands ----

inline float lwie_matrix_probe_x(uint position, uint input) { return float((position * 5 + input * 3) % 7) - 3.0f; }
inline float lwie_matrix_probe_w(uint output, uint input) { return float((output * 3 + input * 5) % 11) - 5.0f; }

// Multiplies small integers, exact in every type here, with each element where
// the kernels put it, and compares the sums that a lane finds.
template<typename Value>
inline bool lwie_matrix_places_hold(uint2 at) {
    matmul2d<LWIE_MATRIX_TILE_16, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<Value, half, float>();
    auto right = op.template get_right_input_cooperative_tensor<Value, half, float>();
    auto sums = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(left)>, remove_addrspace_t<decltype(right)>, float>();
    for (uint e = 0; e < HELD; ++e) sums[ushort(e)] = 0.0f;
    for (uint t = 0; t < 2; ++t)
        for (uint i = 0; i < 4; ++i) left[ushort(4 * t + i)] = Value(lwie_matrix_probe_x(at.y + 8 * t, at.x + i));
    for (uint j = 0; j < 4; ++j)
        for (uint i = 0; i < 4; ++i) right[ushort(4 * j + i)] = half(lwie_matrix_probe_w(at.y + 8 * j, at.x + i));
    op.run(left, right, sums);
    bool same = true;
    for (uint e = 0; e < HELD; ++e) {
        float expected = 0.0f;
        for (uint k = 0; k < STEP; ++k)
            expected += lwie_matrix_probe_x(at.y + e / 4 % 2 * 8, k) * lwie_matrix_probe_w(at.x + e / 8 * 16 + e % 4, k);
        same = same && float(sums[ushort(e)]) == expected;
    }
    return same;
}

// Writes 1 for each lane whose sums are right. lwie_matrix_probe_stored does the
// same for a left operand in memory. HOLD 4 is for the checks and is not probed.
kernel void lwie_matrix_probe(device uint *valid [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {
    const uint2 at = lwie_matrix_place(lane);
    const bool rounded = lwie_matrix_places_hold<bfloat>(at), halves = lwie_matrix_places_hold<half>(at);
    valid[lane] = uint(rounded && halves);
}

// Five SIMD groups: the first 256 halves of the buffer hold a tile of 16
// positions until every group has its sums.
kernel void lwie_matrix_probe_stored(device uint *valid [[buffer(0)]], uint lane [[thread_index_in_simdgroup]],
    uint thread_index [[thread_index_in_threadgroup]]) {
    typedef tensor<device half, extents<int, 16, 16>, tensor_inline> Left;
    device half *values = (device half *)valid;
    for (uint i = thread_index; i < 256; i += 160) values[i] = half(lwie_matrix_probe_x(i / 16, i % 16));
    threadgroup_barrier(mem_flags::mem_device);
    const uint2 at = lwie_matrix_place(lane);
    matmul2d<LWIE_MATRIX_TILE_16, execution_simdgroup> op;
    auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto sums = op.template get_destination_cooperative_tensor<Left, remove_addrspace_t<decltype(right)>, float>();
    for (uint e = 0; e < HELD; ++e) sums[ushort(e)] = 0.0f;
    for (uint j = 0; j < 4; ++j)
        for (uint i = 0; i < 4; ++i) right[ushort(4 * j + i)] = half(lwie_matrix_probe_w(at.y + 8 * j, at.x + i));
    Left left(values, extents<int, 16, 16>(), array<int, 2>{1, 16});
    op.run(left, right, sums);
    bool same = true;
    for (uint e = 0; e < HELD; ++e) {
        float expected = 0.0f;
        for (uint k = 0; k < STEP; ++k)
            expected += lwie_matrix_probe_x(at.y + e / 4 % 2 * 8, k) * lwie_matrix_probe_w(at.x + e / 8 * 16 + e % 4, k);
        same = same && float(sums[ushort(e)]) == expected;
    }
    threadgroup_barrier(mem_flags::mem_device);
    valid[thread_index] = uint(same);
}

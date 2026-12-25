// The product of a stored matrix with the many rows of a prompt chunk, over weights
// that wait in threadgroup memory. The host compiles it after dense_product.metal,
// whose weights it decodes.
//
// A SIMD group multiplies HEIGHT rows, which the matrix units read from the buffer,
// by the 32 outputs that its own threads decode, 64 inputs at a time. While they
// multiply one run, the bytes of the next one come from memory. Two runs of weights
// take turns, so no group waits for another.
//
//   HEIGHT   rows of a product in the matrix units: 16, 32, 48 or 64
//   SIMDS    SIMD groups in a threadgroup, 1, 2 or 4
//   SHARE    0 every SIMD group has 32 outputs of its own and the same rows
//            1 each has HEIGHT rows of its own, and all of them the outputs that all
//            of them decode. A weight then serves SIMDS * HEIGHT rows
//   STEP_INPUTS  inputs of a product, 32 or 64
//   WALK     threadgroups of rows that lie side by side for the same outputs, before
//            the next outputs. 0 all of them
//   RESULT   stores the outputs in 0 FP32, 1 FP16, 2 BF16
//   DECODE   0, 8 or 9, as in dense_product.metal
//   MIX      1 is the first product of a mix. It gives the low rows and the weights of
//            the streams, as `lwie_prompt_mix_down` in mixes.metal does
//   PEAK     only measurements use it, and the outputs are then wrong.
//            1 decodes one run and multiplies it in place of all the others
//            2 also multiplies the same rows, the first ones of the chunk
//
// Whole products read rows past the last one, up to the next multiple of 64. That
// memory has to exist.
#ifndef SHARE
#define SHARE 0
#endif
#ifndef STEP_INPUTS
#define STEP_INPUTS 32
#endif
#ifndef WALK
#define WALK 0
#endif
#ifndef RESULT
#define RESULT 0
#endif
#ifndef MIX
#define MIX 0
#endif
#ifndef PEAK
#define PEAK 0
#endif
#if !MATRIX || !ROUNDED
#error "A prompt multiplies BF16 rows in the matrix units"
#endif
#if DECODE != 0 && DECODE != 8 && DECODE != 9
#error "The staged product decodes in the forms 0, 8 and 9"
#endif
#if HEIGHT % 16 || HEIGHT > 64 || SIMDS > 4 || SIMDS == 3
#error "The staged product has 16 to 64 rows and 1, 2 or 4 SIMD groups"
#endif

#if RESULT == 0
typedef float Result;
#elif RESULT == 1
typedef half Result;
#else
typedef bfloat Result;
#endif

// ---- weights ----

#if FLOATS
// The weights of a run for one output, as they are stored.
struct Run {
#if FORMAT == 0
    float4 values[WORDS];
#else
    ushort4 values[WORDS];
#endif
};

inline Run load_run(Place at, uint) {
    Run result;
#pragma unroll
    for (uint w = 0; w < WORDS; ++w) {
#if FORMAT == 0
        result.values[w] = ((device const float4 *)at.codes)[w];
#else
        result.values[w] = ((device const ushort4 *)at.codes)[w];
#endif
    }
    return result;
}

inline void decode_run(thread const Run &from, uint, threadgroup half4 *to) {
#pragma unroll
    for (uint w = 0; w < WORDS; ++w) {
#if FORMAT == 0
        to[w] = half4(from.values[w]);
#else
        to[w] = half4(as_type<float4>(uint4(from.values[w]) << 16));
#endif
    }
}
#else
#if TILES
typedef Stored Run;

inline Run load_run(Place at, uint run) { return stored_run(at, run); }
#else
// Two blocks of Q8_0 as the file has them: a scale and 32 codes each, at even addresses.
struct Run {
    uint codes[WORDS];
    ushort scale[GROUPS];
};

inline Run load_run(Place at, uint) {
    Run result;
#pragma unroll
    for (uint g = 0; g < GROUPS; ++g) {
        device const ushort *block = (device const ushort *)(at.codes + g * 34);
        result.scale[g] = block[0];
#pragma unroll
        for (uint w = 0; w < GROUP; ++w) result.codes[g * GROUP + w] = uint(block[1 + 2 * w]) | (uint(block[2 + 2 * w]) << 16);
    }
    return result;
}

inline Scales scales(thread const Run &from, uint) {
    Scales result;
#pragma unroll
    for (uint g = 0; g < GROUPS; ++g) {
        result.scale[g] = float(as_type<half>(from.scale[g]));
        result.minimum[g] = 0.0f;
    }
    return result;
}

inline half4 code(thread const Run &from, uint w) { return half4(as_type<char4>(from.codes[w])); }
#endif

inline void decode_run(thread const Run &from, uint run, threadgroup half4 *to) {
    const Scales scaled = scales(from, run);
#pragma unroll
    for (uint w = 0; w < WORDS; ++w) {
        const float scale = scaled.scale[w / GROUP], minimum = scaled.minimum[w / GROUP];
#if DECODE == 0
        to[w] = half4(float4(code(from, w)) * scale - minimum);
#elif FORMAT == 2
        to[w] = weights_of(from.codes[w / 4][w % 4] ^ 0x80808080u, scale, minimum);
#else
        to[w] = weights_of(raw_code(from, w), scale, minimum);
#endif
    }
}
#endif

// ---- the product ----

constant constexpr uint COLUMNS = SIMDS * 32, GROUP_ROWS = SHARE ? SIMDS * HEIGHT : HEIGHT;
constant constexpr uint STAGE = 32 * RUN;         // weights of 32 outputs

constant constexpr auto STAGED =
    matmul2d_descriptor(HEIGHT, 32, STEP_INPUTS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
typedef tensor<device bfloat, extents<int, STEP_INPUTS, HEIGHT>, tensor_inline> RowsOperand;
typedef tensor<threadgroup half, extents<int, STEP_INPUTS, 32>, tensor_inline> WeightsOperand;

// Which outputs and which rows a threadgroup takes.
inline uint2 walk(uint group, constant Shape &shape) {
    const uint blocks = (shape.outputs + COLUMNS - 1) / COLUMNS, tiles = (shape.rows + GROUP_ROWS - 1) / GROUP_ROWS;
    const uint beside = WALK == 0 ? tiles : min(uint(WALK), tiles);
    const uint band = group / (beside * blocks), within = group % (beside * blocks);
    const uint across = min(beside, tiles - band * beside);
    return uint2(within / across, band * beside + within % across);
}

#if MIX
constant constexpr uint MIX_RANK = 256;
#endif

// Stores one output of a row: the sum itself, or what a mix makes of it.
inline void keep(device Result *output, device float *weights, constant Shape &shape, uint row, uint column, float sum) {
#if MIX
    const float mean = sum / STREAMS, gate = 1.0f / (1.0f + exp(-mean));
    if (column < MIX_RANK) {
        output[row * MIX_RANK + column] = Result(mean * gate);
    } else {
        weights[row * STREAMS + column - MIX_RANK] = 2.0f * gate;
    }
#else
    output[row * shape.output_stride + column] = Result(sum);
#endif
}

kernel void lwie_prompt_product(device const uchar *matrix [[buffer(0)]],
                                device const Value *input [[buffer(1)]],
                                device Result *output [[buffer(2)]],
#if MIX
                                device float *weights [[buffer(3)]],
                                constant Shape &shape [[buffer(4)]],
#else
                                constant Shape &shape [[buffer(3)]],
#endif
                                uint group [[threadgroup_position_in_grid]],
                                uint simd [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    // For each 32 outputs, two runs of weights.
    threadgroup half4 stage[SIMDS * 2 * STAGE / 4];
    const uint2 at = walk(group, shape);
    const uint first = at.x * COLUMNS, first_row = at.y * GROUP_ROWS + (SHARE ? simd * HEIGHT : 0);
    // The last product takes rows of the one before it, to end where the memory does.
    const uint whole = (shape.rows + 63) / 64 * 64, from = min(first_row, whole - HEIGHT);
    // A thread decodes one output. Past the last one it repeats that and stores nothing.
    const uint column = min(first + simd * 32 + lane, shape.outputs - 1);
#if SHARE
    const bool multiplies = first_row < shape.rows;
#else
    // Outputs that do not exist need no product, and nothing waits for them.
    if (first + simd * 32 >= shape.outputs) return;
    const bool multiplies = true;
#endif
    device bfloat *rows = (device bfloat *)const_cast<device Value *>(input) + from * shape.input_stride;

    matmul2d<STAGED, execution_simdgroup> op;
    auto sums = op.template get_destination_cooperative_tensor<RowsOperand, WeightsOperand, float>();
#pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) sums[e] = 0.0f;
#if SHARE && SIMDS > 1
    auto second = op.template get_destination_cooperative_tensor<RowsOperand, WeightsOperand, float>();
#pragma unroll
    for (ushort e = 0; e < second.get_capacity(); ++e) second[e] = 0.0f;
#endif
#if SHARE && SIMDS > 2
    auto third = op.template get_destination_cooperative_tensor<RowsOperand, WeightsOperand, float>();
    auto fourth = op.template get_destination_cooperative_tensor<RowsOperand, WeightsOperand, float>();
#pragma unroll
    for (ushort e = 0; e < third.get_capacity(); ++e) {
        third[e] = 0.0f;
        fourth[e] = 0.0f;
    }
#endif

    const uint runs = shape.inputs / RUN;
    Run next = load_run(place(matrix, shape, column, 0), 0);
    for (uint run = 0; run < runs; ++run) {
        const uint turn = PEAK ? 0 : run % 2;
#if PEAK
        if (run == 0)
#endif
        {
            decode_run(next, run, stage + (simd * 2 + turn) * STAGE / 4 + lane * WORDS);
#if SHARE
            threadgroup_barrier(mem_flags::mem_threadgroup);
#else
            simdgroup_barrier(mem_flags::mem_threadgroup);
#endif
        }
#if !PEAK
        if (run + 1 < runs) next = load_run(place(matrix, shape, column, run + 1), run + 1);
#endif
        if (!multiplies) continue;
#pragma unroll
        for (uint s = 0; s < RUN / STEP_INPUTS; ++s) {
            RowsOperand left(rows + (PEAK == 2 ? 0 : run * RUN) + s * STEP_INPUTS, extents<int, STEP_INPUTS, HEIGHT>(),
                             array<int, 2>{1, int(shape.input_stride)});
            threadgroup half *staged = (threadgroup half *)stage + (SHARE ? 0 : simd * 2 * STAGE) + turn * STAGE + s * STEP_INPUTS;
#define MULTIPLY(own, to)                                                                                                     \
    {                                                                                                                         \
        WeightsOperand right(staged + own * 2 * STAGE, extents<int, STEP_INPUTS, 32>(), array<int, 2>{1, int(RUN)});         \
        op.run(left, right, to);                                                                                              \
    }
            MULTIPLY(0, sums)
#if SHARE && SIMDS > 1
            MULTIPLY(1, second)
#endif
#if SHARE && SIMDS > 2
            MULTIPLY(2, third)
            MULTIPLY(3, fourth)
#endif
        }
    }
    if (!multiplies) return;
#if !MIX
    device float *weights = nullptr;
#endif
    const uint left_out = first_row - from, live = min(shape.rows - from, uint(HEIGHT));
    const uint own = first + (SHARE ? 0 : simd * 32);
#pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) {
        if (!sums.is_valid_element(e)) continue;
        const auto where = sums.get_multidimensional_index(e);
        const uint c = own + uint(where[0]), r = uint(where[1]);
        if (r < left_out || r >= live) continue;
        if (c < shape.outputs) keep(output, weights, shape, from + r, c, sums[e]);
#if SHARE && SIMDS > 1
        if (c + 32 < shape.outputs) keep(output, weights, shape, from + r, c + 32, second[e]);
#endif
#if SHARE && SIMDS > 2
        if (c + 64 < shape.outputs) keep(output, weights, shape, from + r, c + 64, third[e]);
        if (c + 96 < shape.outputs) keep(output, weights, shape, from + r, c + 96, fourth[e]);
#endif
    }
}

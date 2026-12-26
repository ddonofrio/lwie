// The product of a stored matrix with the many rows of a prompt chunk, over weights
// that wait in the operands of the matrix units. The host compiles it after
// dense_product.metal, whose weights it decodes.
//
// A SIMD group multiplies 32 outputs. It decodes some inputs of them, writes them once
// into right operands, and every set of 16 rows of its tile takes them from there. The
// sums of each set stay in the matrix units until the last input.
//
//   HELD_INPUTS  inputs that wait in the operands, 32 or 64
//   SETS     sets of 16 rows in a tile, 1 to 4
//   DIRECT   1 the matrix units read the rows from the buffer, 0 the lanes load them
//   SCALES_ONCE  1 a lane decodes the scales of one output for the four lanes that use
//            them, 0 each lane decodes those of its four outputs. Only over arranged codes
//   WALK, RESULT  as in staged.metal
//   MIX      1 gives the 256 low rows of a mix, silu(sum / 4), and leaves out the outputs
//            after them, which mix_norm.metal computes
//   DECODE   0, 8 or 9, as in dense_product.metal
//
// Whole tiles read rows past the last one, up to the next multiple of 64. That memory
// has to exist.
#ifndef MIX
#define MIX 0
#endif
#if !MATRIX || !ROUNDED
#error "A prompt multiplies BF16 rows in the matrix units"
#endif
#if (HELD_INPUTS != 32 && HELD_INPUTS != 64) || SETS < 1 || SETS > 4
#error "The operands hold 32 or 64 inputs, for 1 to 4 sets of rows"
#endif
#if DECODE != 0 && DECODE != 8 && DECODE != 9
#error "The held product decodes in the forms 0, 8 and 9"
#endif

#if RESULT == 0
typedef float Result;
#elif RESULT == 1
typedef half Result;
#else
typedef bfloat Result;
#endif

constant constexpr uint SET = 16, TILE = SETS * SET, COLUMNS = SIMDS * 32;
constant constexpr uint HELD_STEPS = HELD_INPUTS / STEP;
constant constexpr bool STAGES_SCALES = SCALES_ONCE && TILES && !FLOATS;
constant constexpr uint HALVES = FORMAT == 4 ? 2 : 1;  // scales of 32 inputs

// The scales and minimums of 256 inputs of 32 outputs.
typedef float2 StagedScales[8 * HALVES][32];

#if TILES && !FLOATS
inline void stage_scales(Place at, threadgroup StagedScales &to, uint lane) {
#pragma unroll
    for (uint i = 0; i < 8 * HALVES; ++i) to[i][lane] = scale_of(at, i / HALVES, i % HALVES);
}
#endif

// The outputs that the kernel gives.
inline uint outputs_of(constant Shape &shape) { return MIX ? 256 : shape.outputs; }

// What it stores of a sum.
inline Result kept(float sum) {
#if MIX
    const float mean = sum / STREAMS;
    return Result(mean * (1.0f / (1.0f + exp(-mean))));
#else
    return Result(sum);
#endif
}

// Which outputs and which rows a threadgroup takes.
inline uint2 walk(uint group, constant Shape &shape) {
    const uint blocks = (outputs_of(shape) + COLUMNS - 1) / COLUMNS, tiles = (shape.rows + TILE - 1) / TILE;
    const uint beside = WALK == 0 ? tiles : min(uint(WALK), tiles);
    const uint band = group / (beside * blocks), within = group % (beside * blocks);
    const uint across = min(beside, tiles - band * beside);
    return uint2(within / across, band * beside + within % across);
}

// Inputs `unit` * HELD_INPUTS and on for one output, four of each step from `x` on.
inline void held_weights(device const uchar *matrix, constant Shape &shape, uint output, uint unit, uint x,
                         thread half4 (&values)[HELD_STEPS][4], uint column, threadgroup const StagedScales *staged, uint lane) {
    const Place from = place(matrix, shape, output, unit / (RUN / HELD_INPUTS));
#pragma unroll
    for (uint s = 0; s < HELD_STEPS; ++s) {
        const uint group = unit * (HELD_INPUTS / 32) + s / 2;
        const uint w = group % 2 * 8 + s % 2 * 4 + x / 4;
#if FLOATS
        values[s][column] = half4(weight(from, w));
#elif !TILES
        // The product of the two is exact before it rounds once, as in FP32.
        values[s][column] = code(from, w) * half(half_at(from.codes + group % 2 * 34));
#else
        const float2 scale = STAGES_SCALES ? staged[0][group % 8 * HALVES + s % 2 * (HALVES - 1)][lane] : scale_of(from, group % 8, s % 2);
#if FORMAT == 2
        values[s][column] = code(from, w) * half(scale.x);
#else
        values[s][column] = weights_of(from, w, scale.x, scale.y);
#endif
#endif
    }
}

kernel void lwie_prompt_product(device const uchar *matrix [[buffer(0)]],
                                device const Value *input [[buffer(1)]],
                                device Result *output [[buffer(2)]],
                                constant Shape &shape [[buffer(3)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint simd [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup StagedScales staged[STAGES_SCALES ? SIMDS : 1];
    const uint2 place_of = walk(group, shape), at = matrix_place(lane);
    const uint first = place_of.x * COLUMNS + simd * 32, first_row = place_of.y * TILE;
    // Outputs that do not exist need no product, and no SIMD group waits for another.
    if (first >= outputs_of(shape)) return;
    // The last tile takes rows of the one before it, to end where the memory does.
    const uint whole = (shape.rows + 63) / 64 * 64, from = min(first_row, whole - TILE);
    device bfloat *rows = (device bfloat *)const_cast<device Value *>(input) + from * shape.input_stride;

    // Tensors of the matrix units are no elements of an array, so each has a name.
    matmul2d<MATMUL, execution_simdgroup> op;
#define HELD_OPERAND(name) auto name = op.template get_right_input_cooperative_tensor<bfloat, half, float>()
    HELD_OPERAND(right0); HELD_OPERAND(right1); HELD_OPERAND(right2); HELD_OPERAND(right3);
#if DIRECT
    typedef tensor<device bfloat, extents<int, STEP, TILE_ROWS>, tensor_inline> Left;
#else
    auto left = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
    typedef Operand<decltype(left)> Left;
#endif
#define SET_SUMS(name) auto name = op.template get_destination_cooperative_tensor<Left, Operand<decltype(right0)>, float>()
    SET_SUMS(sums0); SET_SUMS(sums1); SET_SUMS(sums2); SET_SUMS(sums3);
    const auto each_step = [&](auto run_step) __attribute__((always_inline)) {
        run_step(0u, right0);
        run_step(1u, right1);
        if constexpr (HELD_STEPS > 2) {
            run_step(2u, right2);
            run_step(3u, right3);
        }
    };
    const auto each_set = [&](auto run_set) __attribute__((always_inline)) {
        run_set(0u, sums0);
        if constexpr (SETS > 1) run_set(1u, sums1);
        if constexpr (SETS > 2) run_set(2u, sums2);
        if constexpr (SETS > 3) run_set(3u, sums3);
    };

    each_set([&](uint, thread auto &sums) __attribute__((always_inline)) {
#pragma unroll
        for (uint e = 0; e < HELD; ++e) sums[ushort(e)] = 0.0f;
    });
    for (uint unit = 0; unit < shape.inputs / HELD_INPUTS; ++unit) {
#if TILES && !FLOATS
        if (STAGES_SCALES && unit % (256 / HELD_INPUTS) == 0) {
            // The lanes have read the scales before these.
            simdgroup_barrier(mem_flags::mem_threadgroup);
            stage_scales(place(matrix, shape, min(first + lane, shape.outputs - 1), unit / (RUN / HELD_INPUTS)), staged[STAGES_SCALES ? simd : 0], lane);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
#endif
        half4 values[HELD_STEPS][4];
#pragma unroll
        for (uint j = 0; j < 4; ++j)
            held_weights(matrix, shape, min(first + at.y + 8 * j, shape.outputs - 1), unit, at.x, values, j, staged + (STAGES_SCALES ? simd : 0), at.y + 8 * j);
        each_step([&](uint s, thread auto &right) __attribute__((always_inline)) {
#pragma unroll
            for (uint j = 0; j < 4; ++j)
#pragma unroll
                for (uint i = 0; i < 4; ++i) right[ushort(4 * j + i)] = values[s][j][i];
        });
        each_set([&](uint t, thread auto &sums) __attribute__((always_inline)) {
            device bfloat *set = rows + t * SET * shape.input_stride + unit * HELD_INPUTS;
            each_step([&](uint s, thread auto &right) __attribute__((always_inline)) {
#if DIRECT
                Left left(set + s * STEP, extents<int, STEP, TILE_ROWS>(), array<int, 2>{1, int(shape.input_stride)});
#else
#pragma unroll
                for (uint both = 0; both < 2; ++both) {
                    const bfloat4 row = *(device const bfloat4 *)(set + (at.y + 8 * both) * shape.input_stride + s * STEP + at.x);
#pragma unroll
                    for (uint i = 0; i < 4; ++i) left[ushort(4 * both + i)] = row[i];
                }
#endif
                op.run(left, right, sums);
            });
        });
    }
    each_set([&](uint t, thread auto &sums) __attribute__((always_inline)) {
#pragma unroll
        for (uint e = 0; e < HELD; ++e) {
            const uint row = from + t * SET + at.y + e / 4 % 2 * 8, column = first + at.x + e / 8 * 16 + e % 4;
            if (row >= first_row && row < shape.rows && column < outputs_of(shape))
                output[row * shape.output_stride + column] = kept(float(sums[ushort(e)]));
        }
    });
}

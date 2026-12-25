// The two products of a mix over the many rows of a prompt chunk, each with the
// small step that follows it. The host compiles it after dense_product.metal and
// stream_mix.metal, whose weights and tiles it takes.
//
//   low   = silu(down * normed / 4), and the weights 2 sigmoid(...) of the inject rows
//   mixed = the mean over the streams of normed * sigmoid(up * low)
//
// A SIMD group decodes the weights of 32 outputs once for the rows of its tile.
// The units read those rows from memory, always 16 at once, so memory for whole
// sets has to exist.
//
//   SETS    sets of 16 rows in a tile, 1 to 4
//   HOLD    1 keeps the sums of every set in the units' own operands
//           0 copies them there and back for every 32 inputs
//   EXACT   what the gates of the second product multiply: 1 the streams in FP32,
//           with their scales and the norm, 0 the normed rows in BF16
#ifndef SETS
#define SETS 4
#endif
#ifndef HOLD
#define HOLD 1
#endif
#ifndef EXACT
#define EXACT 0
#endif
#if !SLIM || !DIRECT || PARTS != 1
#error "A prompt mixes in short code over rows in memory"
#endif

constant constexpr uint SET = 16, SET_ROWS = SETS * SET, BLOCK_OUTPUTS = SIMDS * 32;

typedef tensor<device bfloat, extents<int, STEP, TILE_ROWS>, tensor_inline> SetRows;

#if SETS == 1
#define EACH_SET(DO) DO(0)
#elif SETS == 2
#define EACH_SET(DO) DO(0) DO(1)
#elif SETS == 3
#define EACH_SET(DO) DO(0) DO(1) DO(2)
#elif SETS == 4
#define EACH_SET(DO) DO(0) DO(1) DO(2) DO(3)
#else
#error "A tile has 1 to 4 sets of rows"
#endif

// Multiplies the outputs of `tile` by `sets` sets of rows with `inputs` values each.
// Sum e of a set lies where `sum_place` says.
inline void multiply_sets(Tile tile, device bfloat *rows, uint inputs, uint sets, uint2 at, thread float4 (&totals)[SETS][HELD / 4]) {
    matmul2d<MATMUL, execution_simdgroup> op;
    auto right = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
#if HOLD
#define START(T) \
    auto sums##T = op.template get_destination_cooperative_tensor<SetRows, Operand<decltype(right)>, float>(); \
    for (uint e = 0; e < HELD; ++e) sums##T[ushort(e)] = 0.0f;
#else
    auto sums = op.template get_destination_cooperative_tensor<SetRows, Operand<decltype(right)>, float>();
#define START(T) \
    for (uint e = 0; e < HELD; ++e) totals[T][e / 4][e % 4] = 0.0f;
#endif
    EACH_SET(START)
    for (uint run = 0; run < inputs / 32; ++run) {
        half4 values[2][4];
        weights_at<false>(tile, nullptr, run, at, values);
#pragma unroll
        for (uint s = 0; s < 2; ++s) {
#pragma unroll
            for (uint j = 0; j < 4; ++j)
#pragma unroll
                for (uint i = 0; i < 4; ++i) right[ushort(4 * j + i)] = values[s][j][i];
#if HOLD
#define MULTIPLY(T) \
            if (T < sets) { \
                SetRows left(rows + T * SET * inputs + run * 32 + s * STEP, extents<int, STEP, TILE_ROWS>(), array<int, 2>{1, int(inputs)}); \
                op.run(left, right, sums##T); \
            }
#else
#define MULTIPLY(T) \
            if (T < sets) { \
                for (uint e = 0; e < HELD; ++e) sums[ushort(e)] = totals[T][e / 4][e % 4]; \
                SetRows left(rows + T * SET * inputs + run * 32 + s * STEP, extents<int, STEP, TILE_ROWS>(), array<int, 2>{1, int(inputs)}); \
                op.run(left, right, sums); \
                for (uint e = 0; e < HELD; ++e) totals[T][e / 4][e % 4] = sums[ushort(e)]; \
            }
#endif
            EACH_SET(MULTIPLY)
        }
    }
#if HOLD
#define FINISH(T) \
    for (uint e = 0; e < HELD; ++e) totals[T][e / 4][e % 4] = sums##T[ushort(e)];
    EACH_SET(FINISH)
#endif
}

inline float4 sigmoid(float4 x) { return 1.0f / (1.0f + exp(-x)); }

struct MixPass {
    Shape shape;
    uint keeps;  // whether the mixed rows are needed in FP32 too
};

// The rows and outputs of a threadgroup: consecutive ones take the rows of the same outputs.
inline uint2 first_of(constant Shape &shape, uint group) {
    const uint tiles = (shape.rows + SET_ROWS - 1) / SET_ROWS;
    return uint2(group % tiles * SET_ROWS, group / tiles * BLOCK_OUTPUTS);
}

// The low-rank rows in BF16, and the weights of the streams for the output of the
// block. The mix of the head has no such weights.
kernel void lwie_prompt_mix_down(device const uchar *matrix [[buffer(0)]],
                                 device bfloat *normed [[buffer(1)]],
                                 device bfloat *low [[buffer(2)]],
                                 device float *weights [[buffer(3)]],
                                 constant Shape &shape [[buffer(4)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint simd [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint2 from = first_of(shape, group);
    const uint first_row = from.x, first = from.y + simd * 32;
    if (first >= shape.outputs) return;
    const uint sets = min(uint(SETS), (shape.rows - first_row + SET - 1) / SET);
    const uint2 at = matrix_place(lane);
    float4 totals[SETS][HELD / 4];
    multiply_sets(tile_of(matrix, shape, first), normed + first_row * shape.inputs, shape.inputs, sets, at, totals);
#pragma unroll
    for (uint t = 0; t < SETS; ++t) {
        if (t >= sets) break;
#pragma unroll
        for (uint e = 0; e < HELD; ++e) {
            const uint2 to = sum_place(at, e);
            const uint row = first_row + t * SET + to.x, column = first + to.y;
            if (row >= shape.rows || column >= shape.outputs) continue;
            const float sum = totals[t][e / 4][e % 4] / STREAMS, gate = sigmoid(sum);
            if (column < RANK) {
                low[row * RANK + column] = bfloat(sum * gate);
            } else {
                weights[row * STREAMS + column - RANK] = 2.0f * gate;
            }
        }
    }
}

// The mixed rows in BF16, and in FP32 for the router. A SIMD group multiplies the
// gates of the same 32 columns for one stream after another.
kernel void lwie_prompt_mix_up(device const uchar *matrix [[buffer(0)]],
                               device bfloat *low [[buffer(1)]],
                               device const bfloat4 *normed [[buffer(2)]],
                               device const float4 *streams [[buffer(3)]],
                               device const float *scales [[buffer(4)]],
                               device const float4 *norm [[buffer(5)]],
                               device bfloat4 *mixed [[buffer(6)]],
                               device float4 *exact [[buffer(7)]],
                               constant MixPass &pass [[buffer(8)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    constant Shape &shape = pass.shape;
    const uint2 from = first_of(shape, group);
    const uint first_row = from.x, first = from.y + simd * 32;
    if (first >= WIDTH) return;
    const uint sets = min(uint(SETS), (shape.rows - first_row + SET - 1) / SET);
    const uint2 at = matrix_place(lane);
    float4 mean[SETS][HELD / 4];
#pragma unroll
    for (uint t = 0; t < SETS; ++t)
#pragma unroll
        for (uint g = 0; g < HELD / 4; ++g) mean[t][g] = 0.0f;
    for (uint stream = 0; stream < STREAMS; ++stream) {
        float4 totals[SETS][HELD / 4];
        multiply_sets(tile_of(matrix, shape, stream * WIDTH + first), low + first_row * RANK, RANK, sets, at, totals);
#pragma unroll
        for (uint t = 0; t < SETS; ++t) {
            if (t >= sets) break;
#pragma unroll
            for (uint g = 0; g < HELD / 4; ++g) {
                const uint2 to = sum_place(at, g * 4);
                const uint row = first_row + t * SET + to.x;
                if (row >= shape.rows) continue;
                const uint own = stream * (WIDTH / 4) + (first + to.y) / 4, value = row * STREAMS * (WIDTH / 4) + own;
#if EXACT
                const float4 residual = streams[value] * scales[row * STREAMS + stream] * norm[own];
#else
                const float4 residual = float4(normed[value]);
#endif
                mean[t][g] += residual * sigmoid(totals[t][g]);
            }
        }
    }
#pragma unroll
    for (uint t = 0; t < SETS; ++t) {
        if (t >= sets) break;
#pragma unroll
        for (uint g = 0; g < HELD / 4; ++g) {
            const uint2 to = sum_place(at, g * 4);
            const uint row = first_row + t * SET + to.x, value = row * (WIDTH / 4) + (first + to.y) / 4;
            if (row >= shape.rows) continue;
            mixed[value] = bfloat4(mean[t][g] / STREAMS);
            if (pass.keeps) exact[value] = mean[t][g] / STREAMS;
        }
    }
}

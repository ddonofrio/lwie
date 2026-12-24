// The two kernels of a mix. The host compiles them after dense_product.metal,
// whose macros and weights they use. They read the four streams of a row in f32.
//
//   low   = silu(down * n / 4), and the weights 2 sigmoid(...) of the inject rows
//   mixed = the mean over the streams of n * sigmoid(up * low)
//   n     = stream * scale * norm, with scale = 1 / sqrt(mean(stream^2) + epsilon)
//
// The scale is one factor for a whole stream, so the product can run before it is
// known. The norm multiplies a weight once for all the rows. So no dispatch norms.
//
//   MATRIX, SIMDS, PARTS and AHEAD (0 or 1) are as in dense_product.metal
//   SPREAD  1 gives a part every n-th run of its stream, 0 consecutive runs
//   ROUNDED 1 the second kernel stores the mixed row in BF16. All other rows stay in f32
//   NORMED  1 reads rows that a kernel has normed already, for a comparison
//   GIVEN   1 lwie_mix_scale has left the scales, and the first kernel applies them
//   LATE    0 every group of the first kernel sums the squares of all the streams
//             and applies the scales
//           1 further groups of the first kernel sum the squares once. It leaves
//             the sum of each stream, and the second kernel scales them. So every
//             group of the second computes the low-rank rows, and the first of
//             them writes the weights
//   HANDOFF the space of the rows that one half leaves for the other. Memory has to
//             be coherent where both halves run in one dispatch (whole_mix.metal)
#ifndef HANDOFF
#define HANDOFF device
#endif
#ifndef NORMED
#define NORMED 0
#endif
#ifndef GIVEN
#define GIVEN 0
#endif
#ifndef LATE
#define LATE 0
#endif
#if FORMAT != 2 && FORMAT != 4
#error "The mixes of the trunk are Q8_0 and Q6_K"
#endif
#if AHEAD > 1
#error "A mix loads four codes or a run at a time"
#endif
#if LATE + NORMED + GIVEN > 1
#error "The scales come from one place"
#endif

constant constexpr uint WIDTH = 2048, RANK = 256, INJECT = RANK + STREAMS;
constant constexpr float EPSILON = 1e-6f;

inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float silu(float x) { return x * sigmoid(x); }

#if MATRIX
// Multiplies 32 outputs from `column` on, which leaves sum e of `sums` as
// matrix_place says. The norm goes into the weights.
template <bool WITH_NORM, typename Rows>
inline void multiply(device const uchar *matrix, Rows input, device const float *norm,
                     constant Shape &shape, uint stride, uint column, Span runs, uint2 at, thread float (&result)[HELD]) {
    matmul2d<MATMUL, execution_simdgroup> op;
    auto right = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
    auto left = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
    auto sums = op.template get_destination_cooperative_tensor<Operand<decltype(left)>, Operand<decltype(right)>, float>();
#pragma unroll
    for (uint e = 0; e < HELD; ++e) sums[ushort(e)] = 0.0f;
    for (uint run = runs.first; run < runs.last; run += runs.step) {
        half4 values[STEPS][4];
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const Place from = place(matrix, shape, min(column + at.y + 8 * j, shape.outputs - 1), run);
            const Scales scaled = scales(from, run);
#pragma unroll
            for (uint s = 0; s < STEPS; ++s) {
                const uint w = s * 4 + at.x / 4;
                float4 weight = float4(code(from, w)) * scaled.scale[w / GROUP];
                if (WITH_NORM) weight *= ((device const float4 *)norm)[run * WORDS + w];
                values[s][j] = half4(weight);
            }
        }
#pragma unroll
        for (uint s = 0; s < STEPS; ++s) {
#pragma unroll
            for (uint j = 0; j < 4; ++j)
#pragma unroll
                for (uint i = 0; i < 4; ++i) right[ushort(4 * j + i)] = values[s][j][i];
#pragma unroll
            for (uint t = 0; t < 2; ++t) {
                const uint r = at.y + 8 * t;
                float4 row = 0.0f;
                if (r < min(uint(ROWS), shape.rows))
                    row = input[r * stride / 4 + run * WORDS + s * 4 + at.x / 4];
#pragma unroll
                for (uint i = 0; i < 4; ++i) left[ushort(4 * t + i)] = bfloat(row[i]);
            }
            op.run(left, right, sums);
        }
    }
#pragma unroll
    for (uint e = 0; e < HELD; ++e) result[e] = sums[ushort(e)];
}

// The row and the column of sum e, from the first of the 32.
inline uint2 sum_place(uint2 at, uint e) {
    return uint2(at.y + e / 4 % 2 * 8, at.x + e / 8 * 16 + e % 4);
}
#endif

// What a thread adds to the sum of the squares of a stream.
inline float squares_of(HANDOFF const float *stream, uint thread_index) {
    HANDOFF const float4 *values = (HANDOFF const float4 *)stream;
    float sum = 0.0f;
    for (uint i = thread_index; i < WIDTH / 4; i += THREADS) sum += dot(values[i], values[i]);
    return sum;
}

inline float scale_of(float squares) { return rsqrt(squares / WIDTH + EPSILON); }

#ifdef MIX_SCALE
// The scale of each stream, one group for each. With ADDS, or WITH_OUTPUT, it first adds the output
// of a block into the streams, with the stream weights that the last mix left.
template <bool WITH_OUTPUT>
inline void scale_group(HANDOFF float *streams, device const float *branch, HANDOFF const float *weights,
                        HANDOFF float *scales_out, threadgroup float *squares, uint group, uint simd, uint lane) {
    const uint thread_index = simd * 32 + lane;
    HANDOFF float4 *values = (HANDOFF float4 *)(streams + group * WIDTH);
    device const float4 *added = (device const float4 *)(branch + group / STREAMS * WIDTH);
    float sum = 0.0f;
    for (uint i = thread_index; i < WIDTH / 4; i += THREADS) {
        float4 value = values[i];
        if (WITH_OUTPUT) values[i] = value += added[i] * weights[group];
        sum += dot(value, value);
    }
    sum = simd_sum(sum);
    if (lane == 0) squares[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index > 0) return;
    float total = 0.0f;
#pragma unroll
    for (uint i = 0; i < SIMDS; ++i) total += squares[i];
    scales_out[group] = scale_of(total);
}

#ifndef WITHOUT_KERNELS
kernel void lwie_mix_scale(device float *streams [[buffer(0)]],
                           device const float *branch [[buffer(1)]],
                           device const float *weights [[buffer(2)]],
                           device float *scales_out [[buffer(3)]],
                           uint group [[threadgroup_position_in_grid]],
                           uint simd [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float squares[SIMDS];
    scale_group<ADDS>(streams, branch, weights, scales_out, squares, group, simd, lane);
}
#endif
#endif

#ifdef MIX_DOWN
#if PARTS % 4 != 0
#error "A part takes the inputs of one stream"
#endif

// The runs of a part, all of one stream.
inline Span stream_runs(uint part) {
    constexpr uint RUNS = WIDTH / RUN, OWN = PARTS / STREAMS;
    const uint first = part / OWN * RUNS, own = part % OWN;
#if SPREAD
    return {first + own, first + RUNS, OWN};
#else
    return {first + own * RUNS / OWN, first + (own + 1) * RUNS / OWN, 1};
#endif
}

// The sum of the squares of each stream, by SIMD group.
typedef float Squares[ROWS][STREAMS][SIMDS];

#if !LATE && !NORMED && !GIVEN
inline float stream_scale(threadgroup const Squares &squares, uint row, uint stream) {
    float sum = 0.0f;
#pragma unroll
    for (uint simd = 0; simd < SIMDS; ++simd) sum += squares[row][stream][simd];
    return scale_of(sum);
}
#endif

// `low` takes RANK values for each row, `weights` and `scales` one for each of
// its streams. With LATE, `low` takes the outputs of each stream of each row
// instead, and `weights` nothing. The groups after the last output then compute
// the scales, one group for each stream of a row.
inline void down_group(device const uchar *matrix, HANDOFF const float *streams, device const float *norm,
                       HANDOFF float *low, HANDOFF float *weights, HANDOFF float *scales_out, constant Shape &shape,
                       threadgroup Partial *partial, threadgroup Squares *squares, uint group, uint simd, uint lane) {
    const uint thread_index = simd * 32 + lane;
#if LATE
    const uint products = (shape.outputs + OUTPUTS - 1) / OUTPUTS;
    if (group >= products) {
        const uint stream = group - products;
        const float sum = simd_sum(squares_of(streams + stream * WIDTH, thread_index));
        // Such a group has no products, so their memory is free.
        if (lane == 0) partial[simd / OUTPUTS][0][simd % OUTPUTS] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (thread_index > 0) return;
        float total = 0.0f;
#pragma unroll
        for (uint i = 0; i < SIMDS; ++i) total += partial[i / OUTPUTS][0][i % OUTPUTS];
        scales_out[stream] = scale_of(total);
        return;
    }
#elif !NORMED && !GIVEN
    for (uint row = 0; row < shape.rows; ++row) {
#pragma unroll
        for (uint stream = 0; stream < STREAMS; ++stream) {
            const float sum = simd_sum(squares_of(streams + (row * STREAMS + stream) * WIDTH, thread_index));
            if (lane == 0) (*squares)[row][stream][simd] = sum;
        }
    }
#endif

#if MATRIX
    const uint part = simd * 32 / OUTPUTS, first = simd * 32 % OUTPUTS;
    const uint2 at = matrix_place(lane);
    float sums[HELD];
    multiply<!NORMED>(matrix, (HANDOFF const float4 *)streams, norm, shape, shape.input_stride, group * OUTPUTS + first, stream_runs(part), at, sums);
#pragma unroll
    for (uint e = 0; e < HELD; ++e) {
        const uint2 to = sum_place(at, e);
        if (to.x < ROWS) partial[part][to.x][first + to.y] = sums[e];
    }
#else
    const uint column = thread_index % OUTPUTS, part = thread_index / OUTPUTS;
    // Past the last output, a lane repeats it and stores nothing.
    const uint stored = min(group * OUTPUTS + column, shape.outputs - 1);
    const Span runs = stream_runs(part);
    float total[ROWS];
#pragma unroll
    for (uint r = 0; r < ROWS; ++r) total[r] = 0.0f;
    for (uint run = runs.first; run < runs.last; run += runs.step) {
#if AHEAD
        const Stored at = stored_run(place(matrix, shape, stored, run), run);
#else
        const Place at = place(matrix, shape, stored, run);
#endif
        const Scales scaled = scales(at, run);
        float4 values[WORDS];
#pragma unroll
        for (uint w = 0; w < WORDS; ++w) {
            values[w] = float4(code(at, w));
#if !NORMED
            values[w] *= ((device const float4 *)norm)[run * WORDS + w];
#endif
        }
#pragma unroll
        for (uint r = 0; r < ROWS; ++r) {
            if (r >= shape.rows) break;
            HANDOFF const float4 *row = (HANDOFF const float4 *)(streams + r * shape.input_stride) + run * WORDS;
#pragma unroll
            for (uint g = 0; g < GROUPS; ++g) {
                float4 sum = 0.0f;
#pragma unroll
                for (uint w = g * GROUP; w < (g + 1) * GROUP; ++w) sum = fma(values[w], row[w], sum);
                total[r] += across(sum) * scaled.scale[g];
            }
        }
    }
#pragma unroll
    for (uint r = 0; r < ROWS; ++r) partial[part][r][column] = total[r];
#endif

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = thread_index; i < shape.rows * OUTPUTS; i += THREADS) {
        const uint row = i / OUTPUTS, output = group * OUTPUTS + i % OUTPUTS;
        if (output >= shape.outputs) continue;
#if !LATE
        float sum = 0.0f;
#endif
#pragma unroll
        for (uint stream = 0; stream < STREAMS; ++stream) {
            float own = 0.0f;
#pragma unroll
            for (uint p = 0; p < PARTS / STREAMS; ++p) own += partial[stream * (PARTS / STREAMS) + p][row][i % OUTPUTS];
#if LATE
            low[(row * STREAMS + stream) * shape.outputs + output] = own;
#elif NORMED
            sum += own;
#elif GIVEN
            sum += own * scales_out[row * STREAMS + stream];
#else
            sum += own * stream_scale(*squares, row, stream);
#endif
        }
#if !LATE
        sum /= STREAMS;
        if (output < RANK) {
            low[row * RANK + output] = silu(sum);
        } else {
            weights[row * STREAMS + output - RANK] = 2.0f * sigmoid(sum);
        }
#endif
    }
#if !LATE && !NORMED && !GIVEN
    if (group == 0 && thread_index < shape.rows * STREAMS)
        scales_out[thread_index] = stream_scale(*squares, thread_index / STREAMS, thread_index % STREAMS);
#endif
}

#ifndef WITHOUT_KERNELS
kernel void lwie_mix_down(device const uchar *matrix [[buffer(0)]],
                          device const float *streams [[buffer(1)]],
                          device const float *norm [[buffer(2)]],
                          device float *low [[buffer(3)]],
                          device float *weights [[buffer(4)]],
                          device float *scales_out [[buffer(5)]],
                          constant Shape &shape [[buffer(6)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint simd [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup Partial partial[PARTS];
#if LATE || NORMED || GIVEN
    threadgroup Squares *squares = nullptr;
#else
    threadgroup Squares sums;
    threadgroup Squares *squares = &sums;
#endif
    down_group(matrix, streams, norm, low, weights, scales_out, shape, partial, squares, group, simd, lane);
}
#endif
#endif

#ifdef MIX_UP
#if ROUNDED
inline Value as_value(float x) { return as_type<ushort>(bfloat(x)); }
#else
inline Value as_value(float x) { return x; }
#endif

// What a stream adds to a value of the mixed row.
inline float gated(HANDOFF const float *streams, device const float *norm, HANDOFF const float *scales_in,
                   uint row, uint stream, uint column, float gate) {
    const uint index = stream * WIDTH + column;
    const float value = streams[row * STREAMS * WIDTH + index] * sigmoid(gate);
#if NORMED
    return value;
#else
    return value * scales_in[row * STREAMS + stream] * norm[index];
#endif
}

// The low-rank rows, which LATE computes from the sums of each stream and its scale.
typedef float4 LowRows[ROWS][RANK / 4];

#if LATE
// The sums of output `output` of a row, or of the four from there on.
template <typename Value>
inline Value scaled_sum(HANDOFF const float *sums, HANDOFF const float *scales_in, constant Shape &shape, uint row, uint output) {
    Value sum = Value(0.0f);
#pragma unroll
    for (uint stream = 0; stream < STREAMS; ++stream)
        sum += *(HANDOFF const Value *)(sums + (row * STREAMS + stream) * shape.input_stride + output) * scales_in[row * STREAMS + stream];
    return sum / float(STREAMS);
}

inline void compute_low(HANDOFF const float *sums, HANDOFF const float *scales_in, HANDOFF float *weights,
                        constant Shape &shape, threadgroup LowRows &low, uint group, uint thread_index) {
    for (uint i = thread_index; i < shape.rows * (RANK / 4); i += THREADS) {
        const float4 sum = scaled_sum<float4>(sums, scales_in, shape, i / (RANK / 4), i % (RANK / 4) * 4);
        low[i / (RANK / 4)][i % (RANK / 4)] = sum / (1.0f + exp(-sum));
    }
    // The output mix has no weights.
    if (group == 0 && shape.input_stride == INJECT) {
        for (uint i = thread_index; i < shape.rows * STREAMS; i += THREADS)
            weights[i] = 2.0f * sigmoid(scaled_sum<float>(sums, scales_in, shape, i / STREAMS, RANK + i % STREAMS));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
#endif

#if MATRIX
#if SIMDS != 4 * PARTS || PARTS > 4
#error "A SIMD group multiplies a part of the gates of one stream"
#endif

typedef float Gates[STREAMS][ROWS][32];

inline void up_group(device const uchar *matrix, HANDOFF const float *low, HANDOFF const float *streams,
                     device const float *norm, HANDOFF const float *scales_in, device Value *output, HANDOFF float *weights,
                     constant Shape &shape, threadgroup Gates *gates, threadgroup LowRows *low_rows,
                     uint group, uint simd, uint lane) {
    const uint part = simd % PARTS, stream_of = simd / PARTS;
    const uint2 at = matrix_place(lane);
    float sums[HELD];
#if LATE
    compute_low(low, scales_in, weights, shape, *low_rows, group, simd * 32 + lane);
    threadgroup const float4 *rows = &(*low_rows)[0][0];
#else
    HANDOFF const float4 *rows = (HANDOFF const float4 *)low;
#endif
    multiply<false>(matrix, rows, norm, shape, RANK, stream_of * WIDTH + group * 32, runs_of(part, RANK), at, sums);
#pragma unroll
    for (uint e = 0; e < HELD; ++e) {
        const uint2 to = sum_place(at, e);
        if (to.x < ROWS) gates[part][stream_of][to.x][to.y] = sums[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = simd * 32 + lane; i < shape.rows * 32; i += THREADS) {
        const uint row = i / 32, column = group * 32 + i % 32;
        float sum = 0.0f;
#pragma unroll
        for (uint stream = 0; stream < STREAMS; ++stream) {
            float gate = 0.0f;
#pragma unroll
            for (uint p = 0; p < PARTS; ++p) gate += gates[p][stream][row][i % 32];
            sum += gated(streams, norm, scales_in, row, stream, column, gate);
        }
        output[row * shape.output_stride + column] = as_value(sum / STREAMS);
    }
}

#ifndef WITHOUT_KERNELS
kernel void lwie_mix_up(device const uchar *matrix [[buffer(0)]],
                        device const float *low [[buffer(1)]],
                        device const float *streams [[buffer(2)]],
                        device const float *norm [[buffer(3)]],
                        device const float *scales_in [[buffer(4)]],
                        device Value *output [[buffer(5)]],
                        device float *weights [[buffer(6)]],
                        constant Shape &shape [[buffer(7)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint simd [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup Gates gates[PARTS];
#if LATE
    threadgroup LowRows rows;
    threadgroup LowRows *low_rows = &rows;
#else
    threadgroup LowRows *low_rows = nullptr;
#endif
    up_group(matrix, low, streams, norm, scales_in, output, weights, shape, gates, low_rows, group, simd, lane);
}
#endif
#else
// The four lanes of a quad compute one value of the mixed row, a stream each.
inline void up_group(device const uchar *matrix, HANDOFF const float *low, HANDOFF const float *streams,
                     device const float *norm, HANDOFF const float *scales_in, device Value *output, HANDOFF float *weights,
                     constant Shape &shape, threadgroup LowRows *low_rows, uint group, uint quad, uint stream) {
    const uint column = group * (THREADS / STREAMS) + quad;
#if LATE
    compute_low(low, scales_in, weights, shape, *low_rows, group, quad * STREAMS + stream);
    threadgroup const float4 *rows = &(*low_rows)[0][0];
#else
    HANDOFF const float4 *rows = (HANDOFF const float4 *)low;
#endif
    float total[ROWS];
#pragma unroll
    for (uint r = 0; r < ROWS; ++r) total[r] = 0.0f;
#pragma unroll
    for (uint run = 0; run < RANK / RUN; ++run) {
#if AHEAD
        const Stored at = stored_run(place(matrix, shape, stream * WIDTH + column, run), run);
#else
        const Place at = place(matrix, shape, stream * WIDTH + column, run);
#endif
        const Scales scaled = scales(at, run);
        half4 values[WORDS];
#pragma unroll
        for (uint w = 0; w < WORDS; ++w) values[w] = code(at, w);
#pragma unroll
        for (uint r = 0; r < ROWS; ++r) {
            if (r >= shape.rows) break;
#pragma unroll
            for (uint g = 0; g < GROUPS; ++g) {
                float4 sum = 0.0f;
#pragma unroll
                for (uint w = g * GROUP; w < (g + 1) * GROUP; ++w) sum = fma(float4(values[w]), rows[r * (RANK / 4) + run * WORDS + w], sum);
                total[r] += across(sum) * scaled.scale[g];
            }
        }
    }
#pragma unroll
    for (uint r = 0; r < ROWS; ++r) {
        if (r >= shape.rows) break;
        const float sum = quad_sum(gated(streams, norm, scales_in, r, stream, column, total[r]));
        if (stream == 0) output[r * shape.output_stride + column] = as_value(sum / STREAMS);
    }
}

#ifndef WITHOUT_KERNELS
kernel void lwie_mix_up(device const uchar *matrix [[buffer(0)]],
                        device const float *low [[buffer(1)]],
                        device const float *streams [[buffer(2)]],
                        device const float *norm [[buffer(3)]],
                        device const float *scales_in [[buffer(4)]],
                        device Value *output [[buffer(5)]],
                        device float *weights [[buffer(6)]],
                        constant Shape &shape [[buffer(7)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint quad [[quadgroup_index_in_threadgroup]],
                        uint stream [[thread_index_in_quadgroup]]) {
#if LATE
    threadgroup LowRows rows;
    threadgroup LowRows *low_rows = &rows;
#else
    threadgroup LowRows *low_rows = nullptr;
#endif
    up_group(matrix, low, streams, norm, scales_in, output, weights, shape, low_rows, group, quad, stream);
}
#endif
#endif
#endif

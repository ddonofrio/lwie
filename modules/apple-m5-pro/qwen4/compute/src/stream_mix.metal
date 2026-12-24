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
//   MATRIX  as in dense_product.metal
//   NORMED  1 reads rows that a kernel has normed already, for a comparison
#ifndef NORMED
#define NORMED 0
#endif
#if FORMAT != 2 && FORMAT != 4
#error "The mixes of the trunk are Q8_0 and Q6_K"
#endif

constant constexpr uint WIDTH = 2048, RANK = 256;
constant constexpr float EPSILON = 1e-6f;

inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float silu(float x) { return x * sigmoid(x); }

#if MATRIX
// Multiplies 32 outputs from `column` on, which leaves sum e of `sums` as
// matrix_place says. The norm goes into the weights.
template <bool WITH_NORM>
inline void multiply(device const uchar *matrix, device const float *input, device const float *norm,
                     constant Shape &shape, uint column, Span runs, uint2 at, thread float (&result)[HELD]) {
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
                    row = ((device const float4 *)(input + r * shape.input_stride))[run * WORDS + s * 4 + at.x / 4];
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

#ifdef MIX_DOWN
#if PARTS % 4 != 0 || SPREAD
#error "A part takes the inputs of one stream"
#endif

// The sum of the squares of each stream, by SIMD group.
typedef float Squares[ROWS][STREAMS][SIMDS];

inline void sum_squares(device const float *streams, constant Shape &shape, threadgroup Squares &squares,
                        uint thread_index, uint simd, uint lane) {
    device const float4 *values = (device const float4 *)streams;
    for (uint row = 0; row < shape.rows; ++row) {
#pragma unroll
        for (uint stream = 0; stream < STREAMS; ++stream) {
            float sum = 0.0f;
            for (uint i = thread_index; i < WIDTH / 4; i += THREADS) {
                const float4 value = values[(row * STREAMS + stream) * (WIDTH / 4) + i];
                sum += dot(value, value);
            }
            sum = simd_sum(sum);
            if (lane == 0) squares[row][stream][simd] = sum;
        }
    }
}

inline float stream_scale(threadgroup const Squares &squares, uint row, uint stream) {
#if NORMED
    return 1.0f;
#else
    float sum = 0.0f;
#pragma unroll
    for (uint simd = 0; simd < SIMDS; ++simd) sum += squares[row][stream][simd];
    return rsqrt(sum / WIDTH + EPSILON);
#endif
}

// `low` takes RANK values for each row, `weights` and `scales` one for each of
// its streams.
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
    threadgroup Squares squares;
    const uint thread_index = simd * 32 + lane;
#if !NORMED
    sum_squares(streams, shape, squares, thread_index, simd, lane);
#endif

#if MATRIX
    const uint part = simd * 32 / OUTPUTS, first = simd * 32 % OUTPUTS;
    const uint2 at = matrix_place(lane);
    float sums[HELD];
    multiply<!NORMED>(matrix, streams, norm, shape, group * OUTPUTS + first, runs_of(part, shape.inputs), at, sums);
#pragma unroll
    for (uint e = 0; e < HELD; ++e) {
        const uint2 to = sum_place(at, e);
        if (to.x < ROWS) partial[part][to.x][first + to.y] = sums[e];
    }
#else
    const uint column = thread_index % OUTPUTS, part = thread_index / OUTPUTS;
    // Past the last output, a lane repeats it and stores nothing.
    const uint stored = min(group * OUTPUTS + column, shape.outputs - 1);
    const Span runs = runs_of(part, shape.inputs);
    float total[ROWS];
#pragma unroll
    for (uint r = 0; r < ROWS; ++r) total[r] = 0.0f;
    for (uint run = runs.first; run < runs.last; run += runs.step) {
        const Place at = place(matrix, shape, stored, run);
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
            device const float4 *row = (device const float4 *)(streams + r * shape.input_stride) + run * WORDS;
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
        float sum = 0.0f;
#pragma unroll
        for (uint stream = 0; stream < STREAMS; ++stream) {
            float own = 0.0f;
#pragma unroll
            for (uint p = 0; p < PARTS / STREAMS; ++p) own += partial[stream * (PARTS / STREAMS) + p][row][i % OUTPUTS];
            sum += own * stream_scale(squares, row, stream);
        }
        sum /= STREAMS;
        if (output < RANK) {
            low[row * RANK + output] = silu(sum);
        } else {
            weights[row * STREAMS + output - RANK] = 2.0f * sigmoid(sum);
        }
    }
    if (group == 0 && thread_index < shape.rows * STREAMS)
        scales_out[thread_index] = stream_scale(squares, thread_index / STREAMS, thread_index % STREAMS);
}
#endif

#ifdef MIX_UP
// What a stream adds to a value of the mixed row.
inline float gated(device const float *streams, device const float *norm, device const float *scales_in,
                   uint row, uint stream, uint column, float gate) {
    const uint index = stream * WIDTH + column;
    const float value = streams[row * STREAMS * WIDTH + index] * sigmoid(gate);
#if NORMED
    return value;
#else
    return value * scales_in[row * STREAMS + stream] * norm[index];
#endif
}

#if MATRIX
#if SIMDS != 4
#error "Each SIMD group multiplies the gates of one stream"
#endif

kernel void lwie_mix_up(device const uchar *matrix [[buffer(0)]],
                        device const float *low [[buffer(1)]],
                        device const float *streams [[buffer(2)]],
                        device const float *norm [[buffer(3)]],
                        device const float *scales_in [[buffer(4)]],
                        device float *output [[buffer(5)]],
                        constant Shape &shape [[buffer(6)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint simd [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float gates[STREAMS][ROWS][32];
    const uint2 at = matrix_place(lane);
    float sums[HELD];
    multiply<false>(matrix, low, norm, shape, simd * WIDTH + group * 32, {0, RANK / RUN, 1}, at, sums);
#pragma unroll
    for (uint e = 0; e < HELD; ++e) {
        const uint2 to = sum_place(at, e);
        if (to.x < ROWS) gates[simd][to.x][to.y] = sums[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = simd * 32 + lane; i < shape.rows * 32; i += THREADS) {
        const uint row = i / 32, column = group * 32 + i % 32;
        float sum = 0.0f;
#pragma unroll
        for (uint stream = 0; stream < STREAMS; ++stream)
            sum += gated(streams, norm, scales_in, row, stream, column, gates[stream][row][i % 32]);
        output[row * shape.output_stride + column] = sum / STREAMS;
    }
}
#else
// The four lanes of a quad compute one value of the mixed row, a stream each.
kernel void lwie_mix_up(device const uchar *matrix [[buffer(0)]],
                        device const float *low [[buffer(1)]],
                        device const float *streams [[buffer(2)]],
                        device const float *norm [[buffer(3)]],
                        device const float *scales_in [[buffer(4)]],
                        device float *output [[buffer(5)]],
                        constant Shape &shape [[buffer(6)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint quad [[quadgroup_index_in_threadgroup]],
                        uint stream [[thread_index_in_quadgroup]]) {
    const uint column = group * (THREADS / STREAMS) + quad;
    float total[ROWS];
#pragma unroll
    for (uint r = 0; r < ROWS; ++r) total[r] = 0.0f;
#pragma unroll
    for (uint run = 0; run < RANK / RUN; ++run) {
        const Place at = place(matrix, shape, stream * WIDTH + column, run);
        const Scales scaled = scales(at, run);
        half4 values[WORDS];
#pragma unroll
        for (uint w = 0; w < WORDS; ++w) values[w] = code(at, w);
#pragma unroll
        for (uint r = 0; r < ROWS; ++r) {
            if (r >= shape.rows) break;
            device const float4 *row = (device const float4 *)(low + r * shape.input_stride) + run * WORDS;
#pragma unroll
            for (uint g = 0; g < GROUPS; ++g) {
                float4 sum = 0.0f;
#pragma unroll
                for (uint w = g * GROUP; w < (g + 1) * GROUP; ++w) sum = fma(float4(values[w]), row[w], sum);
                total[r] += across(sum) * scaled.scale[g];
            }
        }
    }
#pragma unroll
    for (uint r = 0; r < ROWS; ++r) {
        if (r >= shape.rows) break;
        const float sum = quad_sum(gated(streams, norm, scales_in, r, stream, column, total[r]));
        if (stream == 0) output[r * shape.output_stride + column] = sum / STREAMS;
    }
}
#endif
#endif

// The first kernel of a mix, cut so that it can start before the streams are
// complete. The host compiles it after signals.metal, dense_product.metal and
// stream_mix.metal, whose macros and functions it uses.
//
// `lwie_mix_down` needs every value of a stream in every threadgroup. Here a
// threadgroup takes COLUMNS columns of the four streams for some of the outputs,
// so it needs only the threadgroups before that add into these columns. It leaves
// its sums and those of the squares in coherent memory. The last threadgroup to
// end adds them up and writes what `lwie_mix_down` writes.
//
//   COLUMNS  128, 256 or 512
//   MATRIX, SIMDS, PARTS, SPREAD and AHEAD are as in stream_mix.metal
#if PARTS % 4 != 0
#error "A part takes the inputs of one stream"
#endif

constant constexpr uint TILES_OF_STREAM = WIDTH / COLUMNS;

// ../src/early_mix.rs repeats it.
struct Early {
    Shape shape;
    uint wanted, polls;
};

// Where the sums of a tile of a stream of a row start. The square of the tile is
// after the outputs.
inline uint sums_at(uint row, uint stream, uint tile, uint outputs) {
    return ((row * STREAMS + stream) * TILES_OF_STREAM + tile) * (outputs + 4);
}

kernel void lwie_mix_early(device const uchar *matrix [[buffer(0)]],
                           device COHERENT const float *streams [[buffer(1)]],
                           device const float *norm [[buffer(2)]],
                           device float *low [[buffer(3)]],
                           device float *weights [[buffer(4)]],
                           device float *scales_out [[buffer(5)]],
                           device COHERENT float *sums_out [[buffer(6)]],
                           device Counts &counts [[buffer(7)]],
                           constant Early &early [[buffer(8)]],
                           uint group [[threadgroup_position_in_grid]],
                           uint simd [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    constant Shape &shape = early.shape;
    // The first tiles come first, as in the products that write them.
    const uint shares = (shape.outputs + OUTPUTS - 1) / OUTPUTS;
    const uint tile = group / shares, share = group % shares;
    const uint thread_index = simd * 32 + lane;
    if (thread_index == 0) {
        for (uint of = tile * COLUMNS / COUNTED; of < (tile + 1) * COLUMNS / COUNTED; ++of)
            poll(counts.streams[of], early.wanted, early.polls, counts);
    }
    see();

    threadgroup Partial partial[PARTS];
    constexpr uint RUNS = COLUMNS / RUN, OWN = PARTS / STREAMS;
    const uint part = simd * 32 / OUTPUTS;
#if MATRIX
    const uint stream_of = part / OWN, own = part % OWN;
#else
    const uint stream_of = thread_index / OUTPUTS / OWN, own = thread_index / OUTPUTS % OWN;
#endif
    const uint first_run = (stream_of * WIDTH + tile * COLUMNS) / RUN;
#if SPREAD
    const Span runs = {first_run + own, first_run + RUNS, OWN};
#else
    const Span runs = {first_run + own * RUNS / OWN, first_run + (own + 1) * RUNS / OWN, 1};
#endif

#if MATRIX
    const uint first = simd * 32 % OUTPUTS;
    const uint2 at = matrix_place(lane);
    float sums[HELD];
    multiply<true>(matrix, (device COHERENT const float4 *)streams, norm, shape, shape.input_stride, share * OUTPUTS + first, runs, at, sums);
#pragma unroll
    for (uint e = 0; e < HELD; ++e) {
        const uint2 to = sum_place(at, e);
        if (to.x < ROWS) partial[part][to.x][first + to.y] = sums[e];
    }
#else
    const uint column = thread_index % OUTPUTS;
    // Past the last output, a lane repeats it and stores nothing.
    const uint stored = min(share * OUTPUTS + column, shape.outputs - 1);
    float total[ROWS];
#pragma unroll
    for (uint r = 0; r < ROWS; ++r) total[r] = 0.0f;
    for (uint run = runs.first; run < runs.last; run += runs.step) {
#if AHEAD
        const Stored from = stored_run(place(matrix, shape, stored, run), run);
#else
        const Place from = place(matrix, shape, stored, run);
#endif
        const Scales scaled = scales(from, run);
        float4 values[WORDS];
#pragma unroll
        for (uint w = 0; w < WORDS; ++w) values[w] = float4(code(from, w)) * ((device const float4 *)norm)[run * WORDS + w];
#pragma unroll
        for (uint r = 0; r < ROWS; ++r) {
            if (r >= shape.rows) break;
            device COHERENT const float4 *row = (device COHERENT const float4 *)(streams + r * shape.input_stride) + run * WORDS;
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
    for (uint r = 0; r < ROWS; ++r) partial[thread_index / OUTPUTS][r][column] = total[r];
#endif

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = thread_index; i < shape.rows * STREAMS * OUTPUTS; i += THREADS) {
        const uint row = i / OUTPUTS / STREAMS, stream = i / OUTPUTS % STREAMS, output = share * OUTPUTS + i % OUTPUTS;
        if (output >= shape.outputs) continue;
        float sum = 0.0f;
#pragma unroll
        for (uint p = 0; p < OWN; ++p) sum += partial[stream * OWN + p][row][i % OUTPUTS];
        sums_out[sums_at(row, stream, tile, shape.outputs) + output] = sum;
    }
    // The first shares take the squares, one stream each.
    if (share < STREAMS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint row = 0; row < shape.rows; ++row) {
            device COHERENT const float4 *values =
                (device COHERENT const float4 *)(streams + (row * STREAMS + share) * WIDTH + tile * COLUMNS);
            float sum = 0.0f;
            for (uint i = thread_index; i < COLUMNS / 4; i += THREADS) sum += dot(values[i], values[i]);
            sum = simd_sum(sum);
            if (lane == 0) partial[simd / OUTPUTS][0][simd % OUTPUTS] = sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (thread_index == 0) {
                float all = 0.0f;
#pragma unroll
                for (uint s = 0; s < SIMDS; ++s) all += partial[s / OUTPUTS][0][s % OUTPUTS];
                sums_out[sums_at(row, share, tile, shape.outputs) + shape.outputs] = all;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Whether this threadgroup is the last. The count is then ready for the next mix.
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    threadgroup uint before;
    const uint groups = shares * TILES_OF_STREAM;
    if (thread_index == 0) {
        before = atomic_fetch_add_explicit(&counts.tiles, 1u, memory_order_relaxed);
        if (before == groups - 1) atomic_store_explicit(&counts.tiles, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (before != groups - 1) return;
    see();

    threadgroup float scale[ROWS * STREAMS];
    for (uint i = thread_index; i < shape.rows * STREAMS; i += THREADS) {
        float squares = 0.0f;
#pragma unroll
        for (uint t = 0; t < TILES_OF_STREAM; ++t) squares += sums_out[sums_at(i / STREAMS, i % STREAMS, t, shape.outputs) + shape.outputs];
        scales_out[i] = scale[i] = rsqrt(squares / WIDTH + EPSILON);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = thread_index; i < shape.rows * shape.outputs; i += THREADS) {
        const uint row = i / shape.outputs, output = i % shape.outputs;
        float sum = 0.0f;
#pragma unroll
        for (uint stream = 0; stream < STREAMS; ++stream) {
            float own_sum = 0.0f;
#pragma unroll
            for (uint t = 0; t < TILES_OF_STREAM; ++t) own_sum += sums_out[sums_at(row, stream, t, shape.outputs) + output];
            sum += own_sum * scale[row * STREAMS + stream];
        }
        sum /= STREAMS;
        if (output < RANK) {
            low[row * RANK + output] = silu(sum);
        } else {
            weights[row * STREAMS + output - RANK] = 2.0f * sigmoid(sum);
        }
    }
}

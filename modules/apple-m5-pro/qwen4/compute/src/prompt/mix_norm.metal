// The norm of the four streams of a mix, with the weights of the streams for the output
// of the block. The host compiles it after dense_product.metal, whose weights it decodes,
// and waiting.metal.
//
// Those weights are the last four outputs of the first matrix of the mix. The matrix
// units would spend a whole product of 32 outputs on them, and a thread has the normed
// values here anyway. It multiplies them in FP32.

constant constexpr uint LOW = 256;  // outputs before those four

struct InjectPass {
    NormPass norm;
    Shape shape;  // of the matrix
};

// The sum over the inputs from `first` on, 4 COUNT of them, for each of the four outputs.
template <uint COUNT>
inline float4 inject(device const uchar *matrix, constant Shape &shape, uint first, thread const float4 (&values)[COUNT]) {
    const uint run = first / RUN, w = first % RUN / 4;
    float4 sums = 0.0f;
#pragma unroll
    for (uint j = 0; j < HYPER; ++j) {
        const Place from = place(matrix, shape, LOW + j, run);
#if FLOATS
#pragma unroll
        for (uint i = 0; i < COUNT; ++i) sums[j] += dot(weight(from, w + i), values[i]);
#else
        const Scales scaled = scales(from, run);
        // Every thread stays inside one group of inputs with the same scale.
        const float scale = scaled.scale[w / GROUP], minimum = scaled.minimum[w / GROUP];
#pragma unroll
        for (uint i = 0; i < COUNT; ++i) sums[j] += dot(float4(code(from, w + i)) * scale - minimum, values[i]);
#endif
    }
    return sums;
}

// One group takes a row.
kernel void lwie_prompt_norm_inject(device float4 *streams [[buffer(0)]],
                                    device const float4 *waiting [[buffer(1)]],
                                    device const float *waiting_weights [[buffer(2)]],
                                    device const float4 *norm [[buffer(3)]],
                                    device bfloat4 *normed [[buffer(4)]],
                                    device float *scales_of [[buffer(5)]],
                                    device const float4 *second [[buffer(6)]],
                                    device const float *second_weights [[buffer(7)]],
                                    device const uchar *matrix [[buffer(8)]],
                                    device float4 *weights [[buffer(9)]],
                                    constant InjectPass &pass [[buffer(10)]],
                                    uint row [[threadgroup_position_in_grid]],
                                    uint thread_index [[thread_index_in_threadgroup]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint THREADS_OF_ROW = 256, OWN = WIDTH / 4 / THREADS_OF_ROW, GROUPS_OF_ROW = THREADS_OF_ROW / LANES;
    threadgroup float4 shares[GROUPS_OF_ROW];
    const uint first = thread_index * OWN;
    float4 values[HYPER][OWN], sums;
#pragma unroll
    for (uint s = 0; s < HYPER; ++s)
        sums[s] = add_waiting<OWN>({streams, waiting, second, waiting_weights, second_weights}, pass.norm, row * HYPER + s, first, values[s]);
    sums = simd_sum(sums);
    if (lane == 0) shares[simd] = sums;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 total = 0.0f;
#pragma unroll
    for (uint i = 0; i < GROUPS_OF_ROW; ++i) total += shares[i];
    const float4 scale = rsqrt(total / WIDTH + EPSILON);
    if (thread_index == 0) {
#pragma unroll
        for (uint s = 0; s < HYPER; ++s) scales_of[row * HYPER + s] = scale[s];
    }
    float4 injected = 0.0f;
#pragma unroll
    for (uint s = 0; s < HYPER; ++s) {
        const uint at = s * (WIDTH / 4) + first;
#pragma unroll
        for (uint i = 0; i < OWN; ++i) {
            values[s][i] = values[s][i] * scale[s] * norm[at + i];
            normed[row * HYPER * (WIDTH / 4) + at + i] = bfloat4(values[s][i]);
        }
        injected += inject<OWN>(matrix, pass.shape, 4 * at, values[s]);
    }
    injected = simd_sum(injected);
    // Every thread has read the totals of the streams, and the weights that waited.
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (lane == 0) shares[simd] = injected;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index != 0) return;
    total = 0.0f;
#pragma unroll
    for (uint i = 0; i < GROUPS_OF_ROW; ++i) total += shares[i];
    weights[row] = 2.0f / (1.0f + exp(-total / HYPER));
}

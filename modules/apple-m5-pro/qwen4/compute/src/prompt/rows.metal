#include <metal_stdlib>
using namespace metal;

// The steps of a prompt chunk that work on rows alone: the streams, the mixes,
// the router and the shared expert. ../../REFERENCE.md has the formulas.
//
// The output of a mixer or of the experts waits until the next mix, whose norm
// reads the streams anyway and adds it on the way.

constant constexpr uint WIDTH = 2048, STREAMS = 4, RANK = 256, INNER = 512, LANES = 32;
constant constexpr uint EXPERT_COUNT = 256, SCORES = EXPERT_COUNT + 1, USED = 8, PLACES = USED + 1;
constant constexpr float EPSILON = 1e-6f;

inline float4 sigmoid(float4 x) { return 1.0f / (1.0f + exp(-x)); }
inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

struct NormPass {
    uint adds;    // how many outputs wait to be added, up to 2
    uint stores;  // whether the streams keep them
    uint norms;   // whether the normed rows are needed
    uint count;   // streams of all the rows
};

// Adds what waits to `COUNT` vectors of a stream from `first` on, and gives the sum
// of their squares. Every kernel adds the outputs in the same steps, so a later one
// can store what an earlier one only read.
struct Added {
    device float4 *streams;
    device const float4 *waiting, *second;
    device const float *waiting_weights, *second_weights;
};

template <uint COUNT>
inline float add_waiting(Added from, constant NormPass &pass, uint stream, uint first, thread float4 (&values)[COUNT]) {
    device float4 *stored = from.streams + stream * (WIDTH / 4) + first;
    const uint row = stream / STREAMS * (WIDTH / 4) + first;
#pragma unroll
    for (uint i = 0; i < COUNT; ++i) values[i] = stored[i];
    if (pass.adds) {
        const float weight = from.waiting_weights[stream];
#pragma unroll
        for (uint i = 0; i < COUNT; ++i) values[i] = fma(float4(weight), from.waiting[row + i], values[i]);
    }
    if (pass.adds > 1) {
        const float weight = from.second_weights[stream];
#pragma unroll
        for (uint i = 0; i < COUNT; ++i) values[i] = fma(float4(weight), from.second[row + i], values[i]);
    }
    if (pass.stores) {
#pragma unroll
        for (uint i = 0; i < COUNT; ++i) stored[i] = values[i];
    }
    float sum = 0.0f;
#pragma unroll
    for (uint i = 0; i < COUNT; ++i) sum += dot(values[i], values[i]);
    return sum;
}

// One group takes one stream of a row.
kernel void lwie_prompt_norm(device float4 *streams [[buffer(0)]],
                             device const float4 *waiting [[buffer(1)]],
                             device const float *waiting_weights [[buffer(2)]],
                             device const float4 *norm [[buffer(3)]],
                             device bfloat4 *normed [[buffer(4)]],
                             device float *scales [[buffer(5)]],
                             device const float4 *second [[buffer(6)]],
                             device const float *second_weights [[buffer(7)]],
                             constant NormPass &pass [[buffer(8)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint thread_index [[thread_index_in_threadgroup]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint THREADS = 256, OWN = WIDTH / 4 / THREADS, SIMDS = THREADS / LANES;
    threadgroup float shares[SIMDS];
    const uint stream = group % STREAMS, first = thread_index * OWN;
    float4 values[OWN];
    const float sum = simd_sum(add_waiting<OWN>({streams, waiting, second, waiting_weights, second_weights}, pass, group, first, values));
    if (!pass.norms) return;
    if (lane == 0) shares[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
#pragma unroll
    for (uint i = 0; i < SIMDS; ++i) total += shares[i];
    const float scale = rsqrt(total / WIDTH + EPSILON);
    if (thread_index == 0) scales[group] = scale;
#pragma unroll
    for (uint i = 0; i < OWN; ++i)
        normed[group * (WIDTH / 4) + first + i] = bfloat4(values[i] * scale * norm[stream * (WIDTH / 4) + first + i]);
}

// The same with a whole stream for each SIMD group, which then waits for no other. It
// takes the parts of the SIMD groups above one after another and adds in their order, so
// the bits are the same.
kernel void lwie_prompt_norm_alone(device float4 *streams [[buffer(0)]],
                                   device const float4 *waiting [[buffer(1)]],
                                   device const float *waiting_weights [[buffer(2)]],
                                   device const float4 *norm [[buffer(3)]],
                                   device bfloat4 *normed [[buffer(4)]],
                                   device float *scales [[buffer(5)]],
                                   device const float4 *second [[buffer(6)]],
                                   device const float *second_weights [[buffer(7)]],
                                   constant NormPass &pass [[buffer(8)]],
                                   uint group [[threadgroup_position_in_grid]],
                                   uint simd [[simdgroup_index_in_threadgroup]],
                                   uint simds [[simdgroups_per_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint OWN = 2, TURNS = WIDTH / 4 / LANES / OWN;
    const uint own = group * simds + simd, stream = own % STREAMS;
    if (own >= pass.count) return;
    const Added from = {streams, waiting, second, waiting_weights, second_weights};
    float4 values[TURNS][OWN];
    float total = 0.0f;
#pragma unroll
    for (uint t = 0; t < TURNS; ++t) total += simd_sum(add_waiting<OWN>(from, pass, own, (t * LANES + lane) * OWN, values[t]));
    if (!pass.norms) return;
    const float scale = rsqrt(total / WIDTH + EPSILON);
    if (lane == 0) scales[own] = scale;
#pragma unroll
    for (uint t = 0; t < TURNS; ++t) {
        const uint first = (t * LANES + lane) * OWN;
#pragma unroll
        for (uint i = 0; i < OWN; ++i)
            normed[own * (WIDTH / 4) + first + i] = bfloat4(values[t][i] * scale * norm[stream * (WIDTH / 4) + first + i]);
    }
}

// Ends the first half of a mix: the low-rank row, and the weight of each stream
// for the output of the block. The mix of the head has no such weights, and then
// `outputs` has no more than the low-rank row. One group a row.
kernel void lwie_prompt_low(device const float *down [[buffer(0)]],
                            device bfloat *low [[buffer(1)]],
                            device float *weights [[buffer(2)]],
                            constant uint &outputs [[buffer(3)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint thread_index [[thread_index_in_threadgroup]]) {
    constexpr uint THREADS = 64;
    for (uint i = thread_index; i < outputs; i += THREADS) {
        const float sum = down[row * outputs + i] / STREAMS, gate = sigmoid(sum);
        if (i < RANK) {
            low[row * RANK + i] = bfloat(sum * gate);
        } else {
            weights[row * STREAMS + i - RANK] = 2.0f * gate;
        }
    }
}

// The mean of the gated streams, in FP32 for the router and in BF16 for the
// matrix units. One group a row.
kernel void lwie_prompt_mix(device const float4 *streams [[buffer(0)]],
                            device const float *scales [[buffer(1)]],
                            device const float4 *norm [[buffer(2)]],
                            device const half4 *gates [[buffer(3)]],
                            device float4 *exact [[buffer(4)]],
                            device bfloat4 *mixed [[buffer(5)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint thread_index [[thread_index_in_threadgroup]]) {
    constexpr uint THREADS = 128, VECTORS = WIDTH / 4;
    for (uint i = thread_index; i < VECTORS; i += THREADS) {
        float4 sum = 0.0f;
#pragma unroll
        for (uint stream = 0; stream < STREAMS; ++stream) {
            const uint at = stream * VECTORS + i, own = row * STREAMS * VECTORS + at;
            sum += streams[own] * scales[row * STREAMS + stream] * norm[at] * sigmoid(float4(gates[own]));
        }
        sum /= STREAMS;
        exact[row * VECTORS + i] = sum;
        mixed[row * VECTORS + i] = bfloat4(sum);
    }
}

struct RoutePass {
    uint count;    // rows
    uint first;    // the first expert of this pass, and how many it has
    uint experts;
};

// The scores of the experts in FP32, as the decode path computes them, because a
// tie broken the other way changes the experts of a row. A SIMD group multiplies
// eight rows by one expert's weights. The last place belongs to the shared expert.
// router.metal has faster forms for the other places.
kernel void lwie_prompt_route(device const float4 *router [[buffer(0)]],
                              device const float4 *shared_router [[buffer(1)]],
                              device const float4 *rows [[buffer(2)]],
                              device float *scores [[buffer(3)]],
                              constant RoutePass &pass [[buffer(4)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint simd [[simdgroup_index_in_threadgroup]],
                              uint simds [[simdgroups_per_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint TILE = 8, OWN = WIDTH / 4 / LANES;
    const uint index = group * simds + simd, first = index / pass.experts * TILE, expert = pass.first + index % pass.experts, count = pass.count;
    if (first >= count) return;
    device const float4 *weights = (expert < EXPERT_COUNT ? router + expert * (WIDTH / 4) : shared_router) + lane * OWN;
    float sums[TILE];
#pragma unroll
    for (uint r = 0; r < TILE; ++r) sums[r] = 0.0f;
    for (uint i = 0; i < OWN; ++i) {
        const float4 weight = weights[i];
#pragma unroll
        for (uint r = 0; r < TILE; ++r) {
            // Past the last row, it repeats that one and stores nothing.
            sums[r] += dot(weight, rows[min(first + r, count - 1) * (WIDTH / 4) + lane * OWN + i]);
        }
    }
#pragma unroll
    for (uint r = 0; r < TILE; ++r) {
        const float sum = simd_sum(sums[r]);
        if (lane == 0 && first + r < count) scores[(first + r) * SCORES + expert] = sum;
    }
}

// The best experts of each row, best first and the lower one of equals, and
// their weights with the one of the shared expert after them. A SIMD group a row.
kernel void lwie_prompt_choose(device const float *scores [[buffer(0)]],
                               device ushort *chosen [[buffer(1)]],
                               device float *weights [[buffer(2)]],
                               constant uint &count [[buffer(3)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint simd [[simdgroup_index_in_threadgroup]],
                               uint simds [[simdgroups_per_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint OWN = EXPERT_COUNT / LANES;
    const uint row = group * simds + simd;
    if (row >= count) return;
    float own[OWN], best_scores[USED];
#pragma unroll
    for (uint i = 0; i < OWN; ++i) own[i] = scores[row * SCORES + lane * OWN + i];
    uint taken = 0;
    for (uint k = 0; k < USED; ++k) {
        float best = -FLT_MAX;
#pragma unroll
        for (uint i = 0; i < OWN; ++i)
            if (!(taken >> i & 1)) best = max(best, own[i]);
        best = simd_max(best);
        uint first = EXPERT_COUNT - 1;  // a score that is no number leaves this one
#pragma unroll
        for (uint i = OWN; i-- > 0;)
            if (!(taken >> i & 1) && own[i] == best) first = lane * OWN + i;
        first = simd_min(first);
        if (first / OWN == lane) taken |= 1u << first % OWN;
        best_scores[k] = best;
        if (lane == 0) chosen[row * USED + k] = ushort(first);
    }
    if (lane != 0) return;
    float sum = 0.0f, own_weights[USED];
#pragma unroll
    for (uint k = 0; k < USED; ++k) sum += own_weights[k] = precise::exp(best_scores[k] - best_scores[0]);
#pragma unroll
    for (uint k = 0; k < USED; ++k) weights[row * PLACES + k] = own_weights[k] / sum;
    weights[row * PLACES + USED] = 1.0f / (1.0f + precise::exp(-scores[row * SCORES + EXPERT_COUNT]));
}

// The hidden rows of the shared expert. One group a row.
kernel void lwie_prompt_activate(device const float4 *gate [[buffer(0)]],
                                 device const float4 *up [[buffer(1)]],
                                 device bfloat4 *hidden [[buffer(2)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint thread_index [[thread_index_in_threadgroup]]) {
    const uint i = row * (INNER / 4) + thread_index;
    hidden[i] = bfloat4(gate[i] * sigmoid(gate[i]) * up[i]);
}

// Rows in BF16, for the matrix units.
kernel void lwie_prompt_round(device const float4 *input [[buffer(0)]],
                              device bfloat4 *output [[buffer(1)]],
                              uint index [[thread_position_in_grid]]) {
    output[index] = bfloat4(input[index]);
}

struct Capture {
    uint first;     // position of the first row
    uint skipped;   // rows of the chunk that are not kept
    uint captures;  // captured blocks, whose rows of a token lie together
    uint capture;   // the one of these rows
    uint places;    // tokens that the memory holds
};

// Keeps the rows that the draft reads, by position. One group a row.
kernel void lwie_prompt_capture(device const float4 *exact [[buffer(0)]],
                                device float4 *kept [[buffer(1)]],
                                constant Capture &pass [[buffer(2)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint thread_index [[thread_index_in_threadgroup]]) {
    constexpr uint THREADS = 128;
    const uint row = pass.skipped + group, place = (pass.first + row) % pass.places * pass.captures + pass.capture;
    for (uint i = thread_index; i < WIDTH / 4; i += THREADS) kept[place * (WIDTH / 4) + i] = exact[row * (WIDTH / 4) + i];
}

// Keeps the experts of the last tokens for the store. A thread copies one number.
kernel void lwie_prompt_tail(device const ushort *chosen [[buffer(0)]],
                             device ushort *tail [[buffer(1)]],
                             constant uint3 &pass [[buffer(2)]],  // numbers to skip, numbers to copy, the first place
                             uint index [[thread_position_in_grid]]) {
    if (index < pass.y) tail[pass.z + index] = chosen[pass.x + index];
}

// Moves the last nine value rows of the n-gram stage and their factors before the
// first, where the next chunk looks for them, or into a copy that is taken after
// `rows` rows. Each thread moves a channel of all, and the threads past the
// channels move the factors.
kernel void lwie_prompt_ngram_keep(device const float4 *values [[buffer(0)]],
                                   device const float4 *factors [[buffer(1)]],
                                   device float4 *to_values [[buffer(2)]],
                                   device float4 *to_factors [[buffer(3)]],
                                   constant uint &rows [[buffer(4)]],
                                   uint index [[thread_position_in_grid]]) {
    constexpr uint REACH = 9, VECTORS = WIDTH / 4, FACTORS = 2 * STREAMS / 4;
    const bool own = index < VECTORS;
    if (index >= VECTORS + FACTORS) return;
    const uint stride = own ? VECTORS : FACTORS, at = own ? index : index - VECTORS;
    device const float4 *all = own ? values : factors;
    device float4 *to = own ? to_values : to_factors;
    float4 kept[REACH];
#pragma unroll
    for (uint i = 0; i < REACH; ++i) kept[i] = all[(rows + i) * stride + at];
#pragma unroll
    for (uint i = 0; i < REACH; ++i) to[i * stride + at] = kept[i];
}

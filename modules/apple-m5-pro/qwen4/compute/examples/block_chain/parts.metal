#include <metal_stdlib>
using namespace metal;

// What the chains with more dispatches run on their own, and the stand-in for the
// steps that other tickets build. ../../src/stream_mix.metal states the formulas.
//
//   ADDS  1 the norm first adds the output of the block before into the streams

#ifndef ADDS
#define ADDS 0
#endif

constant constexpr uint WIDTH = 2048, RANK = 256, STREAMS = 4, THREADS = 256, INJECT = 260;
constant constexpr float EPSILON = 1e-6f;

inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// A group for each stream of each row.
kernel void part_norm(device float *streams [[buffer(0)]],
                      device const float *norm [[buffer(1)]],
                      device float *normed [[buffer(2)]],
                      device const float *branch [[buffer(3)]],
                      device const float *weights [[buffer(4)]],
                      uint group [[threadgroup_position_in_grid]],
                      uint simd [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sums[THREADS / 32];
    constexpr uint HELD = WIDTH / 4 / THREADS;
    const uint row = group / STREAMS, stream = group % STREAMS, thread_index = simd * 32 + lane;
    device float4 *from = (device float4 *)(streams + group * WIDTH);
    float4 values[HELD];
    float sum = 0.0f;
#pragma unroll
    for (uint i = 0; i < HELD; ++i) {
        const uint at = thread_index + i * THREADS;
        values[i] = from[at];
#if ADDS
        values[i] += ((device const float4 *)(branch + row * WIDTH))[at] * weights[row * STREAMS + stream];
        from[at] = values[i];
#endif
        sum += dot(values[i], values[i]);
    }
    sum = simd_sum(sum);
    if (lane == 0) sums[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
#pragma unroll
    for (uint i = 0; i < THREADS / 32; ++i) total += sums[i];
    const float scale = rsqrt(total / WIDTH + EPSILON);
#pragma unroll
    for (uint i = 0; i < HELD; ++i) {
        const uint at = thread_index + i * THREADS;
        ((device float4 *)(normed + group * WIDTH))[at] =
            values[i] * scale * ((device const float4 *)(norm + stream * WIDTH))[at];
    }
}

// The low-rank row and the stream weights, from a product of `outputs` outputs.
kernel void part_low(device const float *product [[buffer(0)]],
                     device float *low [[buffer(1)]],
                     device float *weights [[buffer(2)]],
                     constant uint &outputs [[buffer(3)]],
                     uint row [[threadgroup_position_in_grid]],
                     uint thread_index [[thread_index_in_threadgroup]]) {
    const float value = product[row * outputs + thread_index] / STREAMS;
    low[row * RANK + thread_index] = value * sigmoid(value);
    if (outputs == INJECT && thread_index < STREAMS)
        weights[row * STREAMS + thread_index] = 2.0f * sigmoid(product[row * outputs + RANK + thread_index] / STREAMS);
}

kernel void part_gate(device const float *normed [[buffer(0)]],
                      device const float *gates [[buffer(1)]],
                      device float *mixed [[buffer(2)]],
                      uint group [[threadgroup_position_in_grid]],
                      uint thread_index [[thread_index_in_threadgroup]]) {
    const uint row = group / (WIDTH / THREADS), column = group % (WIDTH / THREADS) * THREADS + thread_index;
    float sum = 0.0f;
#pragma unroll
    for (uint stream = 0; stream < STREAMS; ++stream) {
        const uint at = (row * STREAMS + stream) * WIDTH + column;
        sum += normed[at] * sigmoid(gates[at]);
    }
    mixed[row * WIDTH + column] = sum / STREAMS;
}

kernel void part_add(device float *streams [[buffer(0)]],
                     device const float *branch [[buffer(1)]],
                     device const float *weights [[buffer(2)]],
                     uint group [[threadgroup_position_in_grid]],
                     uint thread_index [[thread_index_in_threadgroup]]) {
    const uint row = group / (WIDTH / THREADS), column = group % (WIDTH / THREADS) * THREADS + thread_index;
    const float value = branch[row * WIDTH + column];
#pragma unroll
    for (uint stream = 0; stream < STREAMS; ++stream)
        streams[(row * STREAMS + stream) * WIDTH + column] += value * weights[row * STREAMS + stream];
}

// Reads `inputs` values of each row and writes `outputs`, a mean of them.
struct Sizes {
    uint inputs, outputs;
};
kernel void part_copy(device const float *input [[buffer(0)]],
                      device float *output [[buffer(1)]],
                      constant Sizes &sizes [[buffer(2)]],
                      uint group [[threadgroup_position_in_grid]],
                      uint thread_index [[thread_index_in_threadgroup]]) {
    const uint groups = sizes.outputs / THREADS;
    const uint row = group / groups, column = group % groups * THREADS + thread_index;
    const uint count = sizes.inputs / sizes.outputs;
    float sum = 0.0f;
    for (uint i = 0; i < count; ++i) sum += input[row * sizes.inputs + i * sizes.outputs + column];
    output[row * sizes.outputs + column] = sum / count;
}

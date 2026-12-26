#include <metal_stdlib>
using namespace metal;

// How the streams of a prompt chunk take the outputs that wait for them. The host
// compiles it before every kernel that norms the streams.

// Values and streams of a row. dense_product.metal has the name STREAMS too.
constant constexpr uint WIDTH = 2048, HYPER = 4, LANES = 32;
constant constexpr float EPSILON = 1e-6f;

struct NormPass {
    uint adds;    // how many outputs wait to be added, up to 2
    uint stores;  // whether the streams keep them
    uint norms;   // whether the normed rows are needed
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
    const uint row = stream / HYPER * (WIDTH / 4) + first;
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


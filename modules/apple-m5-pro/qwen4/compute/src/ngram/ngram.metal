#include <metal_stdlib>
using namespace metal;

// The n-gram stage. ../../REFERENCE.md has its formulas, and ../reference/blocks.rs
// is the scalar form. A slot holds the value row of a token, and for each stream
// two factors: its gate, and the scale that turns the value row into the normed
// gated row that the convolution reads. So a slot takes a quarter of the bytes
// of the four gated rows. history.rs gives the slots.
//
//   ROWS  most rows of one product
#ifndef ROWS
#define ROWS 1
#endif

constant constexpr uint WIDTH = 2048, STREAMS = 4, WIDE = WIDTH * STREAMS;
constant constexpr uint LANES = 32, TAPS = 4, MOST_ROWS = 16, GATE_SIMDS = 8;
constant constexpr float EPSILON = 1e-6f;

// The non-linear codes of IQ4_NL, as in ../decode.rs.
constant float CODES[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// One group unpacks the 16 rows of a token, and each thread a block of 32 values.
kernel void lwie_ngram_decode(device const uchar *packed [[buffer(0)]],
                              device float *embedded [[buffer(1)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint thread_index [[thread_index_in_threadgroup]]) {
    constexpr uint BLOCKS = 64, BLOCK_BYTES = 18, VALUES = 32;
    const uint index = row * BLOCKS + thread_index;
    device const uchar *block = packed + index * BLOCK_BYTES;
    const float scale = float(*(device const half *)block);
    device float *output = embedded + index * VALUES;
    for (uint i = 0; i < VALUES / 2; ++i) {
        const uchar pair = block[2 + i];
        output[i] = scale * CODES[pair & 15];
        output[i + VALUES / 2] = scale * CODES[pair >> 4];
    }
}

struct Product {
    uint first;
    uint count;
    uint outputs;   // rows of the matrix
    uint in_slots;  // whether a row goes to its slot or to its own place
};

// A BF16 matrix with 2,048 inputs. Each SIMD group multiplies four of its rows
// by all the rows of the pass, so the matrix is read once.
kernel void lwie_ngram_product(device const ushort4 *matrix [[buffer(0)]],
                               device const float4 *input [[buffer(1)]],
                               device const uint *slots [[buffer(2)]],
                               device float *output [[buffer(3)]],
                               constant Product &pass [[buffer(4)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint simd_group [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint COLUMNS = WIDTH / 4, SHARE = 4, GROUP = 16;
    const uint start = group * GROUP + simd_group * SHARE;
    for (uint line = start; line < start + SHARE; ++line) {
        float4 sums[ROWS];
        for (uint row = 0; row < ROWS; ++row) sums[row] = 0;
        for (uint column = lane; column < COLUMNS; column += LANES) {
            const float4 weights = as_type<float4>(uint4(matrix[line * COLUMNS + column]) << 16);
            for (uint row = 0; row < ROWS; ++row) {
                // A pass with fewer rows repeats its last one.
                const uint from = pass.first + min(row, pass.count - 1);
                sums[row] += weights * input[from * COLUMNS + column];
            }
        }
        for (uint row = 0; row < ROWS; ++row) {
            const float sum = simd_sum(sums[row].x + sums[row].y + sums[row].z + sums[row].w);
            if (lane == 0 && row < pass.count) {
                const uint place = pass.first + row;
                output[(pass.in_slots ? slots[place * TAPS + TAPS - 1] : place) * pass.outputs + line] = sum;
            }
        }
    }
}

// Computes the factors of a row, in one group. Two SIMD groups share a stream, and
// all eight the value row.
template <typename Factors>
inline void gate_row(device const float4 *keys, device const float4 *streams, device const float4 *key_norm,
                     device const float4 *query_norm, device const float4 *values, device const uint *slots, Factors factors,
                     uint row, uint simd_group, uint lane, uint thread_index, threadgroup float4 *shares) {
    constexpr uint THREADS = 256, GROUPS = GATE_SIMDS;
    const uint slot = slots[row * TAPS + TAPS - 1];
    // The squares of the key and the query, their product, and the square of the value.
    float4 sums = 0;
    for (uint i = thread_index; i < WIDE / 4; i += THREADS) {
        // Consecutive threads read consecutive values, and a SIMD group stays in its stream.
        const uint column = (simd_group % 2) * LANES + lane + (i / THREADS) * 2 * LANES;
        const uint at = simd_group / 2 * (WIDTH / 4) + column;
        const float4 key = keys[row * (WIDE / 4) + at], query = streams[row * (WIDE / 4) + at];
        sums.x += dot(key, key);
        sums.y += dot(query, query);
        sums.z += dot(key * key_norm[at], query * query_norm[at]);
    }
    for (uint i = thread_index; i < WIDTH / 4; i += THREADS) {
        const float4 value = values[slot * (WIDTH / 4) + i];
        sums.w += dot(value, value);
    }
    sums = simd_sum(sums);
    if (lane == 0) shares[simd_group] = sums;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane != 0 || simd_group >= STREAMS) return;

    const uint stream = simd_group;
    const float3 both = shares[2 * stream].xyz + shares[2 * stream + 1].xyz;
    float square = 0;
    for (uint i = 0; i < GROUPS; ++i) square += shares[i].w;
    const float2 means = both.xy / float(WIDTH) + EPSILON;
    const float score = both.z * rsqrt(means.x) * rsqrt(means.y) / sqrt(float(WIDTH));
    // sign(0) is 0, and the gate of a zero score is one half.
    const float gate = 1.0f / (1.0f + exp(-sign(score) * sqrt(max(abs(score), 1e-6f))));
    factors[slot * 2 * STREAMS + stream] = gate;
    factors[slot * 2 * STREAMS + STREAMS + stream] = gate * rsqrt(gate * gate * square / float(WIDTH) + EPSILON);
}

// Adds the stage into the streams of a row, in one group, eight values of each stream a thread.
template <typename Factors>
inline void add_row(device const float *values, Factors factors, device const uint4 *slots, device const half4 *convolution,
                    device const float *convolution_norm, device float *streams, uint row, uint thread_index) {
    constexpr uint THREADS = 256;
    const uint4 source = slots[row];
    for (uint i = thread_index; i < WIDTH; i += THREADS) {
        const float4 taps(values[source.x * WIDTH + i], values[source.y * WIDTH + i],
                          values[source.z * WIDTH + i], values[source.w * WIDTH + i]);
        for (uint stream = 0; stream < STREAMS; ++stream) {
            const uint4 factor = source * 2 * STREAMS + stream;
            const float4 scales(factors[factor.x + STREAMS], factors[factor.y + STREAMS],
                                factors[factor.z + STREAMS], factors[factor.w + STREAMS]);
            const uint channel = stream * WIDTH + i;
            const float sum = dot(float4(convolution[channel]), taps * scales) * convolution_norm[channel];
            // The limit keeps the exponential finite, where the result is zero anyway.
            const float silu = sum / (1.0f + exp(min(-sum, 80.0f)));
            streams[row * WIDE + channel] += taps.w * factors[factor.w] + silu;
        }
    }
}

#define GATE_ARGUMENTS                                     \
    device const float4 *keys [[buffer(0)]],               \
    device const float4 *streams [[buffer(1)]],            \
    device const float4 *key_norm [[buffer(2)]],           \
    device const float4 *query_norm [[buffer(3)]],         \
    device const float4 *values [[buffer(4)]],             \
    device const uint *slots [[buffer(5)]],                \
    uint row [[threadgroup_position_in_grid]],             \
    uint simd_group [[simdgroup_index_in_threadgroup]],    \
    uint lane [[thread_index_in_simdgroup]],               \
    uint thread_index [[thread_index_in_threadgroup]]

kernel void lwie_ngram_gate(device float *factors [[buffer(6)]], GATE_ARGUMENTS) {
    threadgroup float4 shares[GATE_SIMDS];
    gate_row(keys, streams, key_norm, query_norm, values, slots, factors, row, simd_group, lane, thread_index, shares);
}

kernel void lwie_ngram_add(device const float *values [[buffer(0)]],
                           device const float *factors [[buffer(1)]],
                           device const uint4 *slots [[buffer(2)]],
                           device const half4 *convolution [[buffer(3)]],
                           device const float *convolution_norm [[buffer(4)]],
                           device float *streams [[buffer(5)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint thread_index [[thread_index_in_threadgroup]]) {
    add_row(values, factors, slots, convolution, convolution_norm, streams, row, thread_index);
}

inline bool names(uint4 taps, uint slot) { return taps.x == slot || taps.y == slot || taps.z == slot || taps.w == slot; }

// Both steps in one dispatch. A row reads the factors of its taps, which can be
// other rows of the pass. So each group counts its row for the rows that read it,
// and the group that brings the last factors of a row adds that row. Nothing waits
// in a loop. A row counts itself, so its streams change only after its own gate.
kernel void lwie_ngram_gate_add(GATE_ARGUMENTS,
                                device coherent(device) float *factors [[buffer(6)]],
                                device const half4 *convolution [[buffer(7)]],
                                device const float *convolution_norm [[buffer(8)]],
                                device atomic_uint *arrived [[buffer(9)]],
                                constant uint &rows [[buffer(10)]]) {
    threadgroup float4 shares[GATE_SIMDS];
    threadgroup uint complete[MOST_ROWS];
    gate_row(keys, streams, key_norm, query_norm, values, slots, factors, row, simd_group, lane, thread_index, shares);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (thread_index < rows) {
        // Two rows of a pass have two slots, and a row names a slot once.
        const uint4 taps = ((device const uint4 *)slots)[thread_index];
        uint needed = 0;
        for (uint other = 0; other < rows; ++other) needed += names(taps, slots[other * TAPS + TAPS - 1]) ? 1 : 0;
        bool last = false;
        if (names(taps, slots[row * TAPS + TAPS - 1])) {
            last = atomic_fetch_add_explicit(&arrived[thread_index], 1u, memory_order_relaxed) == needed - 1;
            if (last) atomic_store_explicit(&arrived[thread_index], 0u, memory_order_relaxed);
        }
        complete[thread_index] = last;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint one = 0; one < rows; ++one) {
        if (complete[one])
            add_row((device const float *)values, factors, (device const uint4 *)slots, convolution, convolution_norm,
                    (device float *)streams, one, thread_index);
    }
}

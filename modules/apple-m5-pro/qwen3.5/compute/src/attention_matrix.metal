#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Decode attention over a long FP16 cache on the GPU's matrix hardware,
// parallel over the keys. 16 query heads, 4 K/V heads, 256 channels, the
// unchanged [token][kv head][channel] cache.
//
// Kernel A (lwie_attention_matrix_<M>) splits the table into spans of SPAN
// positions at the absolute positions SPAN * s. One threadgroup reads one
// span of one K/V head once for every query row of the launch: its M rows
// (row = position * 4 + head in the group, M = 8, 16 or 32 for up to 2, 4
// or 8 positions) walk the span in products of KEYS keys. Per product the
// scores are S = Q K^T (M x KEYS x 256), then a per-row softmax update in
// base 2 with a lazy reference maximum, then O += P V (M x 256 x KEYS).
// Kernel B (lwie_attention_matrix_merge) merges a row's span partials in
// the fixed order s = 0, 1, ... and applies the output gate; when a row's
// context fits one span, kernel A finalizes it and B skips it.
//
// Precision: the cache is read as stored (FP16). The queries are rounded to
// FP16 (as the reference engine's vector kernel does); every product
// accumulates in FP32. With LWIE_ATTENTION_MATRIX_SPLIT set, each softmax
// weight is carried as two FP16 numbers (hi + lo, about 22 significant
// bits) and the value product runs twice; otherwise the weight is rounded to
// FP16. The softmax, the partials, the merge and the gate are FP32.
//
// Row r of a launch sees params.tokens + r positions: key j is visible iff
// j < params.tokens + r. A key after a row's own position gets weight 0
// exactly; keys at or after params.tokens + params.rows - 1 are outside the
// tensors' extents and never read. A row's result depends only on its own
// visible length and on M, never on params.rows.

#ifndef LWIE_ATTENTION_SPAN
#error "The host defines LWIE_ATTENTION_SPAN"
#endif
#ifndef LWIE_ATTENTION_MATRIX_SPLIT
#define LWIE_ATTENTION_MATRIX_SPLIT 0
#endif

constant constexpr uint SPAN = LWIE_ATTENTION_SPAN;
constant constexpr uint KEYS = 64;
constant constexpr uint HEAD = 256;
constant constexpr uint THREADS = 128;
constant constexpr uint RECORD = 260;
static_assert(SPAN % KEYS == 0 && SPAN >= KEYS, "SPAN must be a multiple of KEYS");
// Finite stand-in for minus infinity: the library compiles with fast math.
constant constexpr float LOWEST = -3.0e38f;
// A row keeps its reference maximum until a score exceeds it by LAZY (base
// 2), so every weight stays at most 2^LAZY and O is rescaled rarely.
constant constexpr float LAZY = 8.0f;

struct MatrixParams {
    uint tokens;
    uint rows;
};

inline uint span_count(uint visible) { return (visible + SPAN - 1) / SPAN; }

// Partial of (row, span, head) in a buffer laid out [row][span][head].
inline uint matrix_record(constant MatrixParams &params, uint row, uint span, uint head) {
    const uint stride = span_count(params.tokens + params.rows - 1);
    return ((row * stride + span) * 16 + head) * RECORD;
}

// Sums a thread's weights in an order that M does not change: four keys in
// turn, then neighbours in pairs, which the SIMD group continues between threads.
template <uint N>
inline float ordered_sum(thread const float (&e)[N]) {
#pragma METAL fp math_mode(safe)
    float l[N / 4];
    #pragma unroll
    for (uint i = 0; i < N / 4; ++i) l[i] = ((e[4 * i] + e[4 * i + 1]) + e[4 * i + 2]) + e[4 * i + 3];
    #pragma unroll
    for (uint n = N / 4; n > 1; n /= 2) {
        #pragma unroll
        for (uint i = 0; i < n / 2; ++i) l[i] = l[2 * i] + l[2 * i + 1];
    }
    return l[0];
}

// Launch span_count(tokens + rows - 1) * 4 groups of 128 threads.
template <uint M>
inline void attention_matrix(
    device const float *query_gate, device const half *keys, device const half *values,
    device float *output, device float *partials, constant MatrixParams &params,
    uint group, uint t, threadgroup half *qs, threadgroup float *scores, threadgroup half *weights,
    threadgroup float *stats, threadgroup uint *rescaled
) {
    constexpr uint SPLIT = THREADS / M;  // threads per query row
    constexpr uint COLS = KEYS / SPLIT;  // keys per thread in the softmax
    static_assert(THREADS % M == 0 && KEYS % SPLIT == 0 && SPLIT <= 32, "softmax split");
    const uint kv = group % 4, span = group / 4;
    const uint live = params.rows;
    const uint end = params.tokens + live - 1;  // keys visible to the last row
    const uint first = span * SPAN;
    const uint stop = min(first + SPAN, end);
    threadgroup float *maximum = stats, *sum = stats + M, *scale = stats + 2 * M;

    for (uint i = t; i < M * HEAD / 4; i += THREADS) {
        const uint row = i / (HEAD / 4), col = i % (HEAD / 4) * 4;
        const uint position = row / 4, head = kv * 4 + row % 4;
        float4 q = 0.0f;
        if (position < live) q = *(device const float4 *)(query_gate + position * 8192 + head * 512 + col);
        *(threadgroup half4 *)(qs + row * HEAD + col) = half4(q);
    }
    if (t < M) { maximum[t] = LOWEST; sum[t] = 0.0f; }
    if (t == 0) { rescaled[0] = 0; rescaled[1] = 0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#if LWIE_ATTENTION_MATRIX_SPLIT
    // hi and lo weights of a row share that row's score storage.
    constexpr uint WEIGHT_STRIDE = 2 * KEYS;
#else
    constexpr uint WEIGHT_STRIDE = KEYS;
#endif
    auto Q = tensor(qs, dextents<int, 2>(HEAD, M), array<int, 2>{1, HEAD});
    auto K = tensor((device half *)keys + kv * HEAD, dextents<int, 2>(HEAD, end), array<int, 2>{1, 1024});
    auto V = tensor((device half *)values + kv * HEAD, dextents<int, 2>(HEAD, end), array<int, 2>{1, 1024});
    auto S = tensor(scores, dextents<int, 2>(KEYS, M), array<int, 2>{1, KEYS});
    auto P = tensor(weights, dextents<int, 2>(KEYS, M), array<int, 2>{1, WEIGHT_STRIDE});
#if LWIE_ATTENTION_MATRIX_SPLIT
    auto Plo = tensor(weights + KEYS, dextents<int, 2>(KEYS, M), array<int, 2>{1, WEIGHT_STRIDE});
#endif
    matmul2d<matmul2d_descriptor(M, KEYS, HEAD, false, true, false), execution_simdgroups<THREADS / 32>> qk;
    matmul2d<matmul2d_descriptor(M, HEAD, KEYS, false, false, false,
                                 matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<THREADS / 32>> pv;
    auto O = pv.template get_destination_cooperative_tensor<decltype(P), decltype(V), float>();
    #pragma unroll
    for (uint16_t i = 0; i < O.get_capacity(); ++i) {
        if (O.is_valid_element(i)) O[i] = 0.0f;
    }

    const uint row = t / SPLIT, part = t % SPLIT;
    // Keys this row sees end before `own`.
    const uint own = params.tokens + min(row / 4, live - 1);
    const float to_base2 = 0.0625f * M_LOG2E_F;
    uint chunk = 0;
    for (uint key0 = first; key0 < stop; key0 += KEYS, ++chunk) {
        auto Kc = K.slice(0, key0);
        qk.run(Q, Kc, S);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s[COLS], e[COLS];
        float m = LOWEST;
        #pragma unroll
        for (uint j = 0; j < COLS; ++j) {
            const uint col = part * COLS + j;
            const bool seen = key0 + col < own;
            s[j] = seen ? scores[row * KEYS + col] * to_base2 : LOWEST;
            m = max(m, s[j]);
        }
        #pragma unroll
        for (uint k = 1; k < SPLIT; k <<= 1) m = max(m, simd_shuffle_xor(m, k));
        const float old = maximum[row];
        const float next = m > old + LAZY ? m : old;
        float l;
#if LWIE_ATTENTION_MATRIX_SPLIT
        // The row's scores are all in registers before its weights overwrite them.
        simdgroup_barrier(mem_flags::mem_threadgroup);
#endif
        #pragma unroll
        for (uint j = 0; j < COLS; ++j) {
            const uint col = part * COLS + j;
            e[j] = key0 + col < own ? exp2(s[j] - next) : 0.0f;
            const half hi = half(e[j]);
            weights[row * WEIGHT_STRIDE + col] = hi;
#if LWIE_ATTENTION_MATRIX_SPLIT
            weights[row * WEIGHT_STRIDE + KEYS + col] = half(e[j] - float(hi));
#endif
        }
        l = ordered_sum(e);
        #pragma unroll
        for (uint k = 1; k < SPLIT; k <<= 1) l += simd_shuffle_xor(l, k);
        if (t == 0) rescaled[(chunk + 1) & 1] = 0;
        if (part == 0) {
            const float keep = exp2(old - next);
            maximum[row] = next;
            sum[row] = fma(sum[row], keep, l);
            scale[row] = keep;
            if (next != old) rescaled[chunk & 1] = 1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (rescaled[chunk & 1]) {
            #pragma unroll
            for (uint16_t i = 0; i < O.get_capacity(); ++i) {
                if (O.is_valid_element(i)) O[i] *= scale[O.get_multidimensional_index(i)[1]];
            }
        }
        auto Vc = V.slice(0, key0);
        pv.run(P, Vc, O);
#if LWIE_ATTENTION_MATRIX_SPLIT
        pv.run(Plo, Vc, O);
        // The next scores overwrite these weights.
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    }

    #pragma unroll
    for (uint16_t i = 0; i < O.get_capacity(); ++i) {
        if (!O.is_valid_element(i)) continue;
        const auto at = O.get_multidimensional_index(i);
        const uint col = at[0], r = at[1], position = r / 4, head = kv * 4 + r % 4;
        if (position >= live) continue;
        const uint visible = params.tokens + position;
        if (first >= visible) continue;  // the row does not reach this span
        if (span_count(visible) == 1) {
            const float gate = query_gate[position * 8192 + head * 512 + HEAD + col];
            output[position * 4096 + head * HEAD + col] = (O[i] / sum[r]) / (1.0f + exp(-gate));
        } else {
            partials[matrix_record(params, position, span, head) + col] = O[i];
        }
    }
    if (t < M) {
        const uint position = t / 4, head = kv * 4 + t % 4;
        const uint visible = params.tokens + position;
        if (position < live && first < visible && span_count(visible) > 1) {
            device float *record = partials + matrix_record(params, position, span, head);
            record[256] = maximum[t];
            record[257] = sum[t];
        }
    }
}

// Split weights share each row's score storage (see the simdgroup barrier
// above); rounded weights need their own, as the next product's scores are
// written while other SIMD groups may still read them.
#if LWIE_ATTENTION_MATRIX_SPLIT
#define LWIE_MATRIX_WEIGHTS(M) threadgroup half *weights = (threadgroup half *)scores;
#else
#define LWIE_MATRIX_WEIGHTS(M) threadgroup half weights[M * KEYS];
#endif

#define LWIE_ATTENTION_MATRIX(M) \
kernel void lwie_attention_matrix_##M( \
    device const float *query_gate [[buffer(0)]], device const half *keys [[buffer(1)]], \
    device const half *values [[buffer(2)]], device float *output [[buffer(3)]], \
    device float *partials [[buffer(4)]], constant MatrixParams &params [[buffer(5)]], \
    uint group [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) { \
    threadgroup half qs[M * HEAD]; \
    threadgroup float scores[M * KEYS]; \
    LWIE_MATRIX_WEIGHTS(M) \
    threadgroup float stats[3 * M]; \
    threadgroup uint rescaled[2]; \
    attention_matrix<M>(query_gate, keys, values, output, partials, params, group, t, qs, scores, weights, \
        stats, rescaled); \
}

LWIE_ATTENTION_MATRIX(8)
LWIE_ATTENTION_MATRIX(16)
LWIE_ATTENTION_MATRIX(32)

// Launch rows * 16 groups of 64 threads; each thread owns four channels.
kernel void lwie_attention_matrix_merge(
    device const float *query_gate [[buffer(0)]], device const float *partials [[buffer(1)]],
    device float *output [[buffer(2)]], constant MatrixParams &params [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]], uint lane [[thread_position_in_threadgroup]]
) {
    const uint head = group % 16;
    const uint row = group / 16;
    const uint spans = span_count(params.tokens + row);
    if (spans == 1) return;
    const uint step = 16 * RECORD;
    device const float *first = partials + matrix_record(params, row, 0, head);
    float maximum = LOWEST;
    for (uint s = 0; s < spans; ++s) maximum = max(maximum, first[s * step + 256]);
    float4 weighted = float4(0.0f);
    float normalizer = 0.0f;
    for (uint s = 0; s < spans; ++s) {
        device const float *record = first + s * step;
        const float w = exp2(record[256] - maximum);
        weighted = fma(float4(w), reinterpret_cast<device const float4 *>(record)[lane], weighted);
        normalizer = fma(w, record[257], normalizer);
    }
    const float4 gate = reinterpret_cast<device const float4 *>(query_gate + row * 8192 + head * 512 + 256)[lane];
    reinterpret_cast<device float4 *>(output + row * 4096 + head * 256)[lane] =
        (weighted / normalizer) / (1.0f + exp(-gate));
}

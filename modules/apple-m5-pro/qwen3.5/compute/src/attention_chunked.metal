#include <metal_stdlib>
using namespace metal;

// Chunked single-query attention for 16 query heads, 4 K/V heads and 256
// channels, over the unchanged [token][kv head][channel] cache.
//
// Kernel A (lwie_attention_chunks[_f16]) splits the visible context into
// chunks that start at the absolute positions CHUNK * c, whatever the
// context length. One threadgroup reads one chunk of one K/V head once for
// its four query heads, computes the scores in the legacy kernels' exact
// order, then a per-chunk softmax and value accumulation per head. Kernel B
// (lwie_attention_merge) merges the chunk partials of a query row in the
// fixed order c = 0, 1, ... with log-sum-exp and applies the output gate.
// When a row's context fits one chunk, kernel A finalizes it and B skips it.
//
// The query row is an explicit dimension: params.rows consecutive rows of
// query/gate (8,192 floats each) and output (4,096 floats each), where row r
// sees params.tokens + r positions. Each row's result depends only on its own
// visible length, never on params.rows.

#ifndef LWIE_ATTENTION_CHUNK
#error "The host defines LWIE_ATTENTION_CHUNK"
#endif

constant constexpr uint CHUNK = LWIE_ATTENTION_CHUNK;
static_assert(CHUNK % 32 == 0 && CHUNK >= 32 && CHUNK <= 256, "CHUNK must be a multiple of 32 in [32, 256]");
// One partial: 256 unnormalized outputs, the chunk maximum and its sum.
constant constexpr uint RECORD = 260;

struct ChunkedParams {
    uint tokens;
    uint rows;
};

inline uint chunk_count(uint visible) { return (visible + CHUNK - 1) / CHUNK; }

// Partial of (row, chunk, head) in a buffer laid out [row][chunk][head].
inline uint record_index(constant ChunkedParams &params, uint row, uint chunk, uint head) {
    const uint stride = chunk_count(params.tokens + params.rows - 1);
    return ((row * stride + chunk) * 16 + head) * RECORD;
}

// Launch rows * chunk_count(tokens + rows - 1) * 4 groups of 128 threads.
template <typename T>
inline void attention_chunk(
    device const float *query_gate, device const T *keys, device const T *values,
    device float *output, device float *partials, constant ChunkedParams &params,
#ifdef LWIE_ATTENTION_TRACE_SCORES
    device float *trace,
#endif
    threadgroup float *scores, uint group, uint slice, uint lane
) {
    const uint kv = group % 4;
    const uint rest = group / 4;
    const uint row = rest % params.rows;
    const uint chunk = rest / params.rows;
    const uint visible = params.tokens + row;
    const uint first = chunk * CHUNK;
    // Uniform for the whole threadgroup, so no barrier is skipped by a part of it.
    if (first >= visible) return;
    const uint count = min(CHUNK, visible - first);
    device const float *row_query = query_gate + row * 8192;

    float q[4][8];
    for (uint h = 0; h < 4; ++h) {
        for (uint part = 0; part < 8; ++part) {
            q[h][part] = row_query[(kv * 4 + h) * 512 + lane + 32 * part];
        }
    }

    // Scores: SIMD group `slice` takes a quarter of the chunk for all four
    // heads. Each score is the legacy chain: 8 FMAs in channel-part order,
    // simd_sum, then the 1/16 scale.
    constexpr uint PER_SIMD = CHUNK / 4;
    for (uint i = 0; i < PER_SIMD; ++i) {
        const uint local = slice * PER_SIMD + i;
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#ifdef LWIE_ATTENTION_PROBE_NO_SCORES
        // Diagnostic only (timing fixture): no K read, no score arithmetic.
        if (false) {
#else
        if (local < count) {
#endif
            const ulong base = ulong(first + local) * 1024 + kv * 256 + lane;
            float k[8];
            for (uint part = 0; part < 8; ++part) k[part] = float(keys[base + part * 32]);
            for (uint h = 0; h < 4; ++h) {
                float product = 0.0f;
                for (uint part = 0; part < 8; ++part) product = fma(q[h][part], k[part], product);
                s[h] = simd_sum(product) * 0.0625f;
            }
        }
        if (lane == 0) {
            for (uint h = 0; h < 4; ++h) scores[h * CHUNK + local] = s[h];
#ifdef LWIE_ATTENTION_TRACE_SCORES
            if (local < count) {
                for (uint h = 0; h < 4; ++h) trace[(row * 16 + kv * 4 + h) * 8192 + first + local] = s[h];
            }
#endif
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // From here SIMD group `slice` touches only its own head's scores.
    const uint head = kv * 4 + slice;
    threadgroup float *own = scores + slice * CHUNK;
    constexpr uint PER_LANE = CHUNK / 32;
    float maximum = -FLT_MAX;
    for (uint j = 0; j < PER_LANE; ++j) {
        const uint local = lane + 32 * j;
        if (local < count) maximum = max(maximum, own[local]);
    }
    maximum = simd_max(maximum);
    float sum = 0.0f;
    for (uint j = 0; j < PER_LANE; ++j) {
        const uint local = lane + 32 * j;
        const float p = local < count ? exp(own[local] - maximum) : 0.0f;
        own[local] = p;
        sum += p;
    }
    const float normalizer = simd_sum(sum);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float weighted[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#ifdef LWIE_ATTENTION_PROBE_NO_VALUES
    // Diagnostic only (timing fixture): no V read, no value accumulation.
    for (uint local = 0; local < 0; ++local) {
#else
    for (uint local = 0; local < count; ++local) {
#endif
        const float p = own[local];
        const ulong base = ulong(first + local) * 1024 + kv * 256 + lane;
        for (uint part = 0; part < 8; ++part) {
            weighted[part] = fma(float(values[base + part * 32]), p, weighted[part]);
        }
    }

    if (chunk_count(visible) == 1) {
        for (uint part = 0; part < 8; ++part) {
            const uint col = lane + part * 32;
            const float gate = row_query[head * 512 + 256 + col];
            output[row * 4096 + head * 256 + col] = (weighted[part] / normalizer) / (1.0f + exp(-gate));
        }
        return;
    }
    device float *record = partials + record_index(params, row, chunk, head);
    for (uint part = 0; part < 8; ++part) record[lane + 32 * part] = weighted[part];
    if (lane == 0) {
        record[256] = maximum;
        record[257] = normalizer;
    }
}

kernel void lwie_attention_chunks(
    device const float *query_gate [[buffer(0)]], device const float *keys [[buffer(1)]],
    device const float *values [[buffer(2)]], device float *output [[buffer(3)]],
    device float *partials [[buffer(4)]], constant ChunkedParams &params [[buffer(5)]],
#ifdef LWIE_ATTENTION_TRACE_SCORES
    device float *trace [[buffer(6)]],
#endif
    uint group [[threadgroup_position_in_grid]], uint slice [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float scores[4 * CHUNK];
    attention_chunk<float>(query_gate, keys, values, output, partials, params,
#ifdef LWIE_ATTENTION_TRACE_SCORES
        trace,
#endif
        scores, group, slice, lane);
}

kernel void lwie_attention_chunks_f16(
    device const float *query_gate [[buffer(0)]], device const half *keys [[buffer(1)]],
    device const half *values [[buffer(2)]], device float *output [[buffer(3)]],
    device float *partials [[buffer(4)]], constant ChunkedParams &params [[buffer(5)]],
#ifdef LWIE_ATTENTION_TRACE_SCORES
    device float *trace [[buffer(6)]],
#endif
    uint group [[threadgroup_position_in_grid]], uint slice [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float scores[4 * CHUNK];
    attention_chunk<half>(query_gate, keys, values, output, partials, params,
#ifdef LWIE_ATTENTION_TRACE_SCORES
        trace,
#endif
        scores, group, slice, lane);
}

// Launch rows * 16 groups of 64 threads; each thread owns four channels.
kernel void lwie_attention_merge(
    device const float *query_gate [[buffer(0)]], device const float *partials [[buffer(1)]],
    device float *output [[buffer(2)]], constant ChunkedParams &params [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]], uint lane [[thread_position_in_threadgroup]]
) {
    const uint head = group % 16;
    const uint row = group / 16;
    const uint chunks = chunk_count(params.tokens + row);
    if (chunks == 1) return;
    const uint step = 16 * RECORD;
    device const float *first = partials + record_index(params, row, 0, head);
    float maximum = -FLT_MAX;
    for (uint c = 0; c < chunks; ++c) maximum = max(maximum, first[c * step + 256]);
    float4 weighted = float4(0.0f);
    float normalizer = 0.0f;
    for (uint c = 0; c < chunks; ++c) {
        device const float *record = first + c * step;
        const float w = exp(record[256] - maximum);
        weighted = fma(float4(w), reinterpret_cast<device const float4 *>(record)[lane], weighted);
        normalizer = fma(w, record[257], normalizer);
    }
    const float4 gate = reinterpret_cast<device const float4 *>(query_gate + row * 8192 + head * 512 + 256)[lane];
    reinterpret_cast<device float4 *>(output + row * 4096 + head * 256)[lane] =
        (weighted / normalizer) / (1.0f + exp(-gate));
}

// The split reader: the same floating-point operations in the same order as
// kernels A and B above, so every output is bit-identical to theirs, with
// the work spread differently.
//
// Kernel A' (lwie_attention_chunks_split[_f16]): the scores and the softmax
// are kernel A's. For the values, SIMD group `slice` owns channels
// 64 * slice .. 64 * slice + 63 of all four heads instead of all 256
// channels of one head, so each V row of the chunk is read once per
// threadgroup, not once per SIMD group; lane l owns the adjacent channels
// 64 * slice + 2l and + 1 and reads them in one load. Every (head, channel)
// accumulator still takes fma(v, p, acc) over the chunk's positions in
// order, as kernel A does.
//
// Kernel B' (lwie_attention_merge_split): rows * 16 * MERGE_SPLIT groups of
// 256 / MERGE_SPLIT threads, one thread per channel. The maximum over the
// chunks is order-free; each chunk's weight exp(m_c - maximum) and sum are
// staged in threadgroup memory by all threads, then each channel and the
// normalizer take kernel B's fma chain over c = 0, 1, ... in order, reading
// the chunk records several at a time so that the loads overlap. Contexts of
// more than MERGE_MAX_CHUNKS chunks use kernel B.

// Kernel A' packed (lwie_attention_chunks_split_f16_packed) stores the
// scores and weights as [position][head] in place of [head][position]. A
// lane of the value loop then reads the weights of its four heads in one
// load. Every sum keeps its terms and their order.

constant constexpr uint MERGE_MAX_CHUNKS = 2048;
constant constexpr uint MERGE_SPLIT = 4;
constant constexpr uint MERGE_THREADS = 256 / MERGE_SPLIT;

// Place of the score of head h at a position of the chunk.
template <bool PACKED>
inline uint score_index(uint h, uint local) { return PACKED ? local * 4 + h : h * CHUNK + local; }

// With PACKED, `scores` starts at a multiple of 16 bytes.
template <typename T, bool PACKED = false>
inline void attention_chunk_split(
    device const float *query_gate, device const T *keys, device const T *values,
    device float *output, device float *partials, constant ChunkedParams &params,
    threadgroup float *scores, threadgroup float *stats, uint group, uint slice, uint lane
) {
    const uint kv = group % 4;
    const uint rest = group / 4;
    const uint row = rest % params.rows;
    const uint chunk = rest / params.rows;
    const uint visible = params.tokens + row;
    const uint first = chunk * CHUNK;
    if (first >= visible) return;
    const uint count = min(CHUNK, visible - first);
    device const float *row_query = query_gate + row * 8192;

    float q[4][8];
    for (uint h = 0; h < 4; ++h) {
        for (uint part = 0; part < 8; ++part) {
            q[h][part] = row_query[(kv * 4 + h) * 512 + lane + 32 * part];
        }
    }
    constexpr uint PER_SIMD = CHUNK / 4;
    for (uint i = 0; i < PER_SIMD; ++i) {
        const uint local = slice * PER_SIMD + i;
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (local < count) {
            const ulong base = ulong(first + local) * 1024 + kv * 256 + lane;
            float k[8];
            for (uint part = 0; part < 8; ++part) k[part] = float(keys[base + part * 32]);
            for (uint h = 0; h < 4; ++h) {
                float product = 0.0f;
                for (uint part = 0; part < 8; ++part) product = fma(q[h][part], k[part], product);
                s[h] = simd_sum(product) * 0.0625f;
            }
        }
        if (lane == 0) {
            for (uint h = 0; h < 4; ++h) scores[score_index<PACKED>(h, local)] = s[h];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint head = kv * 4 + slice;
    constexpr uint PER_LANE = CHUNK / 32;
    float maximum = -FLT_MAX;
    for (uint j = 0; j < PER_LANE; ++j) {
        const uint local = lane + 32 * j;
        if (local < count) maximum = max(maximum, scores[score_index<PACKED>(slice, local)]);
    }
    maximum = simd_max(maximum);
    float sum = 0.0f;
    for (uint j = 0; j < PER_LANE; ++j) {
        const uint local = lane + 32 * j;
        const float p = local < count ? exp(scores[score_index<PACKED>(slice, local)] - maximum) : 0.0f;
        scores[score_index<PACKED>(slice, local)] = p;
        sum += p;
    }
    const float normalizer = simd_sum(sum);
    if (lane == 0) stats[slice] = normalizer;
    // Every SIMD group now reads all four heads' weights.
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint channel = 64 * slice + 2 * lane;
    float weighted[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
    device const vec<T, 2> *rows_v = reinterpret_cast<device const vec<T, 2> *>(values + ulong(first) * 1024 + kv * 256 + channel);
    threadgroup const float4 *packed = reinterpret_cast<threadgroup const float4 *>(scores);
    constexpr uint BATCH = 8;
    uint local = 0;
    for (; local + BATCH <= count; local += BATCH) {
        vec<T, 2> v[BATCH];
        for (uint b = 0; b < BATCH; ++b) v[b] = rows_v[(local + b) * 512];
        for (uint b = 0; b < BATCH; ++b) {
            const float v0 = float(v[b].x), v1 = float(v[b].y);
            const float4 weights = PACKED ? packed[local + b] : float4(0.0f);
            for (uint h = 0; h < 4; ++h) {
                const float p = PACKED ? weights[h] : scores[h * CHUNK + local + b];
                weighted[h][0] = fma(v0, p, weighted[h][0]);
                weighted[h][1] = fma(v1, p, weighted[h][1]);
            }
        }
    }
    for (; local < count; ++local) {
        const vec<T, 2> v = rows_v[local * 512];
        const float v0 = float(v.x), v1 = float(v.y);
        const float4 weights = PACKED ? packed[local] : float4(0.0f);
        for (uint h = 0; h < 4; ++h) {
            const float p = PACKED ? weights[h] : scores[h * CHUNK + local];
            weighted[h][0] = fma(v0, p, weighted[h][0]);
            weighted[h][1] = fma(v1, p, weighted[h][1]);
        }
    }

    if (chunk_count(visible) == 1) {
        for (uint h = 0; h < 4; ++h) {
            const uint out_head = kv * 4 + h;
            for (uint j = 0; j < 2; ++j) {
                const uint col = channel + j;
                const float gate = row_query[out_head * 512 + 256 + col];
                output[row * 4096 + out_head * 256 + col] = (weighted[h][j] / stats[h]) / (1.0f + exp(-gate));
            }
        }
        return;
    }
    for (uint h = 0; h < 4; ++h) {
        device float *record = partials + record_index(params, row, chunk, kv * 4 + h);
        record[channel] = weighted[h][0];
        record[channel + 1] = weighted[h][1];
    }
    if (lane == 0) {
        device float *record = partials + record_index(params, row, chunk, head);
        record[256] = maximum;
        record[257] = normalizer;
    }
}

kernel void lwie_attention_chunks_split(
    device const float *query_gate [[buffer(0)]], device const float *keys [[buffer(1)]],
    device const float *values [[buffer(2)]], device float *output [[buffer(3)]],
    device float *partials [[buffer(4)]], constant ChunkedParams &params [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]], uint slice [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float scores[4 * CHUNK];
    threadgroup float stats[4];
    attention_chunk_split<float>(query_gate, keys, values, output, partials, params, scores, stats, group, slice, lane);
}

kernel void lwie_attention_chunks_split_f16(
    device const float *query_gate [[buffer(0)]], device const half *keys [[buffer(1)]],
    device const half *values [[buffer(2)]], device float *output [[buffer(3)]],
    device float *partials [[buffer(4)]], constant ChunkedParams &params [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]], uint slice [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float scores[4 * CHUNK];
    threadgroup float stats[4];
    attention_chunk_split<half>(query_gate, keys, values, output, partials, params, scores, stats, group, slice, lane);
}

kernel void lwie_attention_chunks_split_f16_packed(
    device const float *query_gate [[buffer(0)]], device const half *keys [[buffer(1)]],
    device const half *values [[buffer(2)]], device float *output [[buffer(3)]],
    device float *partials [[buffer(4)]], constant ChunkedParams &params [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]], uint slice [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // float4 gives the alignment that the packed load needs.
    threadgroup float4 scores[CHUNK];
    threadgroup float stats[4];
    attention_chunk_split<half, true>(query_gate, keys, values, output, partials, params,
        reinterpret_cast<threadgroup float *>(scores), stats, group, slice, lane);
}

// Launch rows * 16 * MERGE_SPLIT groups of MERGE_THREADS threads.
inline void attention_merge_split(
    device const float *query_gate, device const float *partials, device float *output,
    constant ChunkedParams &params, uint group, uint tid, uint simd, uint lane,
    threadgroup float *weights, threadgroup float *sums, threadgroup float *shared
) {
    const uint part = group % MERGE_SPLIT;
    const uint head = (group / MERGE_SPLIT) % 16;
    const uint row = group / (MERGE_SPLIT * 16);
    const uint chunks = chunk_count(params.tokens + row);
    if (chunks == 1) return;
    const uint step = 16 * RECORD;
    device const float *first = partials + record_index(params, row, 0, head);
    float maximum = -FLT_MAX;
    for (uint c = tid; c < chunks; c += MERGE_THREADS) maximum = max(maximum, first[c * step + 256]);
    maximum = simd_max(maximum);
    if (lane == 0) shared[simd] = maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maximum = shared[0];
    for (uint s = 1; s < MERGE_THREADS / 32; ++s) maximum = max(maximum, shared[s]);
    for (uint c = tid; c < chunks; c += MERGE_THREADS) {
        weights[c] = exp(first[c * step + 256] - maximum);
        sums[c] = first[c * step + 257];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float normalizer = 0.0f;
        for (uint c = 0; c < chunks; ++c) normalizer = fma(weights[c], sums[c], normalizer);
        shared[MERGE_THREADS / 32] = normalizer;
    }
    const uint col = part * MERGE_THREADS + tid;
    device const float *column = first + col;
    float weighted = 0.0f;
    constexpr uint BATCH = 16;
    uint c = 0;
    for (; c + BATCH <= chunks; c += BATCH) {
        float r[BATCH];
        for (uint b = 0; b < BATCH; ++b) r[b] = column[(c + b) * step];
        for (uint b = 0; b < BATCH; ++b) weighted = fma(weights[c + b], r[b], weighted);
    }
    for (; c < chunks; ++c) weighted = fma(weights[c], column[c * step], weighted);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float normalizer = shared[MERGE_THREADS / 32];
    const float gate = query_gate[row * 8192 + head * 512 + 256 + col];
    output[row * 4096 + head * 256 + col] = (weighted / normalizer) / (1.0f + exp(-gate));
}


kernel void lwie_attention_merge_split(
    device const float *query_gate [[buffer(0)]], device const float *partials [[buffer(1)]],
    device float *output [[buffer(2)]], constant ChunkedParams &params [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float weights[MERGE_MAX_CHUNKS];
    threadgroup float sums[MERGE_MAX_CHUNKS];
    threadgroup float shared[MERGE_THREADS / 32 + 1];
    attention_merge_split(query_gate, partials, output, params, group, tid, simd, lane, weights, sums, shared);
}

struct PairedChunkedParams {
    ChunkedParams first;
    ChunkedParams second;
};

kernel void lwie_attention_chunks_split_f16_pair(
    device const float *query [[buffer(0)]], device const half *keys0 [[buffer(1)]],
    device const half *values0 [[buffer(2)]], device const half *keys1 [[buffer(3)]],
    device const half *values1 [[buffer(4)]], device float *output [[buffer(5)]],
    device float *partials [[buffer(6)]], constant PairedChunkedParams &pair [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]], uint slice [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint chunks0 = chunk_count(pair.first.tokens);
    const uint local = group / 4;
    const uint seq = local >= chunks0;
    const uint chunk = local - seq * chunks0;
    constant ChunkedParams &params = seq == 0 ? pair.first : pair.second;
    const uint kv = group % 4;
    const uint row_offset = seq * chunks0 * 16 * RECORD;
    threadgroup float scores[4 * CHUNK];
    threadgroup float stats[4];
    attention_chunk_split<half>(query + seq * 8192, seq == 0 ? keys0 : keys1, seq == 0 ? values0 : values1,
        output + seq * 4096, partials + row_offset, params, scores, stats, chunk * 4 + kv, slice, lane);
}

kernel void lwie_attention_merge_split_pair(
    device const float *query [[buffer(0)]], device const float *partials [[buffer(1)]],
    device float *output [[buffer(2)]], constant PairedChunkedParams &pair [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint seq = group / (16 * MERGE_SPLIT);
    constant ChunkedParams &params = seq == 0 ? pair.first : pair.second;
    threadgroup float weights[MERGE_MAX_CHUNKS];
    threadgroup float sums[MERGE_MAX_CHUNKS];
    threadgroup float shared[MERGE_THREADS / 32 + 1];
    attention_merge_split(query + seq * 8192, partials + seq * chunk_count(pair.first.tokens) * 16 * RECORD,
        output + seq * 4096, params, group % (16 * MERGE_SPLIT), tid, simd, lane, weights, sums, shared);
}

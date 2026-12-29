// Compiled after attention_chunked.metal, whose CHUNK, RECORD, ChunkedParams,
// chunk_count and record_index it uses.
//
// The joint reader: lwie_attention_chunks_split_f16 for all the rows of a
// launch in one threadgroup. A group reads its chunk of its K/V head once and
// computes every row from that read. Each (row, head) keeps the split
// reader's operations in the split reader's order, and writes the same
// partial to the same place, so lwie_attention_merge_split follows unchanged
// and every output keeps its bits.
//
// ROWS is the most rows an entry takes, a constant so that the rows'
// accumulators stay in registers. params.rows may be lower. The first row
// sees more than one chunk (params.tokens > CHUNK), so every row merges.
// Launch chunk_count(tokens + rows - 1) * 4 groups of 128 threads.
template <uint ROWS>
inline void attention_chunk_rows(
    device const float *query_gate, device const half *keys, device const half *values,
    device float *partials, constant ChunkedParams &params,
    threadgroup float *scores, uint group, uint slice, uint lane
) {
    const uint kv = group % 4;
    const uint chunk = group / 4;
    const uint first = chunk * CHUNK;
    const uint rows = params.rows;
    // Positions of this chunk that the last row sees: no row reads past them.
    const uint most = min(CHUNK, params.tokens + rows - 1 - first);
    // Row r sees `seen + r` of them, or none when that is not positive.
    const int seen = int(params.tokens) - int(first);

    constexpr uint PER_SIMD = CHUNK / 4;
    half k[PER_SIMD][8];
    #pragma unroll
    for (uint i = 0; i < PER_SIMD; ++i) {
        const uint local = slice * PER_SIMD + i;
        const ulong base = ulong(first + local) * 1024 + kv * 256 + lane;
        #pragma unroll
        for (uint part = 0; part < 8; ++part) k[i][part] = local < most ? keys[base + part * 32] : 0.0h;
    }
    #pragma unroll
    for (uint row = 0; row < ROWS; ++row) {
        // Uniform for the whole threadgroup, as every condition on a row's count.
        if (row >= rows || seen + int(row) <= 0) continue;
        const uint count = min(CHUNK, uint(seen + int(row)));
        device const float *row_query = query_gate + row * 8192 + kv * 2048 + lane;
        float q[4][8];
        #pragma unroll
        for (uint h = 0; h < 4; ++h) {
            #pragma unroll
            for (uint part = 0; part < 8; ++part) q[h][part] = row_query[h * 512 + 32 * part];
        }
        #pragma unroll
        for (uint i = 0; i < PER_SIMD; ++i) {
            const uint local = slice * PER_SIMD + i;
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (local < count) {
                #pragma unroll
                for (uint h = 0; h < 4; ++h) {
                    float product = 0.0f;
                    #pragma unroll
                    for (uint part = 0; part < 8; ++part) product = fma(q[h][part], float(k[i][part]), product);
                    s[h] = simd_sum(product) * 0.0625f;
                }
            }
            if (lane == 0) {
                for (uint h = 0; h < 4; ++h) scores[(row * 4 + h) * CHUNK + local] = s[h];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // SIMD group `slice` turns the scores of its head into weights, row by row.
    constexpr uint PER_LANE = CHUNK / 32;
    #pragma unroll
    for (uint row = 0; row < ROWS; ++row) {
        if (row >= rows || seen + int(row) <= 0) continue;
        const uint count = min(CHUNK, uint(seen + int(row)));
        threadgroup float *own = scores + (row * 4 + slice) * CHUNK;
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
        if (lane == 0) {
            device float *record = partials + record_index(params, row, chunk, kv * 4 + slice);
            record[256] = maximum;
            record[257] = normalizer;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Lane l of SIMD group `slice` owns channels 64 * slice + 2l and + 1 of
    // the four heads of every row.
    const uint channel = 64 * slice + 2 * lane;
    float2 weighted[ROWS][4];
    #pragma unroll
    for (uint row = 0; row < ROWS; ++row) {
        #pragma unroll
        for (uint h = 0; h < 4; ++h) weighted[row][h] = float2(0.0f);
    }
    device const half2 *rows_v = reinterpret_cast<device const half2 *>(values + ulong(first) * 1024 + kv * 256 + channel);
    constexpr uint BATCH = 8;
    uint local = 0;
    // Positions that every row sees, several at a time so that the loads overlap.
    const uint common = uint(clamp(seen, 0, int(CHUNK)));
    for (; local + BATCH <= common; local += BATCH) {
        half2 v[BATCH];
        #pragma unroll
        for (uint b = 0; b < BATCH; ++b) v[b] = rows_v[(local + b) * 512];
        #pragma unroll
        for (uint row = 0; row < ROWS; ++row) {
            if (row >= rows) continue;
            #pragma unroll
            for (uint b = 0; b < BATCH; ++b) {
                #pragma unroll
                for (uint h = 0; h < 4; ++h) {
                    const float p = scores[(row * 4 + h) * CHUNK + local + b];
                    weighted[row][h] = fma(float2(v[b]), float2(p), weighted[row][h]);
                }
            }
        }
    }
    // The rest, where a row stops at its own position.
    for (; local < most; ++local) {
        const float2 v = float2(rows_v[local * 512]);
        #pragma unroll
        for (uint row = 0; row < ROWS; ++row) {
            if (row >= rows || int(local) >= seen + int(row)) continue;
            #pragma unroll
            for (uint h = 0; h < 4; ++h) {
                const float p = scores[(row * 4 + h) * CHUNK + local];
                weighted[row][h] = fma(v, float2(p), weighted[row][h]);
            }
        }
    }
    #pragma unroll
    for (uint row = 0; row < ROWS; ++row) {
        if (row >= rows || seen + int(row) <= 0) continue;
        #pragma unroll
        for (uint h = 0; h < 4; ++h) {
            device float *record = partials + record_index(params, row, chunk, kv * 4 + h);
            record[channel] = weighted[row][h].x;
            record[channel + 1] = weighted[row][h].y;
        }
    }
}

// The bindings are those of the chunked readers. Buffer 3, their output for
// contexts of one chunk, is not used here.
#define LWIE_ATTENTION_ROWS(ROWS) \
kernel void lwie_attention_chunks_rows_##ROWS( \
    device const float *query_gate [[buffer(0)]], device const half *keys [[buffer(1)]], \
    device const half *values [[buffer(2)]], device float *partials [[buffer(4)]], \
    constant ChunkedParams &params [[buffer(5)]], \
    uint group [[threadgroup_position_in_grid]], uint slice [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup float scores[ROWS * 4 * CHUNK]; \
    attention_chunk_rows<ROWS>(query_gate, keys, values, partials, params, scores, group, slice, lane); \
}
LWIE_ATTENTION_ROWS(2)
LWIE_ATTENTION_ROWS(4)
LWIE_ATTENTION_ROWS(5)
LWIE_ATTENTION_ROWS(6)
LWIE_ATTENTION_ROWS(8)

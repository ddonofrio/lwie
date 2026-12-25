// The recurrent step for the rows of a prompt chunk. The host compiles it after
// ../recurrent.metal and updates the state with the same operations in the same
// order: a prompt leaves the state that the decode path would leave, bit for bit,
// from the same products.
//
// The rows form one chain and all are kept. So the state stays in registers from
// the first row of the chunk to the last, and nothing goes to the tape but the raw
// rows of the last three tokens, which the taps of the next rows read.

struct Chunk {
    uint rows;
    uint empty;     // whether the state is still the empty one
    uint last[3];   // places on the tape of the three tokens before, or NOTHING
};

// For each row: the product of query and key for each key head, then the decays
// and the betas of the value heads.
constant constexpr uint FACTORS = KEY_HEADS + 2 * HEADS;

// The four rows that the taps of a row of the chunk read.
inline Taps chunk_taps(device const float *tape, device const float *projected, constant Chunk &chunk, uint row) {
    Taps taps;
    for (uint tap = 0; tap < 4; ++tap) {
        const uint before = 3 - tap;
        const uint place = row >= before ? 0 : chunk.last[row + tap];
        taps.none[tap] = place == NOTHING;
        taps.source[tap] = row >= before ? projected + (row - before) * PROJECTED : tape + place % PLACES * RAW;
    }
    return taps;
}

// The part of a normed query or key that a lane holds.
inline float4 unit(float4 x) { return x * precise::rsqrt(simd_sum(dot(x, x)) + EPSILON); }

// The values and the gates of the value heads of a key head, for one row.
inline void keep_values(thread const Taps &taps, device const float *gates, device const float4 *convolution,
                        device const float *a, device const float *bias, device float *values, device float *factors,
                        uint key_head, uint lane) {
    for (uint head = key_head; head < HEADS; head += KEY_HEADS) {
        const uint value_at = head * HEAD + 4 * lane;
        keep(values + value_at, taps.at(2 * KEYS + value_at, convolution));
        if (lane == 0) {
            const float x = gates[HEADS + head] + bias[head];
            factors[KEY_HEADS + head] = exponential(softplus(x) * a[head]);
            factors[KEY_HEADS + HEADS + head] = 1.0f / (1.0f + exponential(-gates[head]));
        }
    }
}

// The convolution and the norm. A SIMD group takes one key head of a row, with its
// two value heads.
kernel void lwie_prompt_recurrent_inputs(device const float *tape [[buffer(0)]],
                                         device const float *projected [[buffer(1)]],
                                         device const float *gates [[buffer(2)]],
                                         device const float4 *convolution [[buffer(3)]],
                                         device const float *a [[buffer(4)]],
                                         device const float *bias [[buffer(5)]],
                                         device float *queries [[buffer(6)]],
                                         device float *keys [[buffer(7)]],
                                         device float *values [[buffer(8)]],
                                         device float *factors [[buffer(9)]],
                                         constant Chunk &chunk [[buffer(10)]],
                                         uint group [[threadgroup_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group / KEY_HEADS, key_head = group % KEY_HEADS, channel = 4 * lane;
    const Taps taps = chunk_taps(tape, projected, chunk, row);
    const uint query_at = key_head * HEAD + channel;
    const float4 query = unit(taps.at(query_at, convolution)), key = unit(taps.at(KEYS + query_at, convolution));
    const float cross = simd_sum(dot(query, key));
    keep(queries + row * KEYS + query_at, query);
    keep(keys + row * KEYS + query_at, key);
    device float *own = factors + row * FACTORS;
    if (lane == 0) own[key_head] = cross;
    keep_values(taps, gates + row * 2 * HEADS, convolution, a, bias, values + row * VALUES, own, key_head, lane);
}

// Walks one value head through the chunk. Each value gives way to the output of
// its row. The grid is a threadgroup of 16 SIMD groups for each head.
kernel void lwie_prompt_recurrent_scan(device float *states [[buffer(0)]],
                                       device const float *queries [[buffer(1)]],
                                       device const float *keys [[buffer(2)]],
                                       device float *values [[buffer(3)]],
                                       device const float *factors [[buffer(4)]],
                                       constant Chunk &chunk [[buffer(5)]],
                                       uint head [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint quarter = lane % 4, dimension = 8 * simd + lane / 4, key_head = head % KEY_HEADS;
    device float4 *stored = (device float4 *)states + (head * HEAD + dimension) * HEAD / 4 + quarter;
    Part state;
    for (uint j = 0; j < VECTORS; ++j) state.columns[j] = chunk.empty ? float4(0.0f) : stored[4 * j];
    for (uint row = 0; row < chunk.rows; ++row) {
        const uint at = row * KEYS + key_head * HEAD;
        device const float4 *key = (device const float4 *)(keys + at) + quarter;
        device const float4 *query = (device const float4 *)(queries + at) + quarter;
        device float *line = values + row * VALUES + head * HEAD + dimension;
        device const float *own = factors + row * FACTORS;
        const float cross = own[key_head], decay = own[KEY_HEADS + head], beta = own[KEY_HEADS + HEADS + head];
        float4 key_sum = 0.0f, query_sum = 0.0f;
        for (uint j = 0; j < VECTORS; ++j) {
            key_sum = fma(state.columns[j], key[4 * j], key_sum);
            query_sum = fma(state.columns[j], query[4 * j], query_sum);
        }
        const float2 products = across(float2(total(key_sum), total(query_sum)));
        const float delta = change(products.x, *line, decay, beta);
        simdgroup_barrier(mem_flags::mem_device);
        if (quarter == 0) *line = fma(decay, products.y, delta * cross);
        advance(state, key, decay, delta);
    }
    for (uint j = 0; j < VECTORS; ++j) stored[4 * j] = state.columns[j];
}

// The norm and the gate of each output row, a SIMD group for each value head.
kernel void lwie_prompt_recurrent_outputs(device const float *lines [[buffer(0)]],
                                          device const float *projected [[buffer(1)]],
                                          device const float *norm [[buffer(2)]],
                                          device bfloat4 *output [[buffer(3)]],
                                          uint group [[threadgroup_position_in_grid]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group / HEADS, at = group % HEADS * HEAD + 4 * lane;
    const float4 x = load(lines + row * VALUES + at) * ROOT;
    const float scale = precise::rsqrt(simd_sum(dot(x, x)) / float(HEAD) + EPSILON);
    const float4 gate = sigmoid(load(projected + row * PROJECTED + RAW + at));
    output[(row * VALUES + at) / 4] = bfloat4(x * scale * load(norm + 4 * lane) * gate);
}

// Puts the raw rows of the last three tokens in the first three places of `to`,
// the oldest first: of the tape itself, or of a copy that is taken after `rows`
// rows. Each thread moves its own channels.
kernel void lwie_prompt_recurrent_keep(device const float *tape [[buffer(0)]],
                                       device const float *projected [[buffer(1)]],
                                       device float *to [[buffer(2)]],
                                       constant Chunk &chunk [[buffer(3)]],
                                       uint index [[thread_position_in_grid]]) {
    const uint channel = 4 * index;
    float4 kept[3];
    for (uint i = 0; i < 3; ++i) {
        const uint from = chunk.rows + i;  // counted from the three tokens before the chunk
        if (from >= 3) {
            kept[i] = load(projected + (from - 3) * PROJECTED + channel);
        } else {
            kept[i] = chunk.last[from] == NOTHING ? float4(0.0f) : load(tape + chunk.last[from] * RAW + channel);
        }
    }
    for (uint i = 0; i < 3; ++i) keep(to + i * RAW + channel, kept[i]);
}

// Copies the recurrent state of a block.
kernel void lwie_prompt_copy(device const uint4 *from [[buffer(0)]],
                             device uint4 *to [[buffer(1)]],
                             uint index [[thread_position_in_grid]]) {
    to[index] = from[index];
}

// The recurrent step of a prompt chunk with the operations of recurrent.metal, and so
// the same bits, laid out so that a thread reads less. The host compiles it after
// recurrent.metal.
//
//   PAIRED  1 gives a SIMD group the two value heads that share its keys, 0 one of them
//
// A product of a state row with a key is 16 sums over every sixteenth column, then
// joined in pairs. There each thread takes four of the sums of one state row. Here it
// takes one of the sums of four rows, or of eight with PAIRED. So it needs eight values
// of a key and eight of a query instead of 32 of each, and they stay in registers until
// the update. A SIMD group meets no other one.
#ifndef PAIRED
#define PAIRED 0
#endif

// SIMD groups of a threadgroup, and the rows that one of them takes of the inputs and
// of the outputs.
constant constexpr uint CROWD = 8, INPUT_ROWS = 16, OUTPUT_ROWS = 8;
constant constexpr uint SUMS = 16, SHARED = PAIRED + 1;

// `queries_and_keys` has for each row, key head and sum its eight values of the key and
// then of the query. `factors` has for each row the product of query and key of each
// key head, then the decay and the beta of each value head.

// Four channels of the raw rows, with their weights in the four taps.
struct Channels {
    float4 weights[4];
    float4 rows[4];  // the oldest first
    uint channel;

    // Leaves the place of the newest row free.
    void open(device const float *tape, device const float *projected, device const float4 *convolution,
              constant Chunk &chunk, uint row, uint from) {
        channel = from;
        for (uint tap = 0; tap < 4; ++tap) {
            weights[tap] = float4(convolution[channel][tap], convolution[channel + 1][tap],
                                  convolution[channel + 2][tap], convolution[channel + 3][tap]);
        }
        const Taps taps = chunk_taps(tape, projected, chunk, row);
        for (uint tap = 0; tap < 3; ++tap) rows[tap + 1] = taps.none[tap] ? 0.0f : load(taps.source[tap] + channel);
    }

    // The next row, after the convolution and silu.
    float4 next(device const float *projected, uint row) {
        for (uint tap = 0; tap < 3; ++tap) rows[tap] = rows[tap + 1];
        rows[3] = load(projected + row * PROJECTED + channel);
        float4 sum = 0.0f;
        for (uint tap = 0; tap < 4; ++tap) sum += weights[tap] * rows[tap];
        return sum * sigmoid(sum);
    }
};

// A SIMD group takes one key head of 16 rows, with its two value heads. The grid is
// 16 parts for every 16 rows, 8 parts to a threadgroup.
kernel void lwie_prompt_sums_inputs(device const float *tape [[buffer(0)]],
                                    device const float *projected [[buffer(1)]],
                                    device const float *gates [[buffer(2)]],
                                    device const float4 *convolution [[buffer(3)]],
                                    device const float *a [[buffer(4)]],
                                    device const float *bias [[buffer(5)]],
                                    device float *queries_and_keys [[buffer(6)]],
                                    device float *values [[buffer(7)]],
                                    device float *factors [[buffer(8)]],
                                    constant Chunk &chunk [[buffer(9)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const uint part = group * CROWD + simd, key_head = part % KEY_HEADS, first = part / KEY_HEADS * INPUT_ROWS;
    const uint end = min(first + INPUT_ROWS, chunk.rows), at = key_head * HEAD + 4 * lane;
    if (first >= end) return;
    {
        Channels queries, keys;
        queries.open(tape, projected, convolution, chunk, first, at);
        keys.open(tape, projected, convolution, chunk, first, KEYS + at);
        for (uint row = first; row < end; ++row) {
            const float4 query = unit(queries.next(projected, row)), key = unit(keys.next(projected, row));
            const float cross = simd_sum(dot(query, key));
            if (lane == 0) factors[row * FACTORS + key_head] = cross;
            device float *own = queries_and_keys + ((row * KEY_HEADS + key_head) * SUMS + lane % 4 * 4) * 2 * VECTORS + lane / 4;
            for (uint i = 0; i < 4; ++i) {
                own[i * 2 * VECTORS] = key[i];
                own[i * 2 * VECTORS + VECTORS] = query[i];
            }
        }
    }
    for (uint head = key_head; head < HEADS; head += KEY_HEADS) {
        Channels own;
        own.open(tape, projected, convolution, chunk, first, 2 * KEYS + head * HEAD + 4 * lane);
        for (uint row = first; row < end; ++row) keep(values + row * VALUES + head * HEAD + 4 * lane, own.next(projected, row));
    }
    // Each lane takes the gates of one value head of one row.
    const uint row = first + lane / 2, head = key_head + lane % 2 * KEY_HEADS;
    if (row < end) {
        const float x = gates[row * 2 * HEADS + HEADS + head] + bias[head];
        device float *own = factors + row * FACTORS + KEY_HEADS + 2 * head;
        own[0] = exponential(softplus(x) * a[head]);
        own[1] = 1.0f / (1.0f + exponential(-gates[row * 2 * HEADS + head]));
    }
}

// Walks eight rows of the state of a value head, or of two, through the chunk. The
// grid is 16 parts for every value head, or for every key head with PAIRED, 8 parts
// to a threadgroup.
kernel void lwie_prompt_sums_scan(device float *states [[buffer(0)]],
                                  device const float4 *queries_and_keys [[buffer(1)]],
                                  device float *values [[buffer(2)]],
                                  device const float *factors [[buffer(3)]],
                                  constant Chunk &chunk [[buffer(4)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint simd [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const uint part = group * CROWD + simd, first_head = part / 16, key_head = first_head % KEY_HEADS;
    const uint sum = lane % SUMS, set = lane - sum, first = part % 16 * 8 + set / 4;
    // Each value of a vector belongs to one of four state rows.
    float4 state[SHARED][VECTORS];
    for (uint i = 0; i < SHARED; ++i) {
        device const float *stored = states + ((first_head + i * KEY_HEADS) * HEAD + first) * HEAD + sum;
        for (uint j = 0; j < VECTORS; ++j) {
            state[i][j] = chunk.empty ? float4(0.0f)
                : float4(stored[SUMS * j], stored[HEAD + SUMS * j], stored[2 * HEAD + SUMS * j], stored[3 * HEAD + SUMS * j]);
        }
    }
    const bool second = (lane & 1) != 0, third = (lane & 2) != 0;
    const uint own = PAIRED ? sum / 4 % 2 : 0;  // the head whose products this lane ends with
    const bool ends = sum < 4 * SHARED;
    const uint own_line = (first_head + own * KEY_HEADS) * HEAD + first + sum % 4;
    for (uint row = 0; row < chunk.rows; ++row) {
        device const float4 *read = queries_and_keys + ((row * KEY_HEADS + key_head) * SUMS + sum) * 4;
        const float4 key[2] = {read[0], read[1]}, query[2] = {read[2], read[3]};
        device const float *all = factors + row * FACTORS;
        const float cross = all[key_head];
        float2 gates[SHARED];  // decay and beta
        for (uint i = 0; i < SHARED; ++i) gates[i] = *(device const float2 *)(all + KEY_HEADS + 2 * (first_head + i * KEY_HEADS));

        // With the key and with the query. Each join halves the state rows of a lane,
        // until lane `i` of a set has row `i`.
        float2 joined[SHARED];
        for (uint i = 0; i < SHARED; ++i) {
            float4 key_sum = 0.0f, query_sum = 0.0f;
            for (uint j = 0; j < VECTORS; ++j) {
                key_sum = fma(state[i][j], key[j / 4][j % 4], key_sum);
                query_sum = fma(state[i][j], query[j / 4][j % 4], query_sum);
            }
            const float4 even(key_sum.x, key_sum.z, query_sum.x, query_sum.z);
            const float4 odd(key_sum.y, key_sum.w, query_sum.y, query_sum.w);
            const float4 two = (second ? odd : even) + simd_shuffle_xor(second ? even : odd, 1);
            const float2 low(two.x, two.z), high(two.y, two.w);
            joined[i] = (third ? high : low) + simd_shuffle_xor(third ? low : high, 2);
        }
#if PAIRED
        float2 products = own ? joined[1] : joined[0];
        products += simd_shuffle_xor(own ? joined[0] : joined[1], 4);
#else
        float2 products = joined[0];
        products += simd_shuffle_xor(products, 4);
#endif
        products += simd_shuffle_xor(products, 8);

        // One lane reads a value and writes the output in its place.
        float delta = 0.0f;
        if (ends) {
            device float *line = values + row * VALUES + own_line;
            const float decay = gates[own].x;
            delta = change(products.x, *line, decay, gates[own].y);
            *line = fma(decay, products.y, delta * cross);
        }
        for (uint i = 0; i < SHARED; ++i) {
            const uint from = set + 4 * i;
            const float4 deltas(simd_shuffle(delta, from), simd_shuffle(delta, from + 1),
                                simd_shuffle(delta, from + 2), simd_shuffle(delta, from + 3));
            for (uint j = 0; j < VECTORS; ++j) state[i][j] = fma(state[i][j], gates[i].x, deltas * key[j / 4][j % 4]);
        }
    }
    for (uint i = 0; i < SHARED; ++i) {
        device float *stored = states + ((first_head + i * KEY_HEADS) * HEAD + first) * HEAD + sum;
        for (uint j = 0; j < VECTORS; ++j) {
            for (uint k = 0; k < 4; ++k) stored[k * HEAD + SUMS * j] = state[i][j][k];
        }
    }
}

// The norm and the gate of the output rows. A SIMD group takes one value head of eight
// rows. The grid is 32 parts for every eight rows, 8 parts to a threadgroup.
kernel void lwie_prompt_sums_outputs(device const float *lines [[buffer(0)]],
                                     device const float *projected [[buffer(1)]],
                                     device const float *norm [[buffer(2)]],
                                     device bfloat4 *output [[buffer(3)]],
                                     constant Chunk &chunk [[buffer(4)]],
                                     uint group [[threadgroup_position_in_grid]],
                                     uint simd [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const uint part = group * CROWD + simd, first = part / HEADS * OUTPUT_ROWS, at = part % HEADS * HEAD + 4 * lane;
    const uint end = min(first + OUTPUT_ROWS, chunk.rows);
    const float4 weight = load(norm + 4 * lane);
    for (uint row = first; row < end; ++row) {
        const float4 x = load(lines + row * VALUES + at) * ROOT;
        const float scale = precise::rsqrt(simd_sum(dot(x, x)) / float(HEAD) + EPSILON);
        const float4 gate = sigmoid(load(projected + row * PROJECTED + RAW + at));
        output[(row * VALUES + at) / 4] = bfloat4(x * scale * weight * gate);
    }
}

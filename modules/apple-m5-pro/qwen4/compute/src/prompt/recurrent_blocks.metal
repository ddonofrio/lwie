// The recurrent state over a prompt chunk in blocks of 16 rows, in the matrix units.
// The host compiles it after recurrent.metal. state.rs has the formulas and the same
// operations for the processor.
//
// The matrix units multiply no FP32. So an operand enters as two FP16 parts, the
// value and what that rounding left, after a power of two has brought its row to the
// top of FP16's range. The product of the two small parts is under the last place of
// a sum, and left out. A SIMD group keeps 16 rows of a head's state in the sums of the
// products that update it, and meets no other group.
//
//   SHORT  1 keeps the keys, the queries, the values and what the rows read in BF16,
//          and takes the products of the chunk in BF16. A key is then one operand, and
//          every stage moves half the bytes. 0 keeps two FP16 parts of a key, and FP32
//   WALK   SIMD groups of a threadgroup that scans, with SHORT
//   FIRST  1 lets the first product write what the rows read, 0 adds it to zeros
//   JOINED 1 writes fewer rows to memory, with SHORT 0. One kernel makes the keys and
//          queries of a block and solves it, and the scan makes its values and the output
//          rows. 0 has a kernel for each
//   HELD   with JOINED, what a scan keeps in threadgroup memory and not in its registers:
//          1 the values, 2 what the rows read, 3 both. Each is then made or used four
//          channels of a row at a time, as memory has them. The bits are the same
//   FRESH_ROWS  after so many rows a scan sets its scales anew. For measurements only
#ifndef SHORT
#define SHORT 0
#endif
#ifndef JOINED
#define JOINED 0
#endif
#ifndef HELD
#define HELD 0
#endif
#ifndef WALK
#define WALK 2
#endif
#ifndef FIRST
#define FIRST 0
#endif
#ifndef FRESH_ROWS
#define FRESH_ROWS 64
#endif
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// SIMD groups of a threadgroup that solves, and of one that scans.
#if SHORT
constant constexpr uint BLOCK = 16, SOLVING = 2, SCANNING = WALK, PARTS = 1;
typedef bfloat Key;
typedef bfloat Line;
constant constexpr float LIFT = 1.0f;
#else
constant constexpr uint BLOCK = 16, SOLVING = 4, SCANNING = 8, PARTS = 2;
typedef half Key;
typedef float Line;
// Brings a normed row, whose values are at most one, to the top of FP16's range.
constant constexpr float LIFT = 16384.0f;
#endif

// A scan sets the scales of its state anew every so many rows, as one that starts there
// does. So a chunk may end at any multiple of this and leave the same bits.
constant constexpr uint FRESH = FRESH_ROWS;

// The keys and then the queries of a block for one key head.
struct Pair {
    Key rows[PARTS][2 * BLOCK][HEAD];
};

// A block solved for one value head: the factors of a unit residual in each row, in
// the updates decayed to the end of the block and then in what the rows read.
struct Solved {
    half parts[2][2 * BLOCK][BLOCK];
    float inverse[2 * BLOCK];  // undoes the scale of a row of factors
    float decays[BLOCK];       // the product of the decays up to each row
    float rest;                // what the last of them lost by rounding
    float unused[15];
};

// Where matmul2d(16, 32, 16) keeps its operands on the M5, for lane (x, y): left
// element 4 r + i is input x + i of row y + 8 r, and sum 8 h + 4 r + i is column
// 16 h + x + i of row y + 8 r. So the sums of one product are operands of the next.
inline uint2 matrix_place(uint lane) {
    return uint2(((lane >> 3) & 1) * 8 + (lane & 1) * 4, ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
}

template <typename T>
using Operand = remove_addrspace_t<T>;

constant constexpr auto MULTIPLY = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
constant constexpr auto ADD = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
constant constexpr auto UPDATE = matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);

// The powers of two that bring values of up to `most` under 2^15, and back.
inline float2 lift(float2 most, thread float2 &inverse) {
    const uint2 exponent = clamp(as_type<uint2>(most) >> 23, uint2(67), uint2(207));
    inverse = as_type<float2>((exponent - 14) << 23);
    return as_type<float2>((268 - exponent) << 23);
}

inline float largest(float4 x) {
    x = abs(x);
    return max(max(x.x, x.y), max(x.z, x.w));
}

// The largest and the sum over the four lanes that share rows y and y + 8.
inline float2 across_most(float2 x) {
    x = max(x, simd_shuffle_xor(x, 1));
    return max(x, simd_shuffle_xor(x, 8));
}
inline float2 across_sum(float2 x) {
    x += simd_shuffle_xor(x, 1);
    return x + simd_shuffle_xor(x, 8);
}

template <typename Values>
inline float4 four(thread const Values &values, uint from) {
    return float4(values[ushort(from)], values[ushort(from + 1)], values[ushort(from + 2)], values[ushort(from + 3)]);
}

template <typename Values, typename Four>
inline void set(thread Values &values, uint from, Four x) {
#pragma unroll
    for (uint i = 0; i < 4; ++i) values[ushort(from + i)] = x[i];
}

// Puts four values of row y + 8 r into both parts of a left operand.
template <typename Left>
inline void split(thread Left &high, thread Left &low, uint r, float4 x) {
    const half4 rounded = half4(x);
    set(high, 4 * r, rounded);
    set(low, 4 * r, half4(x - float4(rounded)));
}

inline void keep_pair(device Pair *pairs, uint row, uint key_head, uint query, uint channel, float4 x) {
    device Pair &pair = pairs[row / BLOCK * KEY_HEADS + key_head];
    x *= LIFT;
    typedef vec<Key, 4> Four;
    const Four high = Four(x);
    *(device Four *)&pair.rows[0][query * BLOCK + row % BLOCK][channel] = high;
#if !SHORT
    *(device Four *)&pair.rows[1][query * BLOCK + row % BLOCK][channel] = Four(x - float4(high));
#endif
}

#if SHORT
// SIMD groups of a threadgroup of the inputs and of the outputs. None meets another.
constant constexpr uint CROWD = 8;

inline float4 load(device const bfloat *values) { return float4(*(device const bfloat4 *)values); }

// As `Taps::at`, over rows in BF16 and a tape in FP32.
inline float4 tapped(device const float *tape, device const bfloat *projected, device const float4 *convolution,
                     constant Chunk &chunk, uint row, uint channel) {
    float4 sum = 0.0f;
#pragma unroll
    for (uint tap = 0; tap < 4; ++tap) {
        const uint before = 3 - tap;
        float4 x = 0.0f;
        if (row >= before) {
            x = load(projected + (row - before) * PROJECTED + channel);
        } else if (chunk.last[row + tap] != NOTHING) {
            x = load(tape + chunk.last[row + tap] % PLACES * RAW + channel);
        }
        sum += x * float4(convolution[channel][tap], convolution[channel + 1][tap],
                          convolution[channel + 2][tap], convolution[channel + 3][tap]);
    }
    return sum * sigmoid(sum);
}

// A SIMD group takes one key head of a row, with its two value heads. The rows that
// the last block lacks become zero.
kernel void lwie_prompt_blocks_inputs(device const float *tape [[buffer(0)]],
                                      device const bfloat *projected [[buffer(1)]],
                                      device const float *gates [[buffer(2)]],
                                      device const float4 *convolution [[buffer(3)]],
                                      device const float *a [[buffer(4)]],
                                      device const float *bias [[buffer(5)]],
                                      device Pair *pairs [[buffer(6)]],
                                      device Line *values [[buffer(7)]],
                                      device float *factors [[buffer(8)]],
                                      constant Chunk &chunk [[buffer(9)]],
                                      uint group [[threadgroup_position_in_grid]],
                                      uint simd [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint part = group * CROWD + simd, row = part / KEY_HEADS, key_head = part % KEY_HEADS, channel = 4 * lane;
    if (row >= chunk.rows) {
        keep_pair(pairs, row, key_head, 0, channel, 0.0f);
        keep_pair(pairs, row, key_head, 1, channel, 0.0f);
        return;
    }
    const uint query_at = key_head * HEAD + channel;
    keep_pair(pairs, row, key_head, 1, channel, unit(tapped(tape, projected, convolution, chunk, row, query_at)));
    keep_pair(pairs, row, key_head, 0, channel, unit(tapped(tape, projected, convolution, chunk, row, KEYS + query_at)));
#pragma unroll
    for (uint i = 0; i < HEADS / KEY_HEADS; ++i) {
        const uint value_at = (key_head + i * KEY_HEADS) * HEAD + channel;
        *(device bfloat4 *)(values + row * VALUES + value_at) =
            bfloat4(tapped(tape, projected, convolution, chunk, row, 2 * KEYS + value_at));
    }
    if (lane < HEADS / KEY_HEADS) {
        const uint head = key_head + lane * KEY_HEADS;
        device const float *own = gates + row * 2 * HEADS + head;
        device float *factor = factors + row * FACTORS + KEY_HEADS + head;
        factor[0] = exponential(softplus(own[HEADS] + bias[head]) * a[head]);
        factor[HEADS] = 1.0f / (1.0f + exponential(-own[0]));
    }
}

// The norm and the gate of each output row, a SIMD group for each value head.
kernel void lwie_prompt_blocks_outputs(device const Line *lines [[buffer(0)]],
                                       device const bfloat *projected [[buffer(1)]],
                                       device const float *norm [[buffer(2)]],
                                       device bfloat4 *output [[buffer(3)]],
                                       uint group [[threadgroup_position_in_grid]],
                                       uint simd [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    const uint part = group * CROWD + simd, row = part / HEADS, at = part % HEADS * HEAD + 4 * lane;
    const float4 x = load(lines + row * VALUES + at) * ROOT;
    const float scale = precise::rsqrt(simd_sum(dot(x, x)) / float(HEAD) + EPSILON);
    const float4 gate = sigmoid(load(projected + row * PROJECTED + RAW + at));
    output[(row * VALUES + at) / 4] = bfloat4(x * scale * load(norm + 4 * lane) * gate);
}

// As lwie_prompt_recurrent_keep, from rows in BF16. A decode step reads the tape.
kernel void lwie_prompt_blocks_keep(device const float *tape [[buffer(0)]],
                                    device const bfloat *projected [[buffer(1)]],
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
#else

// As lwie_prompt_recurrent_inputs, with the keys and queries as operands of the
// matrix units. The rows that the last block lacks become zero.
kernel void lwie_prompt_blocks_inputs(device const float *tape [[buffer(0)]],
                                      device const float *projected [[buffer(1)]],
                                      device const float *gates [[buffer(2)]],
                                      device const float4 *convolution [[buffer(3)]],
                                      device const float *a [[buffer(4)]],
                                      device const float *bias [[buffer(5)]],
                                      device Pair *pairs [[buffer(6)]],
                                      device float *values [[buffer(7)]],
                                      device float *factors [[buffer(8)]],
                                      constant Chunk &chunk [[buffer(9)]],
                                      uint group [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group / KEY_HEADS, key_head = group % KEY_HEADS, channel = 4 * lane;
    if (row >= chunk.rows) {
        keep_pair(pairs, row, key_head, 0, channel, 0.0f);
        keep_pair(pairs, row, key_head, 1, channel, 0.0f);
        return;
    }
    const Taps taps = chunk_taps(tape, projected, chunk, row);
    const uint query_at = key_head * HEAD + channel;
    keep_pair(pairs, row, key_head, 1, channel, unit(taps.at(query_at, convolution)));
    keep_pair(pairs, row, key_head, 0, channel, unit(taps.at(KEYS + query_at, convolution)));
    keep_values(taps, gates + row * 2 * HEADS, convolution, a, bias, values + row * VALUES, factors + row * FACTORS, key_head, lane);
}
#endif

// Solves a block for a value head, a lane for the residual of each row. `gates` gives the
// decay and the beta of a row.
template <typename Gates>
inline void solve_head(threadgroup const float (&products)[2][BLOCK][BLOCK], device Solved &own, uint lane, Gates gates) {
    float updates[BLOCK], reads[BLOCK], reached = 1.0f, rest = 0.0f;
    for (uint t = 0; t < BLOCK; ++t) {
        const float2 gate = gates(t);
        const float decay = gate.x, beta = gate.y;
        // The decays multiply the whole state, so what their product loses is kept.
        const float product = reached * decay, lost = fma(rest, decay, fma(reached, decay, -product));
        reached = product + lost;
        rest = lost - (reached - product);
        if (lane == t) own.decays[t] = reached;
        float known = 0.0f, read = 0.0f;
        for (uint s = 0; s < t; ++s) {
            updates[s] *= decay;
            known = fma(products[0][t][s], updates[s], known);
            read = fma(products[1][t][s], updates[s], read);
        }
        updates[t] = beta * ((lane == t ? 1.0f : 0.0f) - known);
        reads[t] = fma(products[1][t][t], updates[t], read);
    }
    if (lane == 0) own.rest = rest;
    for (uint row = 0; row < 2 * BLOCK; ++row) {
        const float x = row < BLOCK ? updates[row] : reads[row - BLOCK];
        float2 inverse;
        const float scaled = x * lift(simd_max(abs(x)), inverse).x;
        const half high = half(scaled);
        if (lane == 0) own.inverse[row] = inverse.x;
        // The other lanes have zeros.
        if (lane < BLOCK) {
            own.parts[0][row][lane] = high;
            own.parts[1][row][lane] = half(scaled - float(high));
        }
    }
}

#if JOINED
// Makes the keys and queries of a block and solves it. A threadgroup takes a key head. Its
// SIMD groups share the rows, the first one multiplies them, and two solve a value head each.
kernel void lwie_prompt_joined_solve(device const float *tape [[buffer(0)]],
                                     device const float *projected [[buffer(1)]],
                                     device const float *gates [[buffer(2)]],
                                     device const float4 *convolution [[buffer(3)]],
                                     device const float *a [[buffer(4)]],
                                     device const float *bias [[buffer(5)]],
                                     device Pair *pairs [[buffer(6)]],
                                     device Solved *solved [[buffer(7)]],
                                     constant Chunk &chunk [[buffer(8)]],
                                     uint group [[threadgroup_position_in_grid]],
                                     uint simd [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    // Of row t with key s: 0 the keys, 1 the queries.
    threadgroup float products[2][BLOCK][BLOCK];
    const uint block = group / KEY_HEADS, key_head = group % KEY_HEADS, first = block * BLOCK;
    const uint channel = 4 * lane, query_at = key_head * HEAD + channel;
    for (uint row = first + simd; row < first + BLOCK; row += SOLVING) {
        float4 key = 0.0f, query = 0.0f;
        if (row < chunk.rows) {
            const Taps taps = chunk_taps(tape, projected, chunk, row);
            query = unit(taps.at(query_at, convolution));
            key = unit(taps.at(KEYS + query_at, convolution));
        }
        keep_pair(pairs, row, key_head, 0, channel, key);
        keep_pair(pairs, row, key_head, 1, channel, query);
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (simd == 0) {
        device Pair &pair = pairs[group];
        typedef tensor<device Key, extents<int, 16, 2 * BLOCK>, tensor_inline> Along;
        const uint2 at = matrix_place(lane);
        matmul2d<ADD, execution_simdgroup> add;
        auto high = add.template get_left_input_cooperative_tensor<Key, Key, float>();
        auto low = add.template get_left_input_cooperative_tensor<Key, Key, float>();
        auto sums = add.template get_destination_cooperative_tensor<Operand<decltype(high)>, Along, float>();
#pragma unroll
        for (uint e = 0; e < 16; ++e) sums[ushort(e)] = 0.0f;
#pragma unroll
        for (uint h = 0; h < HEAD / 16; ++h) {
#pragma unroll
            for (uint r = 0; r < 2; ++r) {
                set(high, 4 * r, *(device const half4 *)&pair.rows[0][at.y + 8 * r][16 * h + at.x]);
                set(low, 4 * r, *(device const half4 *)&pair.rows[1][at.y + 8 * r][16 * h + at.x]);
            }
            Along large(&pair.rows[0][0][16 * h], extents<int, 16, 2 * BLOCK>(), array<int, 2>{1, int(HEAD)});
            Along small(&pair.rows[1][0][16 * h], extents<int, 16, 2 * BLOCK>(), array<int, 2>{1, int(HEAD)});
            add.run(low, large, sums);
            add.run(high, small, sums);
            add.run(high, large, sums);
        }
        constexpr float back = 1.0f / (LIFT * LIFT);
#pragma unroll
        for (uint r = 0; r < 2; ++r) {
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                products[0][at.y + 8 * r][at.x + i] = sums[ushort(4 * r + i)] * back;
                products[1][at.x + i][at.y + 8 * r] = sums[ushort(8 + 4 * r + i)] * back;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd >= HEADS / KEY_HEADS) return;

    const uint head = simd * KEY_HEADS + key_head, own_row = first + lane;
    float2 gate(1.0f, 0.0f);
    if (own_row < chunk.rows && lane < BLOCK) {
        device const float *row = gates + own_row * 2 * HEADS + head;
        gate.x = exponential(softplus(row[HEADS] + bias[head]) * a[head]);
        gate.y = 1.0f / (1.0f + exponential(-row[0]));
    }
    solve_head(products, solved[block * HEADS + head], lane, [&](uint t) { return simd_shuffle(gate, ushort(t)); });
}
#endif

// Solves the blocks. A threadgroup takes a key head of a block and multiplies its keys
// and queries by its keys, and the first two SIMD groups then solve a value head each, a
// lane for the residual of each row.
kernel void lwie_prompt_blocks_solve(device Pair *pairs [[buffer(0)]],
                                     device const float *factors [[buffer(1)]],
                                     device Solved *solved [[buffer(2)]],
                                     constant Chunk &chunk [[buffer(3)]],
                                     uint group [[threadgroup_position_in_grid]],
                                     uint thread_index [[thread_index_in_threadgroup]],
                                     uint simd [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    // Of row t with key s: 0 the keys, 1 the queries.
    threadgroup float products[2][BLOCK][BLOCK];
    const uint block = group / KEY_HEADS, key_head = group % KEY_HEADS, first = block * BLOCK;
    device Pair &pair = pairs[group];
#if SHORT
    // One SIMD group multiplies in the matrix units: 16 columns of the keys by the same
    // ones of the keys and the queries.
    if (simd == 0) {
        typedef tensor<device Key, extents<int, 16, 2 * BLOCK>, tensor_inline> Along;
        const uint2 at = matrix_place(lane);
        matmul2d<ADD, execution_simdgroup> add;
        auto keys = add.template get_left_input_cooperative_tensor<Key, Key, float>();
        auto sums = add.template get_destination_cooperative_tensor<Operand<decltype(keys)>, Along, float>();
#pragma unroll
        for (uint e = 0; e < 16; ++e) sums[ushort(e)] = 0.0f;
#pragma unroll
        for (uint h = 0; h < HEAD / 16; ++h) {
#pragma unroll
            for (uint r = 0; r < 2; ++r) set(keys, 4 * r, *(device const bfloat4 *)&pair.rows[0][at.y + 8 * r][16 * h + at.x]);
            Along both(&pair.rows[0][0][16 * h], extents<int, 16, 2 * BLOCK>(), array<int, 2>{1, int(HEAD)});
            add.run(keys, both, sums);
        }
#pragma unroll
        for (uint r = 0; r < 2; ++r) {
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                products[0][at.y + 8 * r][at.x + i] = sums[ushort(4 * r + i)];
                products[1][at.x + i][at.y + 8 * r] = sums[ushort(8 + 4 * r + i)];
            }
        }
    }
#else
    const auto value = [&](uint row, uint channel) {
        typedef vec<Key, 4> Four;
        float4 x = float4(*(device const Four *)&pair.rows[0][row][channel]);
        x += float4(*(device const Four *)&pair.rows[1][row][channel]);
        return x / LIFT;
    };
    // Only the keys up to a row count: 136 pairs, for keys and for queries.
    for (uint at = simd; at < 2 * BLOCK * BLOCK; at += SOLVING) {
        const uint kind = at / (BLOCK * BLOCK), row = at / BLOCK % BLOCK, key = at % BLOCK;
        if (key > row) continue;
        const float sum = simd_sum(dot(value(kind * BLOCK + row, 4 * lane), value(key, 4 * lane)));
        if (lane == 0) products[kind][row][key] = sum;
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd >= HEADS / KEY_HEADS) return;

    const uint head = simd * KEY_HEADS + key_head;
    solve_head(products, solved[block * HEADS + head], lane, [&](uint t) {
        device const float *gates = factors + (first + t) * FACTORS + KEY_HEADS + head;
        return first + t < chunk.rows ? float2(gates[0], gates[HEADS]) : float2(1.0f, 0.0f);
    });
}

#if JOINED
// A channel of the raw values in four rows, zero past the end.
inline float4 raw_of(device const float *projected, constant Chunk &chunk, uint row, uint channel) {
    float4 raw = 0.0f;
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
        if (row + i < chunk.rows) raw[i] = projected[(row + i) * PROJECTED + channel];
    }
    return raw;
}

// The values in four rows, after the convolution and silu, as `Taps::at`. Each lane reads
// its own four rows of a block and takes the three before from another lane, one or nine
// away. `before` holds what the lane read a block earlier.
inline float4 value_after(float4 raw, thread float4 &before, float4 weight, constant Chunk &chunk, uint row, uint lane) {
    const bool last = (lane & 9) == 9;
    const float4 near = simd_shuffle_xor(raw, 1), far = simd_shuffle_xor(last ? before : raw, 9);
    const float4 past = (lane & 1) != 0 ? near : far;
    before = raw;
    const float window[7] = {past.y, past.z, past.w, raw.x, raw.y, raw.z, raw.w};
    float4 sum = 0.0f;
#pragma unroll
    for (uint tap = 0; tap < 4; ++tap) sum += weight[tap] * float4(window[tap], window[tap + 1], window[tap + 2], window[tap + 3]);
    return select(sum * sigmoid(sum), float4(0.0f), uint4(row, row + 1, row + 2, row + 3) >= chunk.rows);
}
#endif

#if JOINED && (HELD & 1)
// The values of a block after the convolution and silu, zero past the end, with the
// operations of `Taps::at`. A SIMD group takes two neighboring rows, and a lane four channels.
inline void hold_values(threadgroup float4 (&held)[HEAD][BLOCK / 4], device const float *projected, device const float *tape,
                        device const float4 *convolution, constant Chunk &chunk, uint head, uint first, uint simd, uint lane) {
    const uint own = 2 * simd, from = 2 * KEYS + head * HEAD + 4 * lane;
    float4 rows[5];
#pragma unroll
    for (uint i = 0; i < 5; ++i) {
        const uint row = first + own + i;  // counted from the three tokens before the chunk
        rows[i] = 0.0f;
        if (row < 3) {
            if (chunk.last[row] != NOTHING) rows[i] = load(tape + chunk.last[row] % PLACES * RAW + from);
        } else if (row - 3 < chunk.rows) {
            rows[i] = load(projected + (row - 3) * PROJECTED + from);
        }
    }
    float4 sums[2] = {0.0f, 0.0f};
    const float4 a = convolution[from], b = convolution[from + 1], c = convolution[from + 2], d = convolution[from + 3];
#pragma unroll
    for (uint tap = 0; tap < 4; ++tap) {
        const float4 weight(a[tap], b[tap], c[tap], d[tap]);
        sums[0] += weight * rows[tap];
        sums[1] += weight * rows[tap + 1];
    }
#pragma unroll
    for (uint r = 0; r < 2; ++r) {
        const float4 x = first + own + r < chunk.rows ? sums[r] * sigmoid(sums[r]) : 0.0f;
#pragma unroll
        for (uint i = 0; i < 4; ++i) held[4 * lane + i][own / 4][own % 4 + r] = x[i];
    }
}
#endif

// Walks 16 rows of a value head's state through the chunk, a block at a time. Each
// value gives way to the output of its row, or with JOINED the kernel makes both.
kernel void lwie_prompt_blocks_scan(device float *states [[buffer(0)]],
                                    device Pair *pairs [[buffer(1)]],
                                    device Solved *solved [[buffer(2)]],
#if JOINED
                                    device const float *projected [[buffer(3)]],
                                    device const float *tape [[buffer(4)]],
                                    device const float4 *convolution [[buffer(5)]],
                                    device const float *norm [[buffer(6)]],
                                    device bfloat *output [[buffer(7)]],
                                    constant Chunk &chunk [[buffer(8)]],
#else
                                    device Line *values [[buffer(3)]],
                                    constant Chunk &chunk [[buffer(4)]],
#endif
                                    uint group [[threadgroup_position_in_grid]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint STATE_ROWS = 16, SHARES = HEAD / STATE_ROWS;
    const uint index = group * SCANNING + simd, head = index / SHARES, dimension = index % SHARES * STATE_ROWS;
    const uint2 at = matrix_place(lane);
#if JOINED
    // A threadgroup has the whole head, and each SIMD group its part of the squares of the
    // rows. Two blocks take turns, so one barrier a block is enough.
    static_assert(SCANNING == SHARES, "a threadgroup takes a value head");
    threadgroup float4 squares[2][SCANNING][BLOCK / 4];
#if HELD
    // The values of a block. With HELD & 2 a lane writes what its rows read over the values
    // that it took, and once it has gone out, a lane writes the values of the block after
    // the next one over what it took. So one barrier a block is still enough.
    threadgroup float4 held[2][HEAD][BLOCK / 4];
#endif
#if HELD & 2
    // Norms and gates the output rows of a block, two rows to a SIMD group.
    const auto finish = [&](uint first) {
        const uint turn = first / BLOCK % 2, own = 2 * simd;
        float4 sum = 0.0f;
        for (uint i = 0; i < SCANNING; ++i) sum += squares[turn][i][own / 4];
        const float4 to_one = precise::rsqrt(sum / float(HEAD) + EPSILON);
        const float4 weight = load(norm + 4 * lane);
#pragma unroll
        for (uint r = 0; r < 2; ++r) {
            const uint row = first + own + r, channel = head * HEAD + 4 * lane;
            if (row >= chunk.rows) continue;
            float4 x;
#pragma unroll
            for (uint i = 0; i < 4; ++i) x[i] = held[turn][4 * lane + i][own / 4][own % 4 + r];
            x = x * to_one[own % 4 + r] * weight * sigmoid(load(projected + row * PROJECTED + RAW + channel));
            *(device bfloat4 *)(output + row * VALUES + channel) = bfloat4(x);
        }
    };
#else
    // Norms and gates the output rows of a block, once every SIMD group has its squares there.
    const auto finish = [&](uint first, thread const float4 (&lines)[2]) {
        float4 sum = 0.0f;
        for (uint i = 0; i < SCANNING; ++i) sum += squares[first / BLOCK % 2][i][at.x / 4];
        const float4 to_one = precise::rsqrt(sum / float(HEAD) + EPSILON);
#pragma unroll
        for (uint r = 0; r < 2; ++r) {
            const uint channel = head * HEAD + dimension + at.y + 8 * r;
            float4 gate = 0.0f;
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                const uint row = first + at.x + i;
                if (row < chunk.rows) gate[i] = projected[row * PROJECTED + RAW + channel];
            }
            const float4 x = lines[r] * to_one * norm[dimension + at.y + 8 * r] * sigmoid(gate);
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                const uint row = first + at.x + i;
                if (row < chunk.rows) output[row * VALUES + channel] = bfloat(x[i]);
            }
        }
    };
#endif
#if HELD & 1
    hold_values(held[0], projected, tape, convolution, chunk, head, 0, simd, lane);
    hold_values(held[1], projected, tape, convolution, chunk, head, BLOCK, simd, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
#else
    float4 weights[2], before[2];
#pragma unroll
    for (uint r = 0; r < 2; ++r) {
        const uint channel = 2 * KEYS + head * HEAD + dimension + at.y + 8 * r;
        weights[r] = convolution[channel];
        before[r] = 0.0f;
#pragma unroll
        for (uint i = 0; i < 3; ++i) {
            if (chunk.last[i] != NOTHING) before[r][i + 1] = tape[chunk.last[i] % PLACES * RAW + channel];
        }
    }
#endif
#endif

    // The keys and queries of 16 columns, the keys of 32, and the factors.
    typedef tensor<device Key, extents<int, 16, 2 * BLOCK>, tensor_inline> Along;
    typedef tensor<device Key, extents<int, 32, BLOCK>, tensor_inline> Across;
    typedef tensor<device half, extents<int, BLOCK, 2 * BLOCK>, tensor_inline> Factors;
    matmul2d<MULTIPLY, execution_simdgroup> multiply;
    matmul2d<ADD, execution_simdgroup> add;
    matmul2d<UPDATE, execution_simdgroup> update;
    auto high = add.template get_left_input_cooperative_tensor<half, Key, float>();
    auto low = add.template get_left_input_cooperative_tensor<half, Key, float>();
    // The sums of 32 columns each. A cooperative tensor cannot be an element of an array.
#define SUMS update.template get_destination_cooperative_tensor<Operand<decltype(high)>, Across, float>()
    auto s0 = SUMS, s1 = SUMS, s2 = SUMS, s3 = SUMS;
#undef SUMS
    const auto each = [&](auto body) __attribute__((always_inline)) {
        body(0u, s0);
        body(1u, s1);
        body(2u, s2);
        body(3u, s3);
    };

    // Sums e from 8 h + 4 r on: four columns from 32 g + 16 h + x, of row y + 8 r.
    device float *stored = states + (head * HEAD + dimension + at.y) * HEAD + at.x;
    float2 bound = 0.0f, inverse;
    each([&](uint g, thread auto &s) __attribute__((always_inline)) {
#pragma unroll
        for (uint e = 0; e < 4; ++e) {
            const uint h = e / 2, r = e % 2;
            const float4 x = chunk.empty ? 0.0f : load(stored + 8 * r * HEAD + 32 * g + 16 * h);
            bound[r] = max(bound[r], largest(x));
            set(s, 4 * e, x);
        }
    });
    // The state lies in its sums times `LIFT` and a power of two for each row, which
    // follows a bound of the row's growth: a key is a unit row, so an update adds at
    // most its size.
    bound = across_most(bound);
    float2 grow = lift(bound, inverse) * LIFT;
    float carry = 0.0f;
    each([&](uint g, thread auto &s) __attribute__((always_inline)) {
#pragma unroll
        for (uint e = 0; e < 16; ++e) s[ushort(e)] *= grow[e / 4 % 2];
    });

    for (uint first = 0; first < chunk.rows; first += BLOCK) {
        if (first > 0 && first % FRESH == 0) {
            float2 most = 0.0f;
            each([&](uint g, thread auto &s) __attribute__((always_inline)) {
#pragma unroll
                for (uint e = 0; e < 4; ++e) most[e % 2] = max(most[e % 2], largest(four(s, 4 * e)));
            });
            bound = across_most(most) * (inverse * (1.0f / LIFT));
            carry = 0.0f;
            // Powers of two, so the state keeps its bits.
            float2 after;
            const float2 scale = lift(bound, after) * inverse;
            each([&](uint g, thread auto &s) __attribute__((always_inline)) {
#pragma unroll
                for (uint e = 0; e < 16; ++e) s[ushort(e)] *= scale[e / 4 % 2];
            });
            inverse = after;
        }
        device Pair &pair = pairs[first / BLOCK * KEY_HEADS + head % KEY_HEADS];
        device Solved &own = solved[first / BLOCK * HEADS + head];
        // What the keys and the queries read of the state.
        auto read = add.template get_destination_cooperative_tensor<Operand<decltype(high)>, Along, float>();
#if !FIRST
#pragma unroll
        for (uint e = 0; e < 16; ++e) read[ushort(e)] = 0.0f;
#endif
        each([&](uint g, thread auto &s) __attribute__((always_inline)) {
#pragma unroll
            for (uint h = 0; h < 2; ++h) {
#pragma unroll
                for (uint r = 0; r < 2; ++r) split(high, low, r, four(s, 8 * h + 4 * r) * (1.0f / LIFT));
                Along large(&pair.rows[0][0][32 * g + 16 * h], extents<int, 16, 2 * BLOCK>(), array<int, 2>{1, int(HEAD)});
#if FIRST
                if (g == 0 && h == 0) multiply.run(low, large, read);
                else
#endif
                add.run(low, large, read);
#if !SHORT
                Along small(&pair.rows[1][0][32 * g + 16 * h], extents<int, 16, 2 * BLOCK>(), array<int, 2>{1, int(HEAD)});
                add.run(high, small, read);
#endif
                add.run(high, large, read);
            }
        });
        const float2 back = inverse * (1.0f / LIFT);

        // The residuals of the block's rows, and through the factors their updates and reads.
        const float4 decays = load(own.decays + at.x);
        float4 residuals[2];
#pragma unroll
        for (uint r = 0; r < 2; ++r) {
            float4 x = 0.0f;
#if JOINED && (HELD & 1)
            x = held[first / BLOCK % 2][dimension + at.y + 8 * r][at.x / 4];
#elif JOINED
            const uint channel = 2 * KEYS + head * HEAD + dimension + at.y + 8 * r;
            x = value_after(raw_of(projected, chunk, first + at.x, channel), before[r], weights[r], chunk, first + at.x, lane);
#else
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                const uint row = first + at.x + i;
                if (row < chunk.rows) x[i] = float(values[row * VALUES + head * HEAD + dimension + at.y + 8 * r]);
            }
#endif
            residuals[r] = fma(-decays, four(read, 4 * r) * back[r], x);
        }
        float2 unlift;
        const float2 raise = lift(across_most(float2(largest(residuals[0]), largest(residuals[1]))), unlift);
        auto residual_high = add.template get_left_input_cooperative_tensor<half, half, float>();
        auto residual_low = add.template get_left_input_cooperative_tensor<half, half, float>();
#pragma unroll
        for (uint r = 0; r < 2; ++r) split(residual_high, residual_low, r, residuals[r] * raise[r]);
        Factors large(&own.parts[0][0][0], extents<int, BLOCK, 2 * BLOCK>(), array<int, 2>{1, int(BLOCK)});
        Factors small(&own.parts[1][0][0], extents<int, BLOCK, 2 * BLOCK>(), array<int, 2>{1, int(BLOCK)});
        auto sums = add.template get_destination_cooperative_tensor<Operand<decltype(residual_high)>, Factors, float>();
        multiply.run(residual_low, large, sums);
        add.run(residual_high, small, sums);
        add.run(residual_high, large, sums);
        const float4 of_updates = load(own.inverse + at.x), of_reads = load(own.inverse + BLOCK + at.x);
        float4 updates[2];
#if JOINED
        float4 lines[2];
#endif
#pragma unroll
        for (uint r = 0; r < 2; ++r) {
            // One scale after the other: their product can leave the range of FP32.
            updates[r] = four(sums, 4 * r) * of_updates * unlift[r];
            const float4 line = fma(decays, four(read, 8 + 4 * r) * back[r], four(sums, 8 + 4 * r) * of_reads * unlift[r]);
#if JOINED
            lines[r] = line * ROOT;
#if HELD & 2
            held[first / BLOCK % 2][dimension + at.y + 8 * r][at.x / 4] = lines[r];
#endif
#else
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                const uint row = first + at.x + i;
                if (row < chunk.rows) values[row * VALUES + head * HEAD + dimension + at.y + 8 * r] = Line(line[i]);
            }
#endif
        }
#if JOINED
        const uint turn = first / BLOCK % 2;
        {
            // Over the lanes with the same four rows.
            float4 sum = lines[0] * lines[0] + lines[1] * lines[1];
            sum += simd_shuffle_xor(sum, 2);
            sum += simd_shuffle_xor(sum, 4);
            sum += simd_shuffle_xor(sum, 16);
            if (at.y == 0) squares[turn][simd][at.x / 4] = sum;
        }
#endif

        // The state decays to the end of the block and takes the updates. What the
        // decays round off goes to the next block.
        const float end = own.decays[BLOCK - 1], rest = own.rest + carry * end, decay = end + rest;
        carry = decay > 0.0f ? (rest - (decay - end)) / decay : 0.0f;
        bound = bound * decay + across_sum(float2(dot(abs(updates[0]), float4(1.0f)), dot(abs(updates[1]), float4(1.0f))));
        float2 after;
        const float2 scale = lift(bound, after), kept = inverse * scale * decay;
#pragma unroll
        for (uint r = 0; r < 2; ++r) split(high, low, r, updates[r] * scale[r]);
        each([&](uint g, thread auto &s) __attribute__((always_inline)) {
#pragma unroll
            for (uint e = 0; e < 16; ++e) s[ushort(e)] *= kept[e / 4 % 2];
            Across large_keys(&pair.rows[0][0][32 * g], extents<int, 32, BLOCK>(), array<int, 2>{1, int(HEAD)});
            update.run(low, large_keys, s);
#if !SHORT
            Across small_keys(&pair.rows[1][0][32 * g], extents<int, 32, BLOCK>(), array<int, 2>{1, int(HEAD)});
            update.run(high, small_keys, s);
#endif
            update.run(high, large_keys, s);
        });
        inverse = after;
#if JOINED
        // The norm and the gate of the output rows, after the other SIMD groups have had the
        // time of an update to bring their squares.
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if HELD & 2
        finish(first);
#else
        finish(first, lines);
#endif
#if HELD & 1
        if (first + 2 * BLOCK < chunk.rows) hold_values(held[turn], projected, tape, convolution, chunk, head, first + 2 * BLOCK, simd, lane);
#endif
#endif
    }

    const float2 back = inverse * (1.0f / LIFT);
    each([&](uint g, thread auto &s) __attribute__((always_inline)) {
#pragma unroll
        for (uint e = 0; e < 4; ++e) keep(stored + 8 * (e % 2) * HEAD + 32 * g + 16 * (e / 2), four(s, 4 * e) * back[e % 2]);
    });
}

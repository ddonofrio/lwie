// The recurrence of a prompt block in the matrix units, 16 positions at a time. It
// takes the raw projections and leaves the gated output as the FP16 input of the
// output projection. The port of `StateForm::Joined` of the Qwen4 module, whose
// state.rs has the formulas.
//
// A position updates the state by S' = d S + b (v - d S k) k' and reads S' q. For 16
// positions let m = S k be what their keys read of the state before them. Every update
// is a sum over the residuals v - A m, with factors that need only the keys, the
// queries and the gates. So 16 positions cost three products: the state with the keys
// and queries, the residuals with the factors, and the updates with the keys.
//
// The matrix units multiply no FP32. So an operand enters as two FP16 parts, the
// value and what that rounding left, after a power of two has brought its row to the
// top of FP16's range. The product of the two small parts is under the last place of
// a sum, and left out. The sums stay in FP32. The state differs from that of the steps
// one by one only by rounding. The host compiles this source with safe math.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#pragma METAL fp contract(off)

constant constexpr uint HEAD = 128, HEADS = 32, KEY_HEADS = 16;
constant constexpr uint KEYS = KEY_HEADS * HEAD, VALUES = HEADS * HEAD, RAW = 2 * KEYS + VALUES, GATE_STRIDE = 64;
constant constexpr float EPSILON = 1e-6f, ROOT = 0.08838834764831845f;

struct Chunk {
    uint rows;
    uint start;  // the first position modulo 3, whose place of the ring has the oldest row before it
};

// Faster here than the library's, and within about one unit in the last place. From
// -87 to 88.
template <class T, class Integer> inline T exponential_of(T x) {
    x = clamp(x, T(-87.0f), T(88.0f));
    const T power = rint(x * 1.44269504f);
    const T rest = fma(power, T(-1.42860677e-6f), fma(power, T(-0.693145752f), x));
    T sum = fma(rest, T(1.98756915e-4f), T(1.39819995e-3f));
    sum = fma(sum, rest, T(8.33333459e-3f));
    sum = fma(sum, rest, T(4.16657959e-2f));
    sum = fma(sum, rest, T(1.66666655e-1f));
    sum = fma(sum, rest, T(5.00000012e-1f));
    const T scale = as_type<T>((Integer(power) + 127) << 23);
    return (1.0f + fma(sum, rest * rest, rest)) * scale;
}
inline float exponential(float x) { return exponential_of<float, int>(x); }
inline float4 exponential(float4 x) { return exponential_of<float4, int4>(x); }

// log(1 + exp(x)). A decay is the exponential of this times up to 16, and it is applied
// to the state once for every token, so the small values of x need their own digits.
// `log(1 + e)` would round them away in the sum. The series is that of the inverse
// hyperbolic tangent.
inline float softplus(float x) {
    const float e = exponential(-abs(x)), ratio = e / (2.0f + e), square = ratio * ratio;
    float sum = 1.0f / 15.0f;
    for (int i = 13; i > 0; i -= 2) sum = fma(sum, square, 1.0f / float(i));
    return max(x, 0.0f) + 2.0f * ratio * sum;
}

inline float4 sigmoid(float4 x) { return 1.0f / (1.0f + exponential(-x)); }

inline float4 load(device const float *values) { return *(device const float4 *)values; }

inline void keep(device float *values, float4 x) { *(device float4 *)values = x; }

// The part of a normed query or key that a lane holds.
inline float4 unit(float4 x) { return x * precise::rsqrt(simd_sum(dot(x, x)) + EPSILON); }

// Four taps over four channels of the raw rows, the oldest first, and silu. The rows
// before the chunk are in the ring.
inline float4 tapped(device const float *ring, device const float *raw, device const float4 *convolution,
                     constant Chunk &chunk, uint row, uint channel) {
    float4 sum = 0.0f;
#pragma unroll
    for (uint tap = 0; tap < 4; ++tap) {
        const uint before = 3 - tap;
        const float4 x = row >= before ? load(raw + (row - before) * RAW + channel)
            : load(ring + (chunk.start + row + tap) % 3 * RAW + channel);
        sum += x * float4(convolution[channel][tap], convolution[channel + 1][tap],
                          convolution[channel + 2][tap], convolution[channel + 3][tap]);
    }
    return sum * sigmoid(sum);
}

// SIMD groups of a threadgroup that solves, and of one that scans.
constant constexpr uint BLOCK = 16, SOLVING = 4, SCANNING = 8, PARTS = 2;
typedef half Key;
// Brings a normed row, whose values are at most one, to the top of FP16's range.
constant constexpr float LIFT = 16384.0f;

// A scan sets the scales of its state anew every so many rows, as one that starts there
// does. So a chunk may end at any multiple of this and leave the same bits.
constant constexpr uint FRESH = 64;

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
    *(device Four *)&pair.rows[1][query * BLOCK + row % BLOCK][channel] = Four(x - float4(high));
}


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

// Makes the keys and queries of a block and solves it. A threadgroup takes a key head. Its
// SIMD groups share the rows, the first one multiplies them, and two solve a value head each.
kernel void lwie_prefill_recurrent_solve(device const float *ring [[buffer(0)]],
                                     device const float *raw [[buffer(1)]],
                                     device const float *alpha [[buffer(2)]],
                                     device const float *beta [[buffer(3)]],
                                     device const float4 *convolution [[buffer(4)]],
                                     device const float *a [[buffer(5)]],
                                     device const float *bias [[buffer(6)]],
                                     device Pair *pairs [[buffer(7)]],
                                     device Solved *solved [[buffer(8)]],
                                     constant Chunk &chunk [[buffer(9)]],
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
            query = unit(tapped(ring, raw, convolution, chunk, row, query_at));
            key = unit(tapped(ring, raw, convolution, chunk, row, KEYS + query_at));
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
        const uint at = own_row * GATE_STRIDE + head;
        gate.x = exponential(softplus(alpha[at] + bias[head]) * a[head]);
        gate.y = 1.0f / (1.0f + exponential(-beta[at]));
    }
    solve_head(products, solved[block * HEADS + head], lane, [&](uint t) { return simd_shuffle(gate, ushort(t)); });
}

// A channel of the raw values in four rows, zero past the end.
inline float4 raw_of(device const float *raw, constant Chunk &chunk, uint row, uint channel) {
    float4 x = 0.0f;
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
        if (row + i < chunk.rows) x[i] = raw[(row + i) * RAW + channel];
    }
    return x;
}

// The values in four rows, after the convolution and silu, as `tapped`. Each lane reads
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

// Walks 16 rows of a value head's state through the chunk, a block at a time, and
// makes the values and the output rows.
kernel void lwie_prefill_recurrent_scan(device float *states [[buffer(0)]],
                                    device Pair *pairs [[buffer(1)]],
                                    device Solved *solved [[buffer(2)]],
                                    device const float *raw [[buffer(3)]],
                                    device const float *ring [[buffer(4)]],
                                    device const float4 *convolution [[buffer(5)]],
                                    device const float *norm [[buffer(6)]],
                                    device const float *z [[buffer(7)]],
                                    device half *output [[buffer(8)]],
                                    constant Chunk &chunk [[buffer(9)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint STATE_ROWS = 16, SHARES = HEAD / STATE_ROWS;
    const uint index = group * SCANNING + simd, head = index / SHARES, dimension = index % SHARES * STATE_ROWS;
    const uint2 at = matrix_place(lane);
    // A threadgroup has the whole head, and each SIMD group its part of the squares of the
    // rows. Two blocks take turns, so one barrier a block is enough.
    static_assert(SCANNING == SHARES, "a threadgroup takes a value head");
    threadgroup float4 squares[2][SCANNING][BLOCK / 4];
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
                if (row < chunk.rows) gate[i] = z[row * VALUES + channel];
            }
            const float4 x = lines[r] * to_one * norm[dimension + at.y + 8 * r] * (gate * sigmoid(gate));
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                const uint row = first + at.x + i;
                if (row < chunk.rows) output[row * VALUES + channel] = half(x[i]);
            }
        }
    };
    float4 weights[2], before[2];
#pragma unroll
    for (uint r = 0; r < 2; ++r) {
        const uint channel = 2 * KEYS + head * HEAD + dimension + at.y + 8 * r;
        weights[r] = convolution[channel];
        before[r] = 0.0f;
#pragma unroll
        for (uint i = 0; i < 3; ++i) {
            before[r][i + 1] = ring[(chunk.start + i) % 3 * RAW + channel];
        }
    }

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
            const float4 x = load(stored + 8 * r * HEAD + 32 * g + 16 * h);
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
#pragma unroll
        for (uint e = 0; e < 16; ++e) read[ushort(e)] = 0.0f;
        each([&](uint g, thread auto &s) __attribute__((always_inline)) {
#pragma unroll
            for (uint h = 0; h < 2; ++h) {
#pragma unroll
                for (uint r = 0; r < 2; ++r) split(high, low, r, four(s, 8 * h + 4 * r) * (1.0f / LIFT));
                Along large(&pair.rows[0][0][32 * g + 16 * h], extents<int, 16, 2 * BLOCK>(), array<int, 2>{1, int(HEAD)});
                add.run(low, large, read);
                Along small(&pair.rows[1][0][32 * g + 16 * h], extents<int, 16, 2 * BLOCK>(), array<int, 2>{1, int(HEAD)});
                add.run(high, small, read);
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
            const uint channel = 2 * KEYS + head * HEAD + dimension + at.y + 8 * r;
            x = value_after(raw_of(raw, chunk, first + at.x, channel), before[r], weights[r], chunk, first + at.x, lane);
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
        float4 lines[2];
#pragma unroll
        for (uint r = 0; r < 2; ++r) {
            // One scale after the other: their product can leave the range of FP32.
            updates[r] = four(sums, 4 * r) * of_updates * unlift[r];
            const float4 line = fma(decays, four(read, 8 + 4 * r) * back[r], four(sums, 8 + 4 * r) * of_reads * unlift[r]);
            lines[r] = line * ROOT;
        }
        const uint turn = first / BLOCK % 2;
        {
            // Over the lanes with the same four rows.
            float4 sum = lines[0] * lines[0] + lines[1] * lines[1];
            sum += simd_shuffle_xor(sum, 2);
            sum += simd_shuffle_xor(sum, 4);
            sum += simd_shuffle_xor(sum, 16);
            if (at.y == 0) squares[turn][simd][at.x / 4] = sum;
        }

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
            Across small_keys(&pair.rows[1][0][32 * g], extents<int, 32, BLOCK>(), array<int, 2>{1, int(HEAD)});
            update.run(high, small_keys, s);
            update.run(high, large_keys, s);
        });
        inverse = after;
        // The norm and the gate of the output rows, after the other SIMD groups have had the
        // time of an update to bring their squares.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        finish(first, lines);
    }

    const float2 back = inverse * (1.0f / LIFT);
    each([&](uint g, thread auto &s) __attribute__((always_inline)) {
#pragma unroll
        for (uint e = 0; e < 4; ++e) keep(stored + 8 * (e % 2) * HEAD + 32 * g + 16 * (e / 2), four(s, 4 * e) * back[e % 2]);
    });
}

// Puts the raw rows of the last three positions in the ring, after both kernels above
// have read the ones before. A chunk has at least three. Each thread moves its channels.
kernel void lwie_prefill_recurrent_keep(device const float *raw [[buffer(0)]], device float *ring [[buffer(1)]],
                                        constant Chunk &chunk [[buffer(2)]], uint index [[thread_position_in_grid]]) {
    for (uint row = chunk.rows - 3; row < chunk.rows; ++row) {
        keep(ring + (chunk.start + row) % 3 * RAW + 4 * index, load(raw + row * RAW + 4 * index));
    }
}

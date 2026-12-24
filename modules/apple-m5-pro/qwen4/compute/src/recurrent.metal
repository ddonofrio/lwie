#include <metal_stdlib>
using namespace metal;

// The recurrent step of a block for the rows of a tree, one value head to a group.
// ../../recurrent-step.md explains it, and recurrent.rs lays out the buffers and
// `Step`.
//
// A kept row has to leave the same bits whether it runs alone, in a chain or in
// a tree, and whether its update is applied now or in a later pass. So every sum
// has a fixed order and only the written operations are fused. The host compiles
// this source with `safe_library`.
#pragma METAL fp contract(off)

//   ROWS         the most rows of a pass, 8 or 16
//   SAVED        states that the walk can save, 0 to 2
//   SIMD_GROUPS  of a group, 4, 8 or 16
//   COPIES       1 keeps a state for each row in memory instead of walking the
//                tree in registers. Only the measurement uses it
#ifndef COPIES
#define COPIES 0
#endif

constant constexpr uint HEAD = 128, HEADS = 32, KEY_HEADS = 16, WAITING = 16, PLACES = 32;
constant constexpr uint KEYS = KEY_HEADS * HEAD, VALUES = HEADS * HEAD, RAW = 2 * KEYS + VALUES;
constant constexpr uint PROJECTED = RAW + VALUES;
constant constexpr float EPSILON = 1e-6f, ROOT = 0.08838834764831845f;
constant constexpr uchar NOTHING = 255;

struct Visit {
    uchar row, restore, save, advance;
};

struct Step {
    uchar rows, waiting, store, empty;
    uchar waiting_places[WAITING];
    uchar places[16];
    uchar before[16][3];
    Visit visits[16];
};

// Each lane holds 32 columns of a state row, so four lanes hold a row and a SIMD
// group eight rows. Vector `j` of a lane starts at column `16 j + 4 (lane % 4)`.
constant constexpr uint VECTORS = 8;
constant constexpr uint BATCHES = HEAD / (8 * SIMD_GROUPS);

struct Part {
    float4 columns[VECTORS];
};

// The products of a state row, one for each component, from the sums of its four lanes.
template <class T> inline T across(T sum) {
    sum += simd_shuffle_xor(sum, 1);
    return sum + simd_shuffle_xor(sum, 2);
}

inline float total(float4 sums) { return (sums.x + sums.y) + (sums.z + sums.w); }

// S = decay S + beta (v - decay S k) k', for the part of a row that a lane holds.
template <class Key>
inline void advance(thread Part &state, Key key, float decay, float delta) {
    for (uint j = 0; j < VECTORS; ++j) {
        state.columns[j] = fma(state.columns[j], decay, delta * key[4 * j]);
    }
}

inline float change(float state_key, float value, float decay, float beta) {
    return fma(-decay, state_key, value) * beta;
}

inline float4 sigmoid(float4 x) { return 1.0f / (1.0f + precise::exp(-x)); }

inline float4 load(device const float *values) { return *(device const float4 *)values; }

inline void keep(device float *values, float4 x) { *(device float4 *)values = x; }

// Four taps over four channels of the raw rows, the oldest first, and silu.
struct Taps {
    device const float *source[4];
    bool none[4];

    float4 at(uint channel, device const float4 *weights) const {
        float4 rows[4], sum = 0.0f;
        for (uint tap = 0; tap < 4; ++tap) rows[tap] = none[tap] ? 0.0f : load(source[tap] + channel);
        for (uint tap = 0; tap < 4; ++tap) {
            const float4 weight(weights[channel][tap], weights[channel + 1][tap],
                                weights[channel + 2][tap], weights[channel + 3][tap]);
            sum += weight * rows[tap];
        }
        return sum * sigmoid(sum);
    }
};

kernel void lwie_recurrent_step(device float *states [[buffer(0)]],
                                device float *tape [[buffer(1)]],
                                device const float *projected [[buffer(2)]],
                                device const float *gates [[buffer(3)]],
                                device const float4 *convolution [[buffer(4)]],
                                device const float *a [[buffer(5)]],
                                device const float *bias [[buffer(6)]],
                                device const float *norm [[buffer(7)]],
                                device float *output [[buffer(8)]],
#if COPIES
                                device float *copies [[buffer(9)]],
                                constant Step &step [[buffer(10)]],
#else
                                constant Step &step [[buffer(9)]],
#endif
                                uint head [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint simd [[simdgroup_index_in_threadgroup]]) {
    // `lines` holds the values of each row until the walk puts its outputs there.
    threadgroup float4 queries[ROWS * HEAD / 4], keys[ROWS * HEAD / 4];
    threadgroup float lines[ROWS * HEAD];
    threadgroup float decays[ROWS], betas[ROWS], crosses[ROWS];

    // The parts of the tape, each with a row for every place.
    device float *taped_keys = tape + PLACES * RAW;
    device float *taped_values = taped_keys + PLACES * KEYS;
    device float *taped_betas = taped_values + PLACES * VALUES;
    device float *taped_decays = taped_betas + PLACES * HEADS;

    // Two value heads share a key head, and the first of them tapes it.
    const uint key_head = head % KEY_HEADS;
    const bool tapes_keys = head < KEY_HEADS;
    const uint rows = step.rows;

    // 1. The inputs of each row: a row to a SIMD group, four channels to a lane.
    for (uint row = simd; row < rows; row += SIMD_GROUPS) {
        const uint place = step.places[row], channel = 4 * lane;
        device const float *own = projected + row * PROJECTED;
        Taps taps;
        for (uint tap = 0; tap < 3; ++tap) {
            const uint from = step.before[row][tap];
            taps.none[tap] = from == NOTHING;
            taps.source[tap] = from < PLACES || from == NOTHING
                ? (device const float *)tape + (from % PLACES) * RAW : projected + (from - PLACES) * PROJECTED;
        }
        taps.none[3] = false;
        taps.source[3] = own;

        const uint query_at = key_head * HEAD + channel, key_at = KEYS + query_at;
        const uint value_at = 2 * KEYS + head * HEAD + channel;
        float4 query = taps.at(query_at, convolution), key = taps.at(key_at, convolution);
        const float4 value = taps.at(value_at, convolution);
        query *= precise::rsqrt(simd_sum(dot(query, query)) + EPSILON);
        key *= precise::rsqrt(simd_sum(dot(key, key)) + EPSILON);
        const float cross = simd_sum(dot(query, key));

        queries[row * HEAD / 4 + lane] = query;
        keys[row * HEAD / 4 + lane] = key;
        for (uint i = 0; i < 4; ++i) lines[row * HEAD + channel + i] = value[i];
        device float *raw = tape + place * RAW;
        keep(raw + value_at, load(own + value_at));
        keep(taped_values + place * VALUES + head * HEAD + channel, value);
        if (tapes_keys) {
            keep(raw + query_at, load(own + query_at));
            keep(raw + key_at, load(own + key_at));
            keep(taped_keys + place * KEYS + query_at, key);
        }
        if (lane == 0) {
            const float x = gates[row * 2 * HEADS + HEADS + head] + bias[head];
            const float softplus = max(x, 0.0f) + precise::log(1.0f + precise::exp(-abs(x)));
            const float decay = precise::exp(softplus * a[head]);
            const float beta = 1.0f / (1.0f + precise::exp(-gates[row * 2 * HEADS + head]));
            decays[row] = taped_decays[place * HEADS + head] = decay;
            betas[row] = taped_betas[place * HEADS + head] = beta;
            crosses[row] = cross;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. The state: the kept rows of earlier passes, then the tree of this one.
    const uint quarter = lane % 4;
    for (uint batch = 0; batch < BATCHES; ++batch) {
        const uint dimension = 8 * (batch * SIMD_GROUPS + simd) + lane / 4;
        const uint first = (head * HEAD + dimension) * HEAD / 4 + quarter;
        device float4 *stored = (device float4 *)states + first;
        Part state;
        for (uint j = 0; j < VECTORS; ++j) state.columns[j] = step.empty ? float4(0.0f) : stored[4 * j];

        for (uint i = 0; i < step.waiting; ++i) {
            const uint place = step.waiting_places[i];
            device const float4 *key = (device const float4 *)(taped_keys + place * KEYS + key_head * HEAD) + quarter;
            const float decay = taped_decays[place * HEADS + head], beta = taped_betas[place * HEADS + head];
            float4 sum = 0.0f;
            for (uint j = 0; j < VECTORS; ++j) sum = fma(state.columns[j], key[4 * j], sum);
            const float state_key = across(total(sum));
            const float value = taped_values[place * VALUES + head * HEAD + dimension];
            advance(state, key, decay, change(state_key, value, decay, beta));
        }
        if (step.store) {
            for (uint j = 0; j < VECTORS; ++j) stored[4 * j] = state.columns[j];
        }

#if SAVED > 0
        Part saved[SAVED];
#endif
#if COPIES
        const Part kept = state;
#endif
        for (uint i = 0; i < rows; ++i) {
#if COPIES
            const uint row = i, parent = step.before[row][2];
            if (parent < PLACES || parent == NOTHING) {
                state = kept;
            } else if (parent - PLACES + 1 != row) {
                device const float4 *copy = (device const float4 *)copies + (parent - PLACES) * VALUES * HEAD / 4 + first;
                for (uint j = 0; j < VECTORS; ++j) state.columns[j] = copy[4 * j];
            }
#else
            const Visit visit = step.visits[i];
            const uint row = visit.row;
#if SAVED > 0
            if (visit.restore == 1) state = saved[0];
#endif
#if SAVED > 1
            if (visit.restore == 2) state = saved[1];
#endif
#endif
            // The row's output is S'q for its own update S' = decay S + delta k',
            // which is decay S q + delta (k q). It needs no updated state.
            threadgroup const float4 *key = keys + row * HEAD / 4 + quarter;
            threadgroup const float4 *query = queries + row * HEAD / 4 + quarter;
            threadgroup float *line = lines + row * HEAD + dimension;
            const float decay = decays[row];
            float4 key_sum = 0.0f, query_sum = 0.0f;
            for (uint j = 0; j < VECTORS; ++j) {
                key_sum = fma(state.columns[j], key[4 * j], key_sum);
                query_sum = fma(state.columns[j], query[4 * j], query_sum);
            }
            const float2 products = across(float2(total(key_sum), total(query_sum)));
            const float delta = change(products.x, *line, decay, betas[row]);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (quarter == 0) *line = fma(decay, products.y, delta * crosses[row]);
#if COPIES
            advance(state, key, decay, delta);
            device float4 *copy = (device float4 *)copies + row * VALUES * HEAD / 4 + first;
            for (uint j = 0; j < VECTORS; ++j) copy[4 * j] = state.columns[j];
#else
#if SAVED > 0
            if (visit.save == 1) saved[0] = state;
#endif
#if SAVED > 1
            if (visit.save == 2) saved[1] = state;
#endif
            if (visit.advance) advance(state, key, decay, delta);
#endif
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. The norm and the gate of each output row, as in the first part.
    for (uint row = simd; row < rows; row += SIMD_GROUPS) {
        const uint at = 4 * lane;
        threadgroup const float *line = lines + row * HEAD + at;
        const float4 x = float4(line[0], line[1], line[2], line[3]) * ROOT;
        const float scale = precise::rsqrt(simd_sum(dot(x, x)) / float(HEAD) + EPSILON);
        const float4 gate = sigmoid(load(projected + row * PROJECTED + RAW + head * HEAD + at));
        keep(output + row * VALUES + head * HEAD + at, x * scale * load(norm + at) * gate);
    }
}

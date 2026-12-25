#include <metal_stdlib>
using namespace metal;

// The recurrent step of a block for the rows of a tree, one value head to a group.
// ../../recurrent-step.md explains it, and recurrent.rs lays out the buffers and
// `Step`.
//
// A kept row has to leave the same bits in the state whether it was checked alone,
// in a chain or in a tree, and whether its update is applied now or in a later
// pass. So every sum of an update has a fixed order and only the written operations
// are fused. The host compiles this source with `safe_library`.
#pragma METAL fp contract(off)

//   ROWS         the most rows of a pass, a multiple of 4 up to 16
//   SIMD_GROUPS  of a group, 4, 8 or 16. Not every Mac allows groups of 16
//   ROUNDED      1 stores the output rows in BF16. Everything else stays in f32
//   SHORT_CODE   1 takes the same steps, with the same bits, in less code: loops where
//                the usual code writes a step out several times
#ifndef ROUNDED
#define ROUNDED 0
#endif
#ifndef SHORT_CODE
#define SHORT_CODE 0
#endif

constant constexpr uint HEAD = 128, HEADS = 32, KEY_HEADS = 16, WAITING = 16, PLACES = 32;
constant constexpr uint KEYS = KEY_HEADS * HEAD, VALUES = HEADS * HEAD, RAW = 2 * KEYS + VALUES;
constant constexpr uint PROJECTED = RAW + VALUES;
constant constexpr float EPSILON = 1e-6f, ROOT = 0.08838834764831845f;
constant constexpr uchar NOTHING = 255;

struct Step {
    uchar rows, waiting, store, empty;
    uchar waiting_places[WAITING];
    uchar places[16];
    uchar before[16][3];
};

// Each lane holds 32 columns of a state row, so four lanes hold a row and a SIMD
// group eight rows. Vector `j` of a lane starts at column `16 j + 4 (lane % 4)`.
constant constexpr uint VECTORS = 8;
constant constexpr uint BATCHES = HEAD / (8 * SIMD_GROUPS), TERMS = ROWS + WAITING;
constant constexpr uint TURNS = (ROWS + SIMD_GROUPS - 1) / SIMD_GROUPS;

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

#if ROUNDED
typedef bfloat Output;
inline void keep(device bfloat *values, float4 x) { *(device bfloat4 *)values = bfloat4(x); }
#else
typedef float Output;
#endif

#if !SHORT_CODE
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
#endif

kernel void lwie_recurrent_step(device float *states [[buffer(0)]],
                                device float *tape [[buffer(1)]],
                                device const float *projected [[buffer(2)]],
                                device const float *gates [[buffer(3)]],
                                device const float4 *convolution [[buffer(4)]],
                                device const float *a [[buffer(5)]],
                                device const float *bias [[buffer(6)]],
                                device const float *norm [[buffer(7)]],
                                device Output *output [[buffer(8)]],
                                constant Step &step [[buffer(9)]],
                                uint head [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint simd [[simdgroup_index_in_threadgroup]]) {
#if SHORT_CODE
    // The queries, the keys and the values of the rows. The outputs take the place of
    // the keys.
    constexpr uint LINES = ROWS * HEAD / 4;
    threadgroup float4 held[3 * LINES];
    threadgroup float4 *queries = held, *keys = held + LINES;
    threadgroup const float *values = (threadgroup const float *)(held + 2 * LINES);
#else
    // `lines` holds the values of each row until its outputs take their place.
    threadgroup float4 queries[ROWS * HEAD / 4], keys[ROWS * HEAD / 4];
    threadgroup float lines[ROWS * HEAD];
#endif
    threadgroup float decays[ROWS], betas[ROWS];
    // What each row takes of the values of the rows of the pass, then of those that wait.
    threadgroup float coefficients[ROWS * TERMS];

    // The parts of the tape, each with a row for every place.
    device float *taped_keys = tape + PLACES * RAW;
    device float *taped_values = taped_keys + PLACES * KEYS;
    device float *taped_betas = taped_values + PLACES * VALUES;
    device float *taped_decays = taped_betas + PLACES * HEADS;

    // Two value heads share a key head, and the first of them tapes it.
    const uint key_head = head % KEY_HEADS;
    const bool tapes_keys = head < KEY_HEADS;
    const uint rows = step.rows;

#if SHORT_CODE
    const uint channel = 4 * lane;

    // 1. The inputs of each row, as in the usual code, one after another.
#pragma nounroll
    for (uint row = simd; row < rows; row += SIMD_GROUPS) {
        const uint place = step.places[row];
        device const float *own = projected + row * PROJECTED;
#pragma nounroll
        for (uint part = 0; part < 3; ++part) {
            const bool is_value = part == 2;
            const uint line = (is_value ? head : key_head) * HEAD + channel, at = part * KEYS + line;
            float4 x = 0.0f;
#pragma nounroll
            for (uint tap = 0; tap < 4; ++tap) {
                const uint from = tap < 3 ? step.before[row][tap] : PLACES + row;
                device const float *source = from < PLACES || from == NOTHING
                    ? (device const float *)tape + (from % PLACES) * RAW : projected + (from - PLACES) * PROJECTED;
                device const float *weights = (device const float *)(convolution + at) + tap;
                const float4 taken = from == NOTHING ? 0.0f : load(source + at);
                x += float4(weights[0], weights[4], weights[8], weights[12]) * taken;
            }
            x *= sigmoid(x);
            if (!is_value) x *= precise::rsqrt(simd_sum(dot(x, x)) + EPSILON);
            held[part * LINES + row * HEAD / 4 + lane] = x;
            if (is_value || tapes_keys) {
                keep(tape + place * RAW + at, load(own + at));
                if (part > 0) keep((is_value ? taped_values + place * VALUES : taped_keys + place * KEYS) + line, x);
            }
        }
        if (lane == 0) {
            const float x = gates[row * 2 * HEADS + HEADS + head] + bias[head];
            const float decay = exponential(softplus(x) * a[head]);
            const float beta = 1.0f / (1.0f + exponential(-gates[row * 2 * HEADS + head]));
            decays[row] = taped_decays[place * HEADS + head] = decay;
            betas[row] = taped_betas[place * HEADS + head] = beta;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Each query goes back over the rows before it in the pass, and then over the
    // kept rows that wait. Only its own SIMD group reads a query here.
    const uint carried = step.store ? 0 : step.waiting;
#pragma nounroll
    for (uint row = simd; row < rows; row += SIMD_GROUPS) {
        threadgroup float *own = coefficients + row * TERMS;
        float4 z = queries[row * HEAD / 4 + lane];
        if (lane < ROWS) own[lane] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // The rows of the pass are the terms from 0, and those that wait from ROWS on.
        constexpr uint NONE = 255;
        uint at = row;
#pragma nounroll
        for (;;) {
            float4 key;
            float beta, decay;
            uint before = at == ROWS ? NONE : at - 1;
            if (at < ROWS) {
                key = keys[at * HEAD / 4 + lane];
                beta = betas[at];
                decay = decays[at];
                const uint parent = step.before[at][2];
                before = parent >= PLACES && parent != NOTHING ? parent - PLACES : carried > 0 ? ROWS + carried - 1 : NONE;
            } else {
                const uint place = step.waiting_places[at - ROWS];
                key = load(taped_keys + place * KEYS + key_head * HEAD + channel);
                beta = taped_betas[place * HEADS + head];
                decay = taped_decays[place * HEADS + head];
            }
            const float c = beta * simd_sum(dot(key, z));
            z = decay * fma(-c, key, z);
            if (lane == 0) own[at] = c;
            if (before == NONE) break;
            at = before;
        }
        queries[row * HEAD / 4 + lane] = z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#else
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
            const float decay = exponential(softplus(x) * a[head]);
            const float beta = 1.0f / (1.0f + exponential(-gates[row * 2 * HEADS + head]));
            decays[row] = taped_decays[place * HEADS + head] = decay;
            betas[row] = taped_betas[place * HEADS + head] = beta;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. The queries. With `c = beta (k z)` the update of a row turns `S' z` into
    // `S (decay (z - c k)) + c v`. So a query goes back over the rows before it, and
    // the state before the pass gives the output. A pass that does not store the
    // state goes back over the kept rows that wait too.
    const uint carried = step.store ? 0 : step.waiting;
    float4 turned[TURNS];
    for (uint turn = 0; turn < TURNS; ++turn) {
        const uint row = simd + turn * SIMD_GROUPS;
        if (row >= rows) continue;
        threadgroup float *own = coefficients + row * TERMS;
        float4 z = queries[row * HEAD / 4 + lane];
        if (lane < ROWS) own[lane] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint at = row;;) {
            const float4 key = keys[at * HEAD / 4 + lane];
            const float c = betas[at] * simd_sum(dot(key, z));
            z = decays[at] * fma(-c, key, z);
            if (lane == 0) own[at] = c;
            const uint parent = step.before[at][2];
            if (parent < PLACES || parent == NOTHING) break;
            at = parent - PLACES;
        }
        for (uint i = carried; i-- > 0;) {
            const uint place = step.waiting_places[i];
            const float4 key = load(taped_keys + place * KEYS + key_head * HEAD + 4 * lane);
            const float c = taped_betas[place * HEADS + head] * simd_sum(dot(key, z));
            z = taped_decays[place * HEADS + head] * fma(-c, key, z);
            if (lane == 0) own[ROWS + i] = c;
        }
        turned[turn] = z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint turn = 0; turn < TURNS; ++turn) {
        const uint row = simd + turn * SIMD_GROUPS;
        if (row < rows) queries[row * HEAD / 4 + lane] = turned[turn];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

    // 3. The state: the kept rows that it takes now, then the products.
    const uint quarter = lane % 4;
#if SHORT_CODE
#pragma nounroll
    for (uint batch = 0; batch < BATCHES; ++batch) {
        const uint dimension = 8 * (batch * SIMD_GROUPS + simd) + lane / 4;
        const uint first = (head * HEAD + dimension) * HEAD / 4 + quarter;
        device float4 *stored = (device float4 *)states + first;
        Part state;
        for (uint j = 0; j < VECTORS; ++j) state.columns[j] = step.empty ? float4(0.0f) : stored[4 * j];
#pragma nounroll
        for (uint i = 0; i < step.waiting - carried; ++i) {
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
#pragma nounroll
        for (uint row = 0; row < rows; ++row) {
            threadgroup const float4 *query = queries + row * HEAD / 4 + quarter;
            threadgroup const float *takes = coefficients + row * TERMS;
            float4 sums = 0.0f;
            for (uint j = 0; j < VECTORS; ++j) sums = fma(state.columns[j], query[4 * j], sums);
            float sum = total(sums);
            // A lane adds every fourth term: rows up to this one, and then those that wait.
#pragma nounroll
            for (uint i = quarter;; i += 4) {
                if (i > row && i < ROWS) i = ROWS + quarter;
                if (i >= ROWS + carried) break;
                const float value = i < ROWS ? values[i * HEAD + dimension]
                                             : taped_values[step.waiting_places[i - ROWS] * VALUES + head * HEAD + dimension];
                sum = fma(takes[i], value, sum);
            }
            sum = across(sum);
            if (quarter == 0) ((threadgroup float *)keys)[row * HEAD + dimension] = sum;
        }
    }
#else
    for (uint batch = 0; batch < BATCHES; ++batch) {
        const uint dimension = 8 * (batch * SIMD_GROUPS + simd) + lane / 4;
        const uint first = (head * HEAD + dimension) * HEAD / 4 + quarter;
        device float4 *stored = (device float4 *)states + first;
        Part state;
        for (uint j = 0; j < VECTORS; ++j) state.columns[j] = step.empty ? float4(0.0f) : stored[4 * j];

        for (uint i = 0; i < step.waiting - carried; ++i) {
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

        // A quarter of the values, before the outputs take their place.
        float own[ROWS / 4], waiting[WAITING / 4];
        for (uint i = quarter; i < rows; i += 4) own[i / 4] = lines[i * HEAD + dimension];
        for (uint i = quarter; i < carried; i += 4) {
            waiting[i / 4] = taped_values[step.waiting_places[i] * VALUES + head * HEAD + dimension];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint row = 0; row < rows; ++row) {
            threadgroup const float4 *query = queries + row * HEAD / 4 + quarter;
            threadgroup const float *takes = coefficients + row * TERMS;
            float4 sums = 0.0f;
            for (uint j = 0; j < VECTORS; ++j) sums = fma(state.columns[j], query[4 * j], sums);
            float sum = total(sums);
            for (uint i = quarter; i <= row; i += 4) sum = fma(takes[i], own[i / 4], sum);
            for (uint i = quarter; i < carried; i += 4) sum = fma(takes[ROWS + i], waiting[i / 4], sum);
            sum = across(sum);
            if (quarter == 0) lines[row * HEAD + dimension] = sum;
        }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. The norm and the gate of each output row, as in the first part.
#if SHORT_CODE
#pragma nounroll
#endif
    for (uint row = simd; row < rows; row += SIMD_GROUPS) {
        const uint at = 4 * lane;
#if SHORT_CODE
        const float4 x = keys[row * HEAD / 4 + lane] * ROOT;
#else
        threadgroup const float *line = lines + row * HEAD + at;
        const float4 x = float4(line[0], line[1], line[2], line[3]) * ROOT;
#endif
        const float scale = precise::rsqrt(simd_sum(dot(x, x)) / float(HEAD) + EPSILON);
        const float4 gate = sigmoid(load(projected + row * PROJECTED + RAW + head * HEAD + at));
        keep(output + row * VALUES + head * HEAD + at, x * scale * load(norm + at) * gate);
    }
}

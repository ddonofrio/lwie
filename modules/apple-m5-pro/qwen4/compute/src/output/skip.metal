#include <metal_stdlib>
using namespace metal;
// One formula has to give the same bits in both kernels that score.
#pragma METAL fp contract(off)

// Finds the exact scores of the tokens that can be among the best, from
// estimates that lack the two low bits of each code. src/output/head.rs explains
// the steps and the bound, and src/output/parts.rs the order of the matrix.
// Compiled in safe math.
//
//   SIMDS    SIMD groups in a threadgroup of the last kernel. Each takes a block
//            of 32 tokens
//   ROUNDED  1 the rows are stored in BF16, 0 in FP32
#ifndef SIMDS
#define SIMDS 4
#endif
#ifndef ROUNDED
#define ROUNDED 0
#endif

constant constexpr uint WIDTH = 32, RUN = 64, BLOCK_INPUTS = 256, MOST_BLOCKS = 8, MOST_ROWS = 16;
constant constexpr uint HIGH_BYTES = 146, CODE_BYTES = 128;
constant constexpr uint NO_KEY = 0, NO_TOKEN = 0xFFFFFFFF;
// What rounding can add to a bound: see src/output/head.rs.
constant constexpr float ROUNDING = 1.0001f, SMALLEST = 1e-15f;

struct Shape {
    uint vocabulary, blocks, rows, inputs;
    uint score_stride, input_stride;  // values between two rows
    uint keep;
    uint admitted;  // whether there is a mask, with a bit for each token
    uint skip;      // 0 gives every token its exact score
};

// Four inputs of a row.
#if ROUNDED
typedef ushort4 Value;
inline float4 value_of(Value stored) { return as_type<float4>(uint4(stored) << 16); }
#else
typedef float4 Value;
inline float4 value_of(Value stored) { return stored; }
#endif

inline uint key_of(float score) {
    const uint bits = as_type<uint>(score), size = bits & 0x7FFFFFFFu;
    if (size > 0x7F800000u) return NO_KEY;
    if (size == 0) return 0x80000000u;
    return bits >> 31 ? ~bits : bits | 0x80000000u;
}

inline float score_of(uint key) { return as_type<float>(key >> 31 ? key & 0x7FFFFFFFu : ~key); }

// ---- the norm of each 256 inputs of a row ----

// A SIMD group takes a block of inputs, and a threadgroup a row.
kernel void lwie_skip_norms(device const Value *input [[buffer(0)]],
                            device float *norms [[buffer(1)]],
                            constant Shape &shape [[buffer(2)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint block [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    float square = 0.0f;
    if (block < shape.inputs / BLOCK_INPUTS) {
        device const Value *values = input + (row * shape.input_stride + block * BLOCK_INPUTS) / 4 + lane * 2;
        const float4 first = value_of(values[0]), second = value_of(values[1]);
        square = dot(first, first) + dot(second, second);
    }
    const float norm = sqrt(simd_sum(square)) * ROUNDING + SMALLEST;
    if (lane == 0) norms[row * MOST_BLOCKS + block] = norm;
}

// ---- the products of the low bits ----

struct Low {
    float4 scale;
    uint4 bits;
};

// The 64 inputs of a lane, for one token.
inline Low low_bits(device const uchar *high, device const uint4 *low, constant Shape &shape, uint token, uint lane) {
    Low result = {0.0f, 0u};
    if (lane >= shape.inputs / RUN) return result;
    const uint tile = token / WIDTH, place = token % WIDTH, lanes = min(WIDTH, shape.vocabulary - tile * WIDTH);
    device const uchar *header = high + tile * WIDTH * (shape.inputs / BLOCK_INPUTS) * HIGH_BYTES
        + lane / 4 * lanes * HIGH_BYTES + lanes * CODE_BYTES;
    device const char *factors = (device const char *)header + place * 16 + lane % 4 * 4;
    const float scale = float(*(device const half *)(header + lanes * 16 + place * 2));
    result.scale = scale * float4(factors[0], factors[1], factors[2], factors[3]);
    result.bits = low[token * (shape.inputs / RUN) + lane];
    return result;
}

// What the low bits add to the estimate of a token. The whole SIMD group calls it
// for one token and one row. Two bits stand for -1.5, -0.5, 0.5 and 1.5.
inline float low_score(thread const Low &from, device const Value *input, constant Shape &shape, uint row, uint lane) {
    float sum = 0.0f;
    if (lane < shape.inputs / RUN) {
        device const Value *values = input + (row * shape.input_stride + lane * RUN) / 4;
#pragma unroll
        for (uint group = 0; group < 4; ++group) {
            float4 part = 0.0f;
#pragma unroll
            for (uint w = 0; w < 4; ++w)
                part += (float4(as_type<uchar4>((from.bits[group] >> (w * 2)) & 0x03030303u)) - 1.5f) * value_of(values[group * 4 + w]);
            sum += (part.x + part.y + part.z + part.w) * from.scale[group];
        }
    }
    return simd_sum(sum);
}

// ---- the score that a token has to reach ----

// A threadgroup of eight SIMD groups takes a row. Its seeds are the tokens with the
// best estimates, and all of them are admitted, so the lowest of their exact scores
// is a cutoff that `keep` tokens reach.
kernel void lwie_skip_cutoff(device const uchar *high [[buffer(0)]],
                             device const uint4 *low [[buffer(1)]],
                             device const Value *input [[buffer(2)]],
                             device const float *scores [[buffer(3)]],
                             device const uint2 *seeds [[buffer(4)]],
                             device float *cutoffs [[buffer(5)]],
                             constant Shape &shape [[buffer(6)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float lowest[8];
    float least = INFINITY;
    for (uint seed = simd; seed < shape.keep; seed += 8) {
        const uint token = seeds[row * shape.keep + seed].x;
        if (token == NO_TOKEN || !shape.skip) {
            least = -INFINITY;
            break;
        }
        const Low bits = low_bits(high, low, shape, token, lane);
        const float score = scores[row * shape.score_stride + token] + low_score(bits, input, shape, row, lane);
        // A score that is no number makes every token stay.
        least = score >= least ? least : score > -INFINITY ? score : -INFINITY;
    }
    if (lane == 0) lowest[simd] = least;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0 && lane == 0) {
#pragma unroll
        for (uint i = 0; i < 8; ++i) least = min(least, lowest[i]);
        cutoffs[row] = least;
    }
}

// ---- the exact scores of the tokens that can reach it ----

inline float bound(device const half *weights, device const float *inputs) {
    const float first = dot(float4(((device const half4 *)weights)[0]), ((device const float4 *)inputs)[0]);
    return (first + dot(float4(((device const half4 *)weights)[1]), ((device const float4 *)inputs)[1])) * ROUNDING;
}

// Puts the exact scores of the tokens that stay in place of their estimates, and
// their best key in place of that of the block. The other estimates and keys remain.
// They do no harm: each is below the cutoff, which `keep` exact scores reach.
kernel void lwie_skip_scores(device const uchar *high [[buffer(0)]],
                             device const uint4 *low [[buffer(1)]],
                             device const Value *input [[buffer(2)]],
                             device float *scores [[buffer(3)]],
                             device const uint *mask [[buffer(4)]],
                             device uint *keys [[buffer(5)]],
                             device const half *token_norms [[buffer(6)]],
                             device const half *block_norms [[buffer(7)]],
                             device const float *input_norms [[buffer(8)]],
                             device const float *cutoffs [[buffer(9)]],
                             constant Shape &shape [[buffer(10)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint block = group * SIMDS + simd;
    if (block >= shape.blocks) return;

    // Each lane judges the whole block for one row. `>=` is not used, because a
    // number that is none has to stay.
    bool open = false;
    if (lane < shape.rows) {
        const uint key = keys[lane * shape.blocks + block];
        open = key != NO_KEY
            && !(score_of(key) + bound(block_norms + block * MOST_BLOCKS, input_norms + lane * MOST_BLOCKS) < cutoffs[lane]);
    }
    const uint rows = simd_or(uint(open) << lane % 32);
    if (rows == 0) return;

    // Each lane judges its token for the rows that are left.
    const uint token = block * WIDTH + lane;
    const bool inside = token < shape.vocabulary;
    float estimates[MOST_ROWS], sums[MOST_ROWS];
    uint wanted = 0;
    if (inside) {
        for (uint left = rows; left; left &= left - 1) {
            const uint row = ctz(left);
            if (shape.admitted && !((mask[row * shape.blocks + block] >> lane) & 1u)) continue;
            estimates[row] = scores[row * shape.score_stride + token];
            if (!(estimates[row] + bound(token_norms + token * MOST_BLOCKS, input_norms + row * MOST_BLOCKS) < cutoffs[row]))
                wanted |= 1u << row;
        }
    }

    // The group scores the tokens that stay one after another.
    for (uint left = simd_or(uint(wanted != 0) << lane); left; left &= left - 1) {
        const uint other = ctz(left);
        const Low bits = low_bits(high, low, shape, block * WIDTH + other, lane);
        for (uint own = simd_broadcast(wanted, ushort(other)); own; own &= own - 1) {
            const uint row = ctz(own);
            const float sum = low_score(bits, input, shape, row, lane);
            if (lane == other) sums[row] = sum;
        }
    }

    for (uint left = rows; left; left &= left - 1) {
        const uint row = ctz(left);
        uint key = NO_KEY;
        if ((wanted >> row) & 1u) {
            const float score = estimates[row] + sums[row];
            scores[row * shape.score_stride + token] = score;
            key = key_of(score);
        }
        const uint best = simd_max(key);
        if (lane == 0) keys[row * shape.blocks + block] = best;
    }
}

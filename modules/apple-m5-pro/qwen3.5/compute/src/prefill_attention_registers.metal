#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr uint BLOCK_HEAD = 256;
constant constexpr uint BLOCK_THREADS = 128;

#define P27_STRICT_COMBINE 1
struct ScorePacks { float4 a, b, c, d; };

inline ScorePacks permute_packs(ScorePacks p, uint lane) {
    const bool4 lo((lane & 1) != 0), hi((lane & 8) != 0);
    const float4 a = select(p.a, p.b, lo), b = select(p.b, p.a, lo);
    const float4 c = select(p.c, p.d, lo), d = select(p.d, p.c, lo);
    return {select(a, c, hi), select(b, d, hi), select(c, a, hi), select(d, b, hi)};
}

template<uint M>
inline float4 exchange_pack(float4 x) {
    return float4(simd_shuffle_xor(x.x, M), simd_shuffle_xor(x.y, M),
                  simd_shuffle_xor(x.z, M), simd_shuffle_xor(x.w, M));
}

// The lane bits are {1,8}. For local lane i, send pack i XOR k to the
// peer with relative lane mask k, then recover the four source packs in order.
inline ScorePacks transpose_packs(ScorePacks x, uint lane) {
    const ScorePacks p = permute_packs(x, lane);
    return permute_packs({p.a, exchange_pack<1>(p.b), exchange_pack<8>(p.c), exchange_pack<9>(p.d)}, lane);
}

inline uint fragment_index(uint t) {
    return ((t >> 5) & 1) + ((t & 8) >> 2);
}

inline uint fragment_row(uint t) {
    return (t >> 6) * 16 + ((t >> 1) & 3) + ((t >> 2) & 4) + ((t & 1) * 8);
}

inline uint2 register_origin(uint t, uint pack) {
    const uint row = (t >> 6) * 16 + ((t >> 1) & 3) + ((t >> 2) & 4) + ((pack & 1) * 8);
    const uint part = ((t >> 5) & 1) + (pack & 2);
    const uint quarter = (t & 1) + ((t & 8) >> 2);
    return uint2(part * 16 + quarter * 4, row);
}

inline float4 prepare_pack(float4 scores, uint start, uint own, bool uniform) {
    const float to_base2 = 0.0625f * M_LOG2E_F;
    const float4 x = scores * to_base2;
    if (uniform) return x;
    return select(float4(-INFINITY), x, uint4(start, start+1, start+2, start+3) <= own);
}

inline float max_pack_in_order(float maximum, float4 x) {
    for (uint j = 0; j < 4; ++j) maximum = max(maximum, x[j]);
    return maximum;
}

template<bool Debug = false>
inline float write_pack_in_order(float sum, float4 scores, float next, threadgroup half *weights,
                                 device uint *raw_exp = nullptr) {
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        const float e = exp2(scores[j] - next);
        if (Debug) raw_exp[j] = as_type<uint>(e);
        weights[j] = half(e);
        sum += e;
    }
    return sum;
}

inline float combine_fragments(float a, float b, float c, float d) {
#ifdef P27_STRICT_COMBINE
    #pragma clang fp reassociate(off)
#endif
    return (a + b) + (c + d);
}

template<bool Debug = false>
inline void fragment_softmax(
    ScorePacks scores, uint first, uint p0, uint live, uint key0, uint t,
    threadgroup float *stats, threadgroup half *weights,
    threadgroup float2 *max_peers, threadgroup float2 *sum_peers,
    threadgroup uint *rescaled, device uint *debug = nullptr, device uint *raw_exp = nullptr
) {
    const uint row = fragment_row(t), part = fragment_index(t);
    const uint side = part & 1;
    const bool upper = (part & 2) != 0;
    const uint own = first + p0 + min(row / 4, live - 1);
    const bool uniform = key0 + 64 <= first + p0 + 1;
    const uint col = key0 + part * 16;
    scores.a = prepare_pack(scores.a, col, own, uniform);
    scores.b = prepare_pack(scores.b, col + 4, own, uniform);
    scores.c = prepare_pack(scores.c, col + 8, own, uniform);
    scores.d = prepare_pack(scores.d, col + 12, own, uniform);
    float m = max_pack_in_order(-INFINITY, scores.a);
    m = max_pack_in_order(m, scores.b);
    m = max_pack_in_order(m, scores.c);
    m = max_pack_in_order(m, scores.d);
    const float opposite = simd_shuffle_xor(m, 8);
    if (!upper) max_peers[2 * row + side] = float2(m, opposite);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float2 peers = max_peers[2 * row + (side ^ 1)];
    m = max(max(m, upper ? peers.y : peers.x), max(opposite, upper ? peers.x : peers.y));
    const float old = stats[row];
    constexpr float LAZY = 8.0f;
    const float next = m > old + LAZY ? m : old;
    threadgroup half *p = weights + 64 * row + part * 16;
    device uint *e = Debug ? raw_exp + row * 64 + part * 16 : nullptr;
    float l = write_pack_in_order<Debug>(0.0f, scores.a, next, p, e);
    l = write_pack_in_order<Debug>(l, scores.b, next, p + 4, Debug ? e + 4 : nullptr);
    l = write_pack_in_order<Debug>(l, scores.c, next, p + 8, Debug ? e + 8 : nullptr);
    l = write_pack_in_order<Debug>(l, scores.d, next, p + 12, Debug ? e + 12 : nullptr);
    if (Debug) debug[row * 4 + part] = as_type<uint>(l);
    const float opposite_l = simd_shuffle_xor(l, 8);
    if (part == 1) sum_peers[row] = float2(l, opposite_l);
    const bool changed = simd_any(next != old);
    if ((t & 31) == 0) rescaled[t >> 5] = changed;
    if (part == 0) stats[64 + row] = exp2(old - next);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0) {
        const float2 peer_l = sum_peers[row];
        if (Debug) {
            device uint4 *operands = reinterpret_cast<device uint4 *>(debug+128);
            operands[row] = as_type<uint4>(float4(l, peer_l.x, opposite_l, peer_l.y));
        }
        l = combine_fragments(l, peer_l.x, opposite_l, peer_l.y);
        stats[row] = next;
        stats[32 + row] = fma(stats[32 + row], stats[64 + row], l);
    }
}

kernel void lwie_prefill_attention_block_half_registers(
    device const float *query_gate [[buffer(0)]], device const half *keys [[buffer(1)]],
    device const half *values [[buffer(2)]], device float *output [[buffer(3)]],
    constant uint2 &p [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
    constexpr uint R = 8, C = 64;
    threadgroup half qs[4 * R * BLOCK_HEAD];
    threadgroup half weights[4 * R * C];
    threadgroup float stats[3 * 4 * R];
    threadgroup uint rescaled[4];
    threadgroup float2 max_peers[64], sum_peers[32];

    constexpr uint ROWS = 4 * R;
    const uint first = p.x, n = p.y;
    const uint tiles = (n + R - 1) / R;
    const uint kv = group / tiles;
    const uint tile = group % tiles;
    const uint p0 = tile * R;
    const uint live = min(R, n - p0);
    // Keys visible to the threadgroup's last live position.
    const uint visible = first + p0 + live;
    threadgroup float *maximum = stats, *sum = stats + ROWS, *scale = stats + 2 * ROWS;

    // Stage the queries as FP16; rows past the block are zero.
    for (uint i = t; i < ROWS * BLOCK_HEAD / 4; i += BLOCK_THREADS) {
        const uint row = i / (BLOCK_HEAD / 4), col = i % (BLOCK_HEAD / 4) * 4;
        const uint position = row / 4, head = kv * 4 + row % 4;
        float4 q = 0.0f;
        if (position < live) {
            q = *(device const float4 *)(query_gate + (p0 + position) * 8192 + head * 512 + col);
        }
        *(threadgroup half4 *)(qs + row * BLOCK_HEAD + col) = half4(q);
    }
    if (t < ROWS) { maximum[t] = -INFINITY; sum[t] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto Q = tensor(qs, dextents<int, 2>(BLOCK_HEAD, ROWS), array<int, 2>{1, BLOCK_HEAD});
    auto K = tensor((device half *)keys + kv * BLOCK_HEAD, dextents<int, 2>(BLOCK_HEAD, visible), array<int, 2>{1, 1024});
    auto V = tensor((device half *)values + kv * BLOCK_HEAD, dextents<int, 2>(BLOCK_HEAD, visible), array<int, 2>{1, 1024});
    auto P = tensor(weights, dextents<int, 2>(C, ROWS), array<int, 2>{1, C});

    // S = Q K^T over one chunk; O = P V over the same chunk, accumulated.
    matmul2d<matmul2d_descriptor(ROWS, C, BLOCK_HEAD, false, true, false),
             execution_simdgroups<BLOCK_THREADS / 32>> qk;
    matmul2d<matmul2d_descriptor(ROWS, BLOCK_HEAD, C, false, false, false,
                                 matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<BLOCK_THREADS / 32>> pv;
    auto O = pv.template get_destination_cooperative_tensor<decltype(P), decltype(V), float>();
    #pragma unroll
    for (uint16_t i = 0; i < O.get_capacity(); ++i) {
        if (O.is_valid_element(i)) O[i] = 0.0f;
    }

    for (uint key0 = 0; key0 < visible; key0 += C) {
        auto Kc = K.slice(0, key0);
        auto S = qk.template get_destination_cooperative_tensor<decltype(Q), decltype(Kc), float>();
        qk.run(Q, Kc, S);
        const ScorePacks original = {float4(S[0],S[1],S[2],S[3]), float4(S[4],S[5],S[6],S[7]),
                                     float4(S[8],S[9],S[10],S[11]), float4(S[12],S[13],S[14],S[15])};
        fragment_softmax(transpose_packs(original, t), first, p0, live, key0, t,
                         stats, weights, max_peers, sum_peers, rescaled);
        if (rescaled[0] | rescaled[1] | rescaled[2] | rescaled[3]) {
            #pragma unroll
            for (uint16_t i = 0; i < O.get_capacity(); ++i) {
                if (O.is_valid_element(i)) O[i] *= scale[O.get_multidimensional_index(i)[1]];
            }
        }
        auto Vc = V.slice(0, key0);
        pv.run(P, Vc, O);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint16_t i = 0; i < O.get_capacity(); ++i) {
        if (!O.is_valid_element(i)) continue;
        const auto at = O.get_multidimensional_index(i);
        const uint col = at[0], r = at[1], position = r / 4, head = kv * 4 + r % 4;
        if (position >= live) continue;
        const float gate = query_gate[(p0 + position) * 8192 + head * 512 + BLOCK_HEAD + col];
        output[(p0 + position) * 4096 + head * BLOCK_HEAD + col] = (O[i] / sum[r]) / (1.0f + exp(-gate));
    }
}

// Append only to the same optional library as the register-resident reader.
kernel void lwie_prefill_attention_block_half_registers_probe(
    device uint *status [[buffer(0)]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup half unused_queries[32 * 256];
    // These tensors establish operand types only. The probe reads no inputs.
    auto Q = tensor(unused_queries, dextents<int, 2>(256, 32), array<int, 2>{1, 256});
    auto K = tensor(reinterpret_cast<device half *>(status), dextents<int, 2>(256, 64),
                    array<int, 2>{1, 1024});
    auto Kc = K.slice(0, 0);
    matmul2d<matmul2d_descriptor(32, 64, 256, false, true, false), execution_simdgroups<4>> qk;
    auto scores = qk.get_destination_cooperative_tensor<decltype(Q), decltype(Kc), float>();
    bool matches = scores.get_capacity() == 16;
    for (uint i = 0; i < scores.get_capacity(); ++i) {
        if (!scores.is_valid_element(i)) {
            matches = false;
            continue;
        }
        const uint2 expected = register_origin(t, i / 4) + uint2(i % 4, 0);
        const auto actual = scores.get_multidimensional_index(i);
        matches &= uint(actual[0]) == expected.x && uint(actual[1]) == expected.y;
    }
#ifdef LWIE_TEST_REGISTER_LAYOUT_MISMATCH
    if (t == 0) matches = false;
#endif
    status[t] = matches ? 1u : 0u;
}

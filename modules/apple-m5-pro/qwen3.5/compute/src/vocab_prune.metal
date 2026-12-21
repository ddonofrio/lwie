#include <metal_stdlib>
using namespace metal;

constant uint LWIE_HEAD_ROWS = 248320;
constant uint LWIE_HEAD_BLOCKS = 128;

kernel void lwie_vocab_norm(device const float *x [[buffer(0)]], device float *norm [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    float sum = 0;
    uint invalid = 0;
    for (uint i = tid; i < 4096; i += 128) {
        const float v = x[i];
        const bool safe = (as_type<uint>(v) & 0x7fffffffu) <= 0x47800000u;
        invalid |= uint(!safe);
        const float a = safe ? v : 0.0f;
        sum = fma(a, a, sum);
    }
    const float s = simd_sum(sum);
    const uint bad = simd_max(invalid);
    threadgroup float sums[4];
    threadgroup uint flags[4];
    if (lane == 0) { sums[sg] = s; flags[sg] = bad; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        const bool safe = (flags[0] | flags[1] | flags[2] | flags[3]) == 0;
        // 32 FMAs, at most 31 lane additions, 3 group additions and sqrt.
        // Inflate beyond this error; the floor covers tiny flushed inputs.
        *norm = safe ? sqrt((sums[0] + sums[1]) + (sums[2] + sums[3])) * 1.00001f + 1e-12f : -1.0f;
    }
}

kernel void lwie_vocab_high(
    device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float2 *norms [[buffer(2)]], device float *partial [[buffer(3)]],
    device float *bounds [[buffer(4)]], device const float *norm [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tg * 4 + sg;
    const float xn = *norm;
    if (xn < 0.0f) {
        if (lane == 0) { partial[row] = 0; bounds[row] = INFINITY; }
        return;
    }
    const ulong base = ulong(row) * LWIE_HEAD_BLOCKS * 18;
    const uint chunk = (lane & 3) * 8;
    float total = 0;
    for (uint block = lane >> 2; block < LWIE_HEAD_BLOCKS; block += 8) {
        device const uchar *q = w + base + ulong(block) * 18;
        const ushort scaleBits = ushort(ushort(q[0]) | (ushort(q[1]) << 8));
        float dot = 0;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            const uint pos = chunk + j;
            const uint bin = (q[2 + (pos >> 1)] >> ((pos & 1) * 4)) & 15;
            dot = fma(float(bin) * 16.0f - 120.5f, x[block * 32 + pos], dot);
        }
        total = fma(dot, float(as_type<half>(scaleBits)), total);
    }
    const float score = simd_sum(total);
    if (lane == 0) {
        const float2 r = norms[row];
        partial[row] = score;
        // Cauchy bounds the omitted low plane. Each dot rounds through at most
        // 8 local FMAs, 16 scale FMAs and 31 SIMD adds. For both dots together,
        // gamma(55) * (2 * original + residual) plus arithmetic rounding
        // is smaller than the relative margin below. The additive margin
        // covers FP32 subnormal flushing (including across half-scale FMAs).
        bounds[row] = score + xn * (r.x + 0.00005f * (r.x + r.y)) + 0.002f;
    }
}

inline void lwie_vocab_take(thread float4 &a, thread uint4 &ids, float s, uint id) {
    for (uint j = 0; j < 4; ++j) {
        if (s > a[j] || (s == a[j] && id < ids[j])) {
            for (uint k = 3; k > j; --k) { a[k] = a[k-1]; ids[k] = ids[k-1]; }
            a[j] = s; ids[j] = id; return;
        }
    }
}

inline void lwie_vocab_merge(threadgroup float4 *vals, threadgroup uint4 *ids, uint tid) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float4 a = vals[tid], b = vals[tid + stride];
            uint4 i = ids[tid], j = ids[tid + stride];
            for (uint k = 0; k < 4; ++k) lwie_vocab_take(a, i, b[k], j[k]);
            vals[tid] = a; ids[tid] = i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void lwie_vocab_seed_tile(device const float *score [[buffer(0)]], device float4 *packed [[buffer(1)]],
    device uint4 *indices [[buffer(2)]], uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 v[128]; threadgroup uint4 a[128];
    float4 best = -INFINITY; uint4 ids = 0xffffffffu;
    for (uint k = tid; k < 1024; k += 128) {
        const uint j = group * 1024 + k;
        if (j < LWIE_HEAD_ROWS) lwie_vocab_take(best, ids, score[j], j);
    }
    v[tid] = best; a[tid] = ids;
    lwie_vocab_merge(v, a, tid);
    if (tid == 0) { packed[group] = v[0]; indices[group] = a[0]; }
}

kernel void lwie_vocab_seed_all(device const float *score [[buffer(0)]], device const uint *idx [[buffer(1)]],
    device uint4 *seed [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 v[128]; threadgroup uint4 a[128];
    float4 best = -INFINITY; uint4 ids = 0xffffffffu;
    for (uint j = tid; j < ((LWIE_HEAD_ROWS + 1023) / 1024) * 4; j += 128)
        lwie_vocab_take(best, ids, score[j], idx[j]);
    v[tid] = best; a[tid] = ids;
    lwie_vocab_merge(v, a, tid);
    if (tid == 0) *seed = a[0];
}

inline float lwie_vocab_dot(device const uchar *high, device const uchar *low,
    device const float *input, uint row, uint lane) {
    // Match lwie_q8_matvec's lane assignment, FMAs and SIMD reduction.
    float sum = 0;
    const uint chunk = (lane & 3) * 8;
    for (uint block = lane >> 2; block < LWIE_HEAD_BLOCKS; block += 8) {
        const ulong index = ulong(row) * LWIE_HEAD_BLOCKS + block;
        device const uchar *h = high + index * 18;
        device const uchar *l = low + index * 16;
        const ushort scale = ushort(ushort(h[0]) | (ushort(h[1]) << 8));
        float dot = 0;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            const uint pos = chunk + i, shift = (pos & 1) * 4;
            const uint weight = (((h[2 + (pos >> 1)] >> shift) & 15) << 4) | ((l[pos >> 1] >> shift) & 15);
            dot = fma(float(int(weight) - 128), input[block * 32 + pos], dot);
        }
        sum = fma(dot, float(as_type<half>(scale)), sum);
    }
    return simd_sum(sum);
}

kernel void lwie_vocab_exact_seed(device const uchar *high [[buffer(0)]], device const uchar *low [[buffer(1)]],
    device const float *input [[buffer(2)]], device const uint *ids [[buffer(3)]],
    device float *exact [[buffer(4)]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = ids[sg];
    const float score = row < LWIE_HEAD_ROWS ? lwie_vocab_dot(high, low, input, row, lane) : -INFINITY;
    if (lane == 0) exact[sg] = score;
}

kernel void lwie_vocab_exact_kept(device const uchar *high [[buffer(0)]], device const uchar *low [[buffer(1)]],
    device const float *input [[buffer(2)]], device const float *bounds [[buffer(3)]],
    device const float4 *exact [[buffer(4)]], device float *logits [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tg * 4 + sg;
    const float4 scores = *exact;
    const bool finite = all((as_type<uint4>(scores) & 0x7fffffffu) < 0x7f800000u);
    const float cutoff = min(min(scores.x, scores.y), min(scores.z, scores.w));
    if (finite && bounds[row] < cutoff) {
        if (lane == 0) logits[row] = -INFINITY;
        return;
    }
    const float score = lwie_vocab_dot(high, low, input, row, lane);
    if (lane == 0) logits[row] = score;
}

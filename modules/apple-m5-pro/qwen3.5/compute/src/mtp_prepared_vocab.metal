#include <metal_stdlib>
using namespace metal;
constant uint LWIE_HEAD_BLOCKS = 128;
// The safe hot path shares two adjacent high rows and each lane's
// activation fragment. The unsupported lane never poisons its peer.
inline float mtp_high_score(
    device const uchar *w, device const float *x, uint row, uint lane)
{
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
    return simd_sum(total);
}

kernel void lwie_mtp_high_pair(
    device const uchar *w [[buffer(0)]], device const float *x0 [[buffer(1)]],
    device const float *x1 [[buffer(2)]], device float *scores0 [[buffer(3)]],
    device float *scores1 [[buffer(4)]], device const float *norm0 [[buffer(5)]],
    device const float *norm1 [[buffer(6)]], constant uint &rows [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint first = (group * simds + sg) * 2;
    if (first >= rows) return;
    const bool live0 = !(*norm0 < 0.0f);
    const bool live1 = !(*norm1 < 0.0f);
    if (!(live0 && live1)) {
        for (uint r = 0; r < 2; ++r) {
            const float s0 = live0 ? mtp_high_score(w, x0, first + r, lane) : 0;
            const float s1 = live1 ? mtp_high_score(w, x1, first + r, lane) : 0;
            if (lane == 0) {
                scores0[first + r] = s0;
                scores1[first + r] = s1;
            }
        }
        return;
    }
    const uint chunk = lane & 3;
    const uint word = 1 + chunk * 2;
    float2 totals[2] = {0, 0};
    for (uint b = lane >> 2; b < LWIE_HEAD_BLOCKS; b += 8) {
        const uint i = b * 32 + chunk * 8;
        float2 xs[8];
        #pragma unroll
        for (uint k = 0; k < 8; ++k) xs[k] = float2(x0[i + k], x1[i + k]);
        #pragma unroll
        for (uint r = 0; r < 2; ++r) {
            const uint block = (first + r) * LWIE_HEAD_BLOCKS + b;
            const device ushort *h = (const device ushort *)(w + ulong(block) * 18);
            const float scale = float(as_type<half>(h[0]));
            const uint bits = uint(h[word]) | (uint(h[word + 1]) << 16);
            float2 dot = 0;
            #pragma unroll
            for (uint k = 0; k < 8; ++k) {
                const float q = float((bits >> (k * 4)) & 15) * 16.0f - 120.5f;
                dot = fma(float2(q), xs[k], dot);
            }
            totals[r] = fma(dot, float2(scale), totals[r]);
        }
    }
    #pragma unroll
    for (uint r = 0; r < 2; ++r) {
        const float2 score = simd_sum(totals[r]);
        if (lane == 0) {
            scores0[first + r] = score.x;
            scores1[first + r] = score.y;
        }
    }
}

kernel void lwie_mtp_high_solo(
    device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
    device float *scores [[buffer(2)]], device const float *norm [[buffer(3)]],
    constant uint &rows [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint first = (group * simds + sg) * 2;
    if (first >= rows) return;
    if (first + 1 == rows) {
        const float scalar = !(*norm < 0.0f) ? mtp_high_score(w, x, first, lane) : 0;
        if (lane == 0) scores[first] = scalar;
        return;
    }
    if (*norm < 0.0f) {
        if (lane == 0) { scores[first] = 0; scores[first + 1] = 0; }
        return;
    }
    const uint chunk = lane & 3;
    const uint word = 1 + chunk * 2;
    float totals[2] = {0, 0};
    for (uint b = lane >> 2; b < LWIE_HEAD_BLOCKS; b += 8) {
        const uint i = b * 32 + chunk * 8;
        float xs[8];
        #pragma unroll
        for (uint k = 0; k < 8; ++k) xs[k] = x[i + k];
        #pragma unroll
        for (uint r = 0; r < 2; ++r) {
            const uint block = (first + r) * LWIE_HEAD_BLOCKS + b;
            const device ushort *h = (const device ushort *)(w + ulong(block) * 18);
            const float scale = float(as_type<half>(h[0]));
            const uint bits = uint(h[word]) | (uint(h[word + 1]) << 16);
            float dot = 0;
            #pragma unroll
            for (uint k = 0; k < 8; ++k) {
                const float q = float((bits >> (k * 4)) & 15) * 16.0f - 120.5f;
                dot = fma(q, xs[k], dot);
            }
            totals[r] = fma(dot, scale, totals[r]);
        }
    }
    #pragma unroll
    for (uint r = 0; r < 2; ++r) {
        const float acc = simd_sum(totals[r]);
        if (lane == 0) scores[first + r] = acc;
    }
}

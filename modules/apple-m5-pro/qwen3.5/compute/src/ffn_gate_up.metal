#include <metal_stdlib>
using namespace metal;

struct LwieFfnParams { uint rows; uint blocks; };

inline float lwie_ffn_q8_scale(device const uchar *block) {
    const ushort raw = ushort(ushort(block[0]) | (ushort(block[1]) << 8));
    return float(as_type<half>(raw));
}

// A SIMD32 computes one gate/up row pair. Read each activation once per
// pair and store only SiLU(gate) * up, already ready for the down projection.
kernel void lwie_ffn_gate_up(
    device const uchar *gate [[buffer(0)]],
    device const uchar *up [[buffer(1)]],
    device const float *input [[buffer(2)]],
    device float *activated [[buffer(3)]],
    constant LwieFfnParams &params [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = group * 4 + simd_group;
    if (row >= params.rows) return;
    const ulong base = ulong(row) * ulong(params.blocks) * 34;
    float g = 0.0f, u = 0.0f;
    const uint chunk = (lane & 3u) * 8;
    for (uint block = lane >> 2; block < params.blocks; block += 8) {
#ifdef LWIE_SPLIT_FFN
        const ulong index = ulong(row) * params.blocks + block;
        const ulong scale_base = ulong(params.rows) * params.blocks * 32;
        device const uchar *g_values = gate + index * 32;
        device const uchar *u_values = up + index * 32;
        device const half *g_scales = (device const half *)(gate + scale_base);
        device const half *u_scales = (device const half *)(up + scale_base);
        const float gs = float(g_scales[index]), us = float(u_scales[index]);
#else
        const ulong offset = base + ulong(block) * 34;
        device const uchar *g_values = gate + offset + 2;
        device const uchar *u_values = up + offset + 2;
        const float gs = lwie_ffn_q8_scale(gate + offset), us = lwie_ffn_q8_scale(up + offset);
#endif
        float g_local = 0.0f, u_local = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            const float x = input[ulong(block) * 32 + chunk + i];
            g_local = fma(float(as_type<char>(g_values[chunk + i])), x, g_local);
            u_local = fma(float(as_type<char>(u_values[chunk + i])), x, u_local);
        }
        g = fma(g_local, gs, g);
        u = fma(u_local, us, u);
    }
    const float g_dot = simd_sum(g), u_dot = simd_sum(u);
    if (lane == 0) {
        const float t = exp(-abs(g_dot));
        const float silu = (g_dot >= 0.0f ? g_dot : g_dot * t) / (1.0f + t);
        activated[row] = silu * u_dot;
    }
}

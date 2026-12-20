#include <metal_stdlib>
using namespace metal;

// Only the selected row is bound. Each SIMD32 expands one packed Q8_0
// block, with a single scale load and consecutive output elements.
kernel void lwie_embedding(
    device const uchar *packed [[buffer(0)]],
    device float *hidden [[buffer(1)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint block = group * 4 + simd_group;
    const uint offset = block * 34;
    float scale = 0.0f;
    if (lane == 0) {
        const ushort raw = ushort(ushort(packed[offset]) | (ushort(packed[offset + 1]) << 8));
        scale = float(as_type<half>(raw));
    }
    scale = simd_broadcast(scale, 0);
    hidden[block * 32 + lane] = float(as_type<char>(packed[offset + 2 + lane])) * scale;
}

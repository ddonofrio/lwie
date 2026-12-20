#include <metal_stdlib>
using namespace metal;

// Four independent layer-zero output planes, stored consecutively per ID.
// Move uint4 lanes so every FP32 bit, including NaNs and signed zeros, survives.
constant uint lwie_first_vectors = (8192 + 4096 + 32 + 32) / 4;
constant uint lwie_first_groups = (lwie_first_vectors + 127) / 128;

template <bool Store>
inline void lwie_first_transfer(device uint4 *cache, device uint4 *qkv, device uint4 *z,
    device uint4 *alpha, device uint4 *beta, constant uint2 &slots, uint group, uint lane) {
    const uint column = group / lwie_first_groups;
    const uint i = (group % lwie_first_groups) * 128 + lane;
    const uint slot = slots[column];
    if (slot == 0xffffffffu || i >= lwie_first_vectors) return;

    device uint4 *pass;
    if (i < 2048) pass = qkv + column * 2048 + i;
    else if (i < 3072) pass = z + column * 1024 + i - 2048;
    else if (i < 3080) pass = alpha + column * 16 + i - 3072;
    else pass = beta + column * 16 + i - 3080;

    device uint4 *saved = cache + ulong(slot) * lwie_first_vectors + i;
    if (Store) *saved = *pass;
    else *pass = *saved;
}

#define LWIE_FIRST_ARGS device uint4 *cache [[buffer(0)]], device uint4 *qkv [[buffer(1)]], \
    device uint4 *z [[buffer(2)]], device uint4 *alpha [[buffer(3)]], device uint4 *beta [[buffer(4)]], \
    constant uint2 &slots [[buffer(5)]], uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]

kernel void lwie_first_store(LWIE_FIRST_ARGS) {
    lwie_first_transfer<true>(cache, qkv, z, alpha, beta, slots, group, lane);
}
kernel void lwie_first_load(LWIE_FIRST_ARGS) {
    lwie_first_transfer<false>(cache, qkv, z, alpha, beta, slots, group, lane);
}

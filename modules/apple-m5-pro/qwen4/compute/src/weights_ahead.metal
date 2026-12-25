#include <metal_stdlib>
using namespace metal;

// Reads a span of 16-byte words and computes nothing, so that the product after it finds
// them in a cache. A group reads 32 KiB. The write never happens on purpose, but the
// compiler cannot know, so it keeps the reads.
kernel void lwie_weights_ahead(device const uint4 *words [[buffer(0)]], device uint *sums [[buffer(1)]],
                               constant uint &count [[buffer(2)]], uint group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_threadgroup]]) {
    uint4 sum = 0;
    for (uint i = group * 2048 + lane; i < min(count, (group + 1) * 2048); i += 256) sum ^= words[i];
    if (sum.x == 0x9e3779b9u && sum.y == sum.z && sum.w == 0x7f4a7c15u) sums[lane] = sum.w;
}

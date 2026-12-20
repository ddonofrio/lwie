#include <metal_stdlib>
using namespace metal;

// One token: 16 query heads, 4 KV heads, 256 channels. Q/gate input
// interleaves a 256-element query and gate for each query head; Q and K are
// already normalized and rotated. The cache uses [token][kv head][channel].
// Launch exactly 4 groups of 128 threads, SIMD width 32, with tokens >= 1.
kernel void lwie_attention_step(
    device const float *query_gate [[buffer(0)]],
    device const float *keys [[buffer(1)]],
    device const float *values [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant uint &tokens [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint slice [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint head = group * 4 + slice;
    const uint kv_head = head / 4;
    float q[8], weighted[8];
    for (uint part = 0; part < 8; ++part) {
        q[part] = query_gate[head * 512 + lane + 32 * part];
        weighted[part] = 0.0f;
    }

    // Online softmax: keep all accumulators in the SIMD group across the
    // causal prefix, avoiding a separate device-memory logits buffer.
    float maximum = -INFINITY;
    float normalizer = 0.0f;
    for (uint token = 0; token < tokens; ++token) {
        const ulong base = ulong(token) * 1024 + kv_head * 256 + lane;
        float product = 0.0f;
        for (uint part = 0; part < 8; ++part) {
            product = fma(q[part], keys[base + part * 32], product);
        }
        const float score = simd_sum(product) * 0.0625f;
        const float next_max = max(score, maximum);
        const float keep = exp(maximum - next_max);
        const float add = exp(score - next_max);
        normalizer = fma(normalizer, keep, add);
        for (uint part = 0; part < 8; ++part) {
            weighted[part] = fma(values[base + part * 32], add, weighted[part] * keep);
        }
        maximum = next_max;
    }
    for (uint part = 0; part < 8; ++part) {
        const uint col = lane + part * 32;
        const float gate = query_gate[head * 512 + 256 + col];
        output[head * 256 + col] = (weighted[part] / normalizer) / (1.0f + exp(-gate));
    }
}

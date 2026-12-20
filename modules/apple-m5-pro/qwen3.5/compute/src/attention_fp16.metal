#include <metal_stdlib>
using namespace metal;

// Only cache storage is binary16. Convert the normalized/rotated K and
// the projected V once at the current causal slot.
kernel void lwie_pack_kv_f16(
    device const float4 *key [[buffer(0)]], device const float4 *value [[buffer(1)]],
    device half4 *key_slot [[buffer(2)]], device half4 *value_slot [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    key_slot[i] = half4(key[i]);
    value_slot[i] = half4(value[i]);
}

// One token: 16 query heads, 4 KV heads, 256 channels. Q/gate input
// interleaves a 256-element query and gate for each query head; Q and K are
// already normalized and rotated. The cache uses [token][kv head][channel].
// Launch exactly 4 groups of 128 threads, SIMD width 32, with tokens >= 1.
kernel void lwie_attention_step_f16(
    device const float *query_gate [[buffer(0)]],
    device const half *keys [[buffer(1)]],
    device const half *values [[buffer(2)]],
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
            product = fma(q[part], float(keys[base + part * 32]), product);
        }
        const float score = simd_sum(product) * 0.0625f;
        const float next_max = max(score, maximum);
        const float keep = exp(maximum - next_max);
        const float add = exp(score - next_max);
        normalizer = fma(normalizer, keep, add);
        for (uint part = 0; part < 8; ++part) {
            weighted[part] = fma(float(values[base + part * 32]), add, weighted[part] * keep);
        }
        maximum = next_max;
    }
    for (uint part = 0; part < 8; ++part) {
        const uint col = lane + part * 32;
        const float gate = query_gate[head * 512 + 256 + col];
        output[head * 256 + col] = (weighted[part] / normalizer) / (1.0f + exp(-gate));
    }
}

// One workgroup handles a KV head and its four query heads. Cooperatively
// stage 16 tokens in shared memory; keep the original SIMD reduction and
// online softmax order within each query head.
kernel void lwie_attention_shared_f16(
    device const float *query_gate [[buffer(0)]],device const half *keys [[buffer(1)]],
    device const half *values [[buffer(2)]],device float *output [[buffer(3)]],
    constant uint &tokens [[buffer(4)]],

    uint group [[threadgroup_position_in_grid]], uint slice [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint T=16;
    const uint head=group*4+slice;
    float q[8], weighted[8];
    for (uint part = 0; part < 8; ++part) {
        q[part] = query_gate[head * 512 + lane + 32 * part];
        weighted[part] = 0.0f;
    }

    // Online softmax: keep all accumulators in the SIMD group across the
    // causal prefix, avoiding a separate device-memory logits buffer.
    float maximum = -INFINITY;
    float normalizer = 0.0f;
    threadgroup float4 k_tile[T*64];
    threadgroup float4 v_tile[T*64];
    const uint tid=slice*32+lane;
    auto k4=reinterpret_cast<device const half4 *>(keys);
    auto v4=reinterpret_cast<device const half4 *>(values);
    auto k=reinterpret_cast<threadgroup const float *>(k_tile);
    auto v=reinterpret_cast<threadgroup const float *>(v_tile);
    for (uint base=0;base<tokens;base+=T) {
        const uint count=min(T,tokens-base);
        for (uint i=tid;i<count*64;i+=128) {
            const uint idx=(base+i/64)*256+group*64+(i&63);
            k_tile[i]=float4(k4[idx]);
            v_tile[i]=float4(v4[idx]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint token=0;token<count;++token) {
            const uint j=token*256+lane;
            float product=0;
            #pragma unroll
            for(uint part=0;part<8;part++) product=fma(q[part],k[j+part*32],product);
            const float score=simd_sum(product)*0.0625f;
            const float next_max=max(score,maximum);
            const float keep=exp(maximum-next_max), add=exp(score-next_max);
            normalizer=fma(normalizer,keep,add);
            #pragma unroll
            for(uint part=0;part<8;part++) weighted[part]=fma(v[j+part*32],add,weighted[part]*keep);
            maximum=next_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint part = 0; part < 8; ++part) {
        const uint col = lane + part * 32;
        const float gate = query_gate[head * 512 + 256 + col];
        output[head * 256 + col] = (weighted[part] / normalizer) / (1.0f + exp(-gate));
    }
}

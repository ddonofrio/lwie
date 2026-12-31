#include <metal_stdlib>
using namespace metal;

constant uint channels = 8192;
constant uint tile_rows = 64;
constant uint rank_stride = 64;

inline float2 prefill_delta_gate(float alpha, float beta_logit, float bias, float decay) {
    const float x = alpha + bias;
    const float e = exp(-abs(x));
    const float correction = e < 0.000244140625f
        ? fma(-0.5f * e, e, e)
        : precise::log(1.0f + e);
    const float softplus = max(x, 0.0f) + correction;
    const float t = exp(-abs(beta_logit));
    const float beta = (beta_logit >= 0.0f ? 1.0f : t) / (1.0f + t);
    return float2(exp(softplus * decay), beta);
}

kernel void lwie_prefill_recurrent_inputs_owned(device const float *raw_qkv [[buffer(0)]],
    device float *prepared_qkv [[buffer(1)]], device float *ring [[buffer(2)]],
    device const float4 *weights [[buffer(3)]], device float *rank [[buffer(4)]],
    device const float *dt_bias [[buffer(5)]], device const float *decay [[buffer(6)]],
    constant uint4 &parameters [[buffer(7)]], uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint tile = group / 16;
    const uint head = (group % 16) * 4 + simd;
    const uint channel = head * 128 + lane;
    const bool normalize = head < 32;
    const float epsilon = as_type<float>(parameters.x);
    const uint start = parameters.y, width = parameters.z;
    // The rows from one plane of the rank projections to the next.
    const uint apart = parameters.w;
    const device float *alpha = rank;
    const device float *beta = rank + apart * rank_stride;
    device float2 *gates = (device float2 *)(rank + 2 * apart * rank_stride);
    float3 history[4];
    float4 filter[4];
    #pragma unroll
    for (uint part = 0; part < 4; ++part) {
        const uint col = channel + part * 32;
        if (tile == 0) {
            history[part] = float3(ring[start * channels + col],
                ring[((start + 1) % 3) * channels + col], ring[((start + 2) % 3) * channels + col]);
            // Only tile zero reads the old ring. This lane owns all
            // three slots for this channel and has all old words now.
            const uint end = (start + width) % 3;
            ring[end * channels + col] = raw_qkv[(width - 3) * channels + col];
            ring[((end + 1) % 3) * channels + col] = raw_qkv[(width - 2) * channels + col];
            ring[((end + 2) % 3) * channels + col] = raw_qkv[(width - 1) * channels + col];
        } else {
            const device float *seed = raw_qkv + (tile * tile_rows - 3) * channels + col;
            history[part] = float3(seed[0], seed[channels], seed[2 * channels]);
        }
        filter[part] = weights[col];
    }
    for (uint step = 0; step < tile_rows; ++step) {
        const uint row = tile * tile_rows + step;
        const device float *source = raw_qkv + row * channels + channel;
        device float *destination = prepared_qkv + row * channels + channel;
        float values[4];
        #pragma unroll
        for (uint part = 0; part < 4; ++part) {
            const float raw = source[part * 32];
            const float3 prior = history[part];
            const float sum = dot(float4(prior, raw), filter[part]);
            values[part] = sum / (1.0f + exp(-sum));
            history[part] = float3(prior.y, prior.z, raw);
        }
        if (normalize) {
            const float x0 = values[0], x1 = values[1], x2 = values[2], x3 = values[3];
            const float squared = simd_sum(fma(x0, x0, fma(x1, x1, fma(x2, x2, x3 * x3))));
            const float scale = rsqrt(squared + epsilon);
            #pragma unroll
            for (uint part = 0; part < 4; ++part) values[part] *= scale;
            if (lane == 0) {
                const uint index = row * rank_stride + head;
                gates[row * 32 + head] = prefill_delta_gate(alpha[index], beta[index], dt_bias[head], decay[head]);
            }
        }
#ifdef LWIE_PACKED_RECURRENCE
        // The step reads the four elements of q or k that a lane owns as one vector.
        if (normalize) {
            *(device float4 *)(prepared_qkv + row * channels + head * 128 + lane * 4) =
                float4(values[0], values[1], values[2], values[3]);
            continue;
        }
#endif
        #pragma unroll
        for (uint part = 0; part < 4; ++part) destination[part * 32] = values[part];
    }
}

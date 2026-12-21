#include <metal_stdlib>
using namespace metal;

// Decode one token. Dispatch 8192 threads. Each thread owns one channel in
// all buffers. Oldest slot is position mod 3 and must be less than 3.
// Filter rows retain the GGUF layout [channel][four taps], oldest first.
kernel void lwie_conv_step(
    device float *qkv [[buffer(0)]],
    device float *history [[buffer(1)]],
    device const float4 *weights [[buffer(2)]],
    constant uint &oldest_slot [[buffer(3)]],
    uint channel [[thread_position_in_grid]]
) {
    constexpr uint channels = 8192;
    if (channel >= channels) {
        return;
    }
    const uint oldest = oldest_slot * channels + channel;
    const uint middle = ((oldest_slot + 1) % 3) * channels + channel;
    const uint latest = ((oldest_slot + 2) % 3) * channels + channel;
    const float raw = qkv[channel];
    const float4 samples = float4(history[oldest], history[middle], history[latest], raw);
    const float sum = dot(samples, weights[channel]);
    history[oldest] = raw;
    qkv[channel] = sum / (1.0f + exp(-sum));
}

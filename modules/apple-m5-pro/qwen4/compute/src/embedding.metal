#include <metal_stdlib>
using namespace metal;

// Writes the embedding of each token into its four streams. The matrix is Q5_K
// as the file stores it: ../README.md lists the block, and decode.rs is the
// scalar form. One group writes a row, and each thread 32 values of it.
//
//   ZEROS  1 writes zeros instead, for the test of the stage check
#ifndef ZEROS
#define ZEROS 0
#endif

constant constexpr uint WIDTH = 2048, STREAMS = 4;
constant constexpr uint BLOCK_VALUES = 256, BLOCK_BYTES = 176, RUN = 32;
constant constexpr uint RUNS = BLOCK_VALUES / RUN;

kernel void lwie_embedding(device const uchar *matrix [[buffer(0)]],
                           device const uint *tokens [[buffer(1)]],
                           device float *streams [[buffer(2)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint thread_index [[thread_index_in_threadgroup]]) {
    const uint run = thread_index % RUNS;
    const ulong index = ulong(tokens[row]) * (WIDTH / BLOCK_VALUES) + thread_index / RUNS;
    device const uchar *block = matrix + index * BLOCK_BYTES;
    device const half *scales = (device const half *)block;
    device const uchar *packed = block + 4, *fifth = block + 16;
    device const uchar *codes = block + 48 + run / 2 * RUN;

    // The first four pairs of 6-bit multipliers lie in the low bits of bytes 0 to
    // 7. The last four have their low bits in bytes 8 to 11, and the rest above
    // the first four.
    uint scale_code, minimum_code;
    if (run < 4) {
        scale_code = packed[run] & 63;
        minimum_code = packed[run + 4] & 63;
    } else {
        scale_code = (packed[run + 4] & 15) | (packed[run - 4] >> 6) << 4;
        minimum_code = packed[run + 4] >> 4 | (packed[run] >> 6) << 4;
    }
    const float scale = float(scales[0]) * float(scale_code);
    const float minimum = float(scales[1]) * float(minimum_code);

    device float *output = streams + row * STREAMS * WIDTH + thread_index * RUN;
    for (uint i = 0; i < RUN; ++i) {
        const uint code = ((codes[i] >> (4 * (run % 2))) & 15) | ((fifth[i] >> run) & 1) << 4;
        const float value = ZEROS ? 0.0f : scale * float(code) - minimum;
        for (uint stream = 0; stream < STREAMS; ++stream) {
            output[stream * WIDTH + i] = value;
        }
    }
}

// Writes the decoder fixtures with the reference decoders of llama.cpp at
// 7b923e60af99239b876f33c192b736623ab573cf. `../../../src/decode.rs` is compared
// with these files. Build and run from this folder, with the checkout in $LLAMA:
//
//   cmake -S "$LLAMA" -B /tmp/ggml -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF -DLLAMA_BUILD_COMMON=OFF
//   cmake --build /tmp/ggml --target ggml-base
//   cc -I"$LLAMA/ggml/include" -I"$LLAMA/ggml/src" generate.c $(find /tmp/ggml -name libggml-base.a) -lstdc++ -lm -lpthread -o /tmp/generate
//   /tmp/generate .
//
// On macOS link -lc++ in place of -lstdc++. The host must be little-endian.
// Each format gets `<name>.blocks.bin`, the stored blocks, and
// `<name>.values.bin`, their f32 values. The program also prints the FNV-1a
// digests of all 65,536 F16 and BF16 patterns, which the test holds as constants.
#include "ggml-quants.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char * folder;
static uint64_t state = 47;

static uint8_t next_byte(void) { // splitmix64
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return (uint8_t) (z >> 56);
}

// Zeros, subnormals, the smallest normal and the largest finite scales.
static const uint16_t EXTREME[8] = { 0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x7BFF, 0xFBFF };
// Special values of the unquantized formats, by the high half of an f32.
static const uint16_t SPECIAL_F16[12] = { 0x0000, 0x8000, 0x0001, 0x83FF, 0x0400, 0x3C00, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7C01, 0xFE00 };
static const uint16_t SPECIAL_BF16[12] = { 0x0000, 0x8000, 0x0001, 0x807F, 0x0080, 0x3F80, 0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7F81, 0xFFC0 };

static void random_bytes(void * out, size_t count) {
    uint8_t * bytes = out;
    for (size_t i = 0; i < count; ++i) bytes[i] = next_byte();
}

static uint16_t finite_scale(void) {
    uint16_t half;
    do { random_bytes(&half, 2); } while ((half & 0x7C00) == 0x7C00);
    return half;
}

static void write_file(const char * name, const char * part, const void * data, size_t bytes) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%s.%s.bin", folder, name, part);
    FILE * file = fopen(path, "wb");
    if (!file || fwrite(data, 1, bytes, file) != bytes || fclose(file)) {
        perror(path);
        exit(1);
    }
}

// Packs eight 6-bit scales and minimums as quantize_row_q4_K_ref does.
static void pack_scales(uint8_t * out, const uint8_t * scale, const uint8_t * minimum) {
    for (int j = 0; j < 4; ++j) {
        out[j]     = (uint8_t) (scale[j]   | (scale[j + 4]   >> 4) << 6);
        out[j + 4] = (uint8_t) (minimum[j] | (minimum[j + 4] >> 4) << 6);
        out[j + 8] = (uint8_t) ((scale[j + 4] & 15) | (minimum[j + 4] & 15) << 4);
    }
}

// Every file holds the same groups in this order: 1 zero block, 6 random
// blocks, 8 blocks with extreme scales, then the sub-block limits, rotated so
// that every sub-block takes every limit.
enum { ZERO = 1, RANDOM = 6, EXTREMES = 8, PLAIN = ZERO + RANDOM + EXTREMES, MAX_BLOCKS = PLAIN + 4 };

#define FILL(blocks, count) do {                                            \
        memset(blocks, 0, sizeof blocks);                                   \
        random_bytes(blocks + ZERO, (size_t) ((count) - ZERO) * sizeof *blocks); \
        for (int b = ZERO; b < (count); ++b) blocks[b].d = finite_scale();  \
        for (int b = 0; b < EXTREMES; ++b) blocks[ZERO + RANDOM + b].d = EXTREME[b]; \
    } while (0)

#define DECODE(name, function, blocks, count, width) do {                   \
        function(blocks, values, (int64_t) (count) * (width));              \
        write_file(name, "blocks", blocks, (size_t) (count) * sizeof *blocks); \
        write_file(name, "values", values, (size_t) (count) * (width) * sizeof(float)); \
    } while (0)

static uint64_t digest(const float * data, size_t count) { // FNV-1a, 64 bits
    const uint8_t * bytes = (const uint8_t *) data;
    uint64_t hash = 0xCBF29CE484222325ull;
    for (size_t i = 0; i < count * 4; ++i) hash = (hash ^ bytes[i]) * 0x100000001B3ull;
    return hash;
}

int main(int argc, char ** argv) {
    static float values[65536];
    if (argc != 2) return 2;
    folder = argv[1];

    uint32_t words[64];
    uint16_t halves[64];
    random_bytes(words, sizeof words);
    for (int i = 0; i < 12; ++i) words[i] = (uint32_t) SPECIAL_BF16[i] << 16;
    write_file("f32", "blocks", words, sizeof words); // f32 is stored as it is read
    write_file("f32", "values", words, sizeof words);
    random_bytes(halves, sizeof halves);
    memcpy(halves, SPECIAL_F16, sizeof SPECIAL_F16);
    ggml_fp16_to_fp32_row(halves, values, 64);
    write_file("f16", "blocks", halves, sizeof halves);
    write_file("f16", "values", values, 64 * sizeof(float));
    random_bytes(halves, sizeof halves);
    memcpy(halves, SPECIAL_BF16, sizeof SPECIAL_BF16);
    ggml_bf16_to_fp32_row((const ggml_bf16_t *) halves, values, 64);
    write_file("bf16", "blocks", halves, sizeof halves);
    write_file("bf16", "values", values, 64 * sizeof(float));

    static block_q8_0 q8[PLAIN];
    FILL(q8, PLAIN);
    DECODE("q8_0", dequantize_row_q8_0, q8, PLAIN, 32);

    static block_iq4_nl nl[PLAIN];
    FILL(nl, PLAIN);
    DECODE("iq4_nl", dequantize_row_iq4_nl, nl, PLAIN, 32);

    static block_q4_K q4[MAX_BLOCKS];
    static block_q5_K q5[MAX_BLOCKS];
    FILL(q4, MAX_BLOCKS);
    FILL(q5, MAX_BLOCKS);
    for (int b = ZERO; b < MAX_BLOCKS; ++b) {
        const int extreme = b - ZERO - RANDOM;
        const int is_extreme = extreme >= 0 && extreme < EXTREMES;
        // The minimum takes the extremes in another order than the scale.
        q4[b].dmin = is_extreme ? EXTREME[(extreme * 3 + 1) % 8] : finite_scale();
        q5[b].dmin = is_extreme ? EXTREME[(extreme * 3 + 1) % 8] : finite_scale();
    }
    for (int b = 0; b < 4; ++b) {
        uint8_t scale[8], minimum[8];
        for (int j = 0; j < 8; ++j) {
            const int limit = (j + b) % 4; // (0, 0), (63, 0), (0, 63), (63, 63)
            scale[j]   = limit & 1 ? 63 : 0;
            minimum[j] = limit & 2 ? 63 : 0;
        }
        pack_scales(q4[PLAIN + b].scales, scale, minimum);
        pack_scales(q5[PLAIN + b].scales, scale, minimum);
    }
    DECODE("q4_k", dequantize_row_q4_K, q4, MAX_BLOCKS, 256);
    DECODE("q5_k", dequantize_row_q5_K, q5, MAX_BLOCKS, 256);

    static block_q6_K q6[PLAIN + 3];
    FILL(q6, PLAIN + 3);
    for (int b = 0; b < 3; ++b) {
        static const int8_t limits[3] = { -128, 0, 127 };
        for (int j = 0; j < 16; ++j) q6[PLAIN + b].scales[j] = limits[(j + b) % 3];
    }
    DECODE("q6_k", dequantize_row_q6_K, q6, PLAIN + 3, 256);

    static block_iq4_xs xs[PLAIN + 3];
    FILL(xs, PLAIN + 3);
    for (int b = 0; b < 3; ++b) {
        static const int limits[3] = { 0, 32, 63 }; // multipliers -32, 0 and 31
        xs[PLAIN + b].scales_h = 0;
        memset(xs[PLAIN + b].scales_l, 0, sizeof xs[PLAIN + b].scales_l);
        for (int j = 0; j < 8; ++j) {
            const int code = limits[(j + b) % 3];
            xs[PLAIN + b].scales_h |= (uint16_t) ((code >> 4) << 2 * j);
            xs[PLAIN + b].scales_l[j / 2] |= (uint8_t) ((code & 15) << 4 * (j % 2));
        }
    }
    DECODE("iq4_xs", dequantize_row_iq4_xs, xs, PLAIN + 3, 256);

    static uint16_t patterns[65536];
    for (int i = 0; i < 65536; ++i) patterns[i] = (uint16_t) i;
    ggml_fp16_to_fp32_row(patterns, values, 65536);
    printf("f16  0x%016llx\n", (unsigned long long) digest(values, 65536));
    ggml_bf16_to_fp32_row((const ggml_bf16_t *) patterns, values, 65536);
    printf("bf16 0x%016llx\n", (unsigned long long) digest(values, 65536));
    return 0;
}

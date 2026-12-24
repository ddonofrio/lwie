// The product of a stored matrix with the many rows of a prompt chunk. The host
// compiles it after dense_product.metal, whose weights it decodes.
//
// A SIMD group multiplies 32 outputs in the matrix units. It decodes 64 inputs
// of them once, and uses them for every set of 16 rows of its tile.
//
//   SETS        sets of 16 rows in a tile
//   RESULT      stores the outputs in 0 FP32, 1 FP16, 2 BF16
//   ROWS_FIRST  1 lets consecutive threadgroups take the rows of the same outputs,
//               0 the outputs of the same rows
//   DIRECT      as in dense_product.metal. Memory for whole sets has to exist
#ifndef SETS
#define SETS 4
#endif
#ifndef RESULT
#define RESULT 0
#endif
#ifndef ROWS_FIRST
#define ROWS_FIRST 1
#endif
#if !MATRIX || !ROUNDED
#error "A prompt multiplies BF16 rows in the matrix units"
#endif

#if RESULT == 0
typedef float Result;
#elif RESULT == 1
typedef half Result;
#else
typedef bfloat Result;
#endif

constant constexpr uint SET = 16, TILE = SETS * SET, BLOCK_OUTPUTS = SIMDS * 32;

kernel void lwie_prompt_product(device const uchar *matrix [[buffer(0)]],
                                device const Value *input [[buffer(1)]],
                                device Result *output [[buffer(2)]],
                                constant Shape &shape [[buffer(3)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint simd [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
#if ROWS_FIRST
    const uint tiles = (shape.rows + TILE - 1) / TILE, tile = group % tiles, block = group / tiles;
#else
    const uint blocks = (shape.outputs + BLOCK_OUTPUTS - 1) / BLOCK_OUTPUTS, tile = group / blocks, block = group % blocks;
#endif
    const uint first_row = tile * TILE, first = block * BLOCK_OUTPUTS + simd * 32;
    if (first >= shape.outputs) return;
    const uint sets = min(uint(SETS), (shape.rows - first_row + SET - 1) / SET);
    const uint2 at = matrix_place(lane);
    device const Value *rows = input + first_row * shape.input_stride;

    matmul2d<MATMUL, execution_simdgroup> op;
    auto right = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
#if DIRECT
    typedef tensor<device bfloat, extents<int, STEP, TILE_ROWS>, tensor_inline> Left;
    auto sums = op.template get_destination_cooperative_tensor<Left, Operand<decltype(right)>, float>();
#else
    auto left = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
    auto sums = op.template get_destination_cooperative_tensor<Operand<decltype(left)>, Operand<decltype(right)>, float>();
#endif
    float totals[SETS][HELD];
#pragma unroll
    for (uint t = 0; t < SETS; ++t)
#pragma unroll
        for (uint e = 0; e < HELD; ++e) totals[t][e] = 0.0f;

    for (uint run = 0; run < shape.inputs / RUN; ++run) {
        half4 values[STEPS][4];
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const Place from = place(matrix, shape, min(first + at.y + 8 * j, shape.outputs - 1), run);
#if !FLOATS
            const Scales scaled = scales(from, run);
#endif
#pragma unroll
            for (uint s = 0; s < STEPS; ++s) {
                const uint w = s * 4 + at.x / 4;
#if FLOATS
                values[s][j] = half4(weight(from, w));
#else
                values[s][j] = half4(float4(code(from, w)) * scaled.scale[w / GROUP] - scaled.minimum[w / GROUP]);
#endif
            }
        }
#pragma unroll
        for (uint t = 0; t < SETS; ++t) {
            if (t >= sets) break;
#pragma unroll
            for (uint e = 0; e < HELD; ++e) sums[ushort(e)] = totals[t][e];
            device const Value *set = rows + t * SET * shape.input_stride + run * RUN;
#pragma unroll
            for (uint s = 0; s < STEPS; ++s) {
#pragma unroll
                for (uint j = 0; j < 4; ++j)
#pragma unroll
                    for (uint i = 0; i < 4; ++i) right[ushort(4 * j + i)] = values[s][j][i];
#if DIRECT
                Left left((device bfloat *)const_cast<device Value *>(set) + s * STEP, extents<int, STEP, TILE_ROWS>(),
                          array<int, 2>{1, int(shape.input_stride)});
#else
#pragma unroll
                for (uint half_set = 0; half_set < 2; ++half_set) {
                    const uint r = at.y + 8 * half_set;
                    bfloat4 row = bfloat4(float4(0.0f));
                    if (first_row + t * SET + r < shape.rows)
                        row = ((device const bfloat4 *)(set + r * shape.input_stride))[s * 4 + at.x / 4];
#pragma unroll
                    for (uint i = 0; i < 4; ++i) left[ushort(4 * half_set + i)] = row[i];
                }
#endif
                op.run(left, right, sums);
            }
#pragma unroll
            for (uint e = 0; e < HELD; ++e) totals[t][e] = float(sums[ushort(e)]);
        }
    }
#pragma unroll
    for (uint t = 0; t < SETS; ++t) {
        if (t >= sets) break;
#pragma unroll
        for (uint e = 0; e < HELD; ++e) {
            const uint row = first_row + t * SET + at.y + e / 4 % 2 * 8, column = first + at.x + e / 8 * 16 + e % 4;
            if (row < shape.rows && column < shape.outputs) output[row * shape.output_stride + column] = Result(totals[t][e]);
        }
    }
}

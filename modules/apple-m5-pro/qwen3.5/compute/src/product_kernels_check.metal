#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Shape { uint outputs, inputs, positions; };

// The product of `lwie_prefill_half_tile64` with other shapes. A threadgroup of GROUPS
// SIMD groups writes OUTPUTS by POSITIONS results. Neighbouring groups share their
// weights, or with INPUTS_FIRST their positions. With PANEL_X or PANEL_W the 64 values
// that a tile reads of one input column lie side by side. CUT reads that many input
// columns at a time, and ADDED adds the results to what the output holds.
kernel void lwie_product_trial(device half *w [[buffer(0)]], device half *x [[buffer(1)]],
    device float *y [[buffer(2)]], constant Shape &shape [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]]) {
    const int k = shape.inputs, m = shape.outputs, n = shape.positions;
#if INPUTS_FIRST
    const int row = group % (m / OUTPUTS) * OUTPUTS, pos = group / (m / OUTPUTS) * POSITIONS;
#else
    const int row = group / (n / POSITIONS) * OUTPUTS, pos = group % (n / POSITIONS) * POSITIONS;
#endif
#if PANEL_X
    auto A = tensor(x + pos * k, dextents<int, 2>(POSITIONS, k), array<int, 2>{1, POSITIONS});
#else
    auto A = tensor(x + pos * k, dextents<int, 2>(k, POSITIONS), array<int, 2>{1, k});
#endif
#if PANEL_W
    auto B = tensor(w + row * k, dextents<int, 2>(OUTPUTS, k), array<int, 2>{1, OUTPUTS});
#else
    auto B = tensor(w + row * k, dextents<int, 2>(k, OUTPUTS), array<int, 2>{1, k});
#endif
    auto Y = tensor(y, dextents<int, 2>(m, n), array<int, 2>{1, m});
    auto C = Y.slice(row, pos);
#if CUT
    matmul2d<matmul2d_descriptor(POSITIONS, OUTPUTS, CUT, PANEL_X, !PANEL_W, false,
        matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<GROUPS>> op;
    auto sums = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
    #pragma unroll
    for (uint16_t i = 0; i < sums.get_capacity(); ++i) sums[i] = 0.0f;
    for (int from = 0; from < k; from += CUT) {
        auto a = A.slice(PANEL_X ? 0 : from, PANEL_X ? from : 0);
        auto b = B.slice(PANEL_W ? 0 : from, PANEL_W ? from : 0);
        op.run(a, b, sums);
    }
#else
    matmul2d<matmul2d_descriptor(POSITIONS, OUTPUTS, static_cast<int>(dynamic_extent), PANEL_X, !PANEL_W, false),
        execution_simdgroups<GROUPS>> op;
    auto sums = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
    op.run(A, B, sums);
#endif
#if ADDED
    #pragma unroll
    for (uint16_t i = 0; i < sums.get_capacity(); ++i) {
        if (!sums.is_valid_element(i)) continue;
        const auto at = sums.get_multidimensional_index(i);
        sums[i] = y[(pos + at[1]) * m + row + at[0]] + sums[i];
    }
#endif
    sums.store(C);
}

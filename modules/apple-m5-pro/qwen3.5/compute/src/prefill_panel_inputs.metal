#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct LwieDenseParameters { uint m, blocks, xs, ys, nt; };

// The feed-forward up product and the down product that reads its result, with that
// plane in panels: the 64 values of one column at 64 neighbouring positions lie side by side.

using PanelOperand = decltype(tensor(static_cast<device half *>(nullptr),
    dextents<int, 2>(0, 0), array<int, 2>{1, 0}).slice(0, 0));
using PanelOperation = matmul2d<matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false),
                                execution_simdgroups<2>>;

// `lwie_prefill_half_up` with weights and inputs in each other's place, so that one row
// of the result is one column of the panel.
kernel void lwie_prefill_panel_up(device half *w [[buffer(0)]], device half *x [[buffer(1)]],
    device const float *gate [[buffer(2)]], device half *y [[buffer(3)]],
    constant LwieDenseParameters &p [[buffer(4)]], uint group [[threadgroup_position_in_grid]]) {
    const int k = p.blocks * 32, m = p.m, n = p.nt * 32, xs = p.xs, ys = p.ys;
    const uint row = group / (n / 64) * 64, pos = group % (n / 64) * 64;
    auto W = tensor(w, dextents<int, 2>(k, m), array<int, 2>{1, k});
    auto X = tensor(x, dextents<int, 2>(k, n), array<int, 2>{1, xs});
    auto A = W.slice(0, row);
    auto B = X.slice(0, pos);
    PanelOperation op;
    auto accum = op.get_destination_cooperative_tensor<PanelOperand, PanelOperand, float>();
    op.run(A, B, accum);
    auto result = op.get_destination_cooperative_tensor<PanelOperand, PanelOperand, half>();
    #pragma unroll
    for (uint16_t i = 0; i < accum.get_capacity(); ++i) {
        if (!accum.is_valid_element(i)) continue;
        const auto at = accum.get_multidimensional_index(i);
        const float g = gate[(pos + at[0]) * ys + row + at[1]], up = accum[i];
        const float t = exp(-abs(g));
        result[i] = half(((g >= 0 ? g : g * t) / (1 + t)) * up);
    }
    auto Y = tensor(y + pos * ys, dextents<int, 2>(64, m), array<int, 2>{1, 64});
    auto C = Y.slice(0, row);
    result.store(C);
}

template<bool Added>
static inline void prefill_panel_down(device half *w, device half *x, device float *y,
    constant LwieDenseParameters &p, uint group) {
    const int k = p.blocks * 32, m = p.m, n = p.nt * 32, xs = p.xs, ys = p.ys;
    const uint row = group / (n / 64) * 64, pos = group % (n / 64) * 64;
    auto A = tensor(x + pos * xs, dextents<int, 2>(64, k), array<int, 2>{1, 64});
    auto B = tensor(w + row * k, dextents<int, 2>(k, 64), array<int, 2>{1, k});
    auto Y = tensor(y, dextents<int, 2>(m, n), array<int, 2>{1, ys});
    auto C = Y.slice(row, pos);
    matmul2d<matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), true, true, false), execution_simdgroups<2>> op;
    auto accum = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
    op.run(A, B, accum);
    if constexpr (Added) {
        #pragma unroll
        for (uint16_t i = 0; i < accum.get_capacity(); ++i) {
            if (!accum.is_valid_element(i)) continue;
            const auto at = accum.get_multidimensional_index(i);
            accum[i] = y[(pos + at[1]) * ys + row + at[0]] + accum[i];
        }
    }
    accum.store(C);
}

kernel void lwie_prefill_panel_down(device half *w [[buffer(0)]], device half *x [[buffer(1)]],
    device float *y [[buffer(2)]], constant LwieDenseParameters &p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]]) {
    prefill_panel_down<false>(w, x, y, p, group);
}

// The same, with each result added to what the output holds.
kernel void lwie_prefill_panel_down_added(device half *w [[buffer(0)]], device half *x [[buffer(1)]],
    device float *y [[buffer(2)]], constant LwieDenseParameters &p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]]) {
    prefill_panel_down<true>(w, x, y, p, group);
}

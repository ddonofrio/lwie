#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct LwieDenseParameters {uint m,blocks,xs,ys,nt;};

// `lwie_prefill_half_tile64` for a product whose output is a residual. It adds
// each FP32 result to the hidden state, so the norm that follows reads one
// plane and no plane holds the residual.
kernel void lwie_prefill_half_tile64_added(device half *w [[buffer(0)]], device half *x [[buffer(1)]],
    device float *hidden [[buffer(2)]], constant LwieDenseParameters &p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]]) {
    const int k = p.blocks * 32, m = p.m, n = p.nt * 32, xs = p.xs, ys = p.ys;
    const uint row = group / (n / 64) * 64, pos = group % (n / 64) * 64;
    auto X = tensor(x, dextents<int, 2>(k, n), array<int, 2>{1, xs});
    auto W = tensor(w, dextents<int, 2>(k, m), array<int, 2>{1, k});
    auto Y = tensor(hidden, dextents<int, 2>(m, n), array<int, 2>{1, ys});
    auto A = X.slice(0, pos);
    auto B = W.slice(0, row);
    auto C = Y.slice(row, pos);
    matmul2d<matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false), execution_simdgroups<2>> op;
    auto accum = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
    op.run(A, B, accum);
    #pragma unroll
    for (uint16_t i = 0; i < accum.get_capacity(); ++i) {
        if (!accum.is_valid_element(i)) continue;
        const auto xy = accum.get_multidimensional_index(i);
        accum[i] = hidden[(pos + xy[1]) * ys + row + xy[0]] + accum[i];
    }
    accum.store(C);
}

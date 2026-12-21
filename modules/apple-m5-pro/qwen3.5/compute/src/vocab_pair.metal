// Two consecutive normalized vectors share each high-plane read. A SIMD
// group reuses each activation fragment for two adjacent vocabulary rows.
constant uint LWIE_PAIR_WIDTH = 4096;
constant LwieSpecParams LWIE_PAIR_PARAMS = { 248320, 128, 4096, 248320 };

kernel void lwie_pair_high(device const uchar *high [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float2 *norms [[buffer(2)]], device float *proxy [[buffer(3)]],
    device float *bounds [[buffer(4)]], device const float *xn [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint first = (group * simds + sg) * 2;
    if (xn[0] < 0 || xn[1] < 0) {
        if (lane == 0) for (uint r = 0; r < 2; ++r) {
            const uint row = first + r;
            proxy[row] = proxy[LWIE_HEAD_ROWS + row] = 0;
            bounds[row] = bounds[LWIE_HEAD_ROWS + row] = INFINITY;
        }
        return;
    }
    const uint chunk = lane & 3;
    const uint word = 1 + chunk * 2;
    float2 totals[2] = {0, 0};
    for (uint b = lane >> 2; b < LWIE_HEAD_BLOCKS; b += 8) {
        const uint i = b * 32 + chunk * 8;
        float2 xs[8];
        #pragma unroll
        for (uint k = 0; k < 8; ++k) xs[k] = float2(x[i + k], x[LWIE_PAIR_WIDTH + i + k]);
        #pragma unroll
        for (uint r = 0; r < 2; ++r) {
            const uint block = (first + r) * LWIE_HEAD_BLOCKS + b;
            const device ushort *h = (const device ushort *)(high + ulong(block) * 18);
            const float scale = float(as_type<half>(h[0]));
            const uint bits = uint(h[word]) | (uint(h[word + 1]) << 16);
            float2 dot = 0;
            #pragma unroll
            for (uint k = 0; k < 8; ++k) {
                const float q = float((bits >> (k * 4)) & 15) * 16.0f - 120.5f;
                dot = fma(float2(q), xs[k], dot);
            }
            totals[r] = fma(dot, float2(scale), totals[r]);
        }
    }
    #pragma unroll
    for (uint r = 0; r < 2; ++r) {
        const float2 score = simd_sum(totals[r]);
        if (lane == 0) {
            // Same reduction and outward margin as the single-column filter.
            const uint row = first + r;
            const float2 norm = norms[row];
            for (uint t = 0; t < 2; ++t) {
                const uint i = row + LWIE_HEAD_ROWS * t;
                proxy[i] = score[t];
                bounds[i] = score[t] + xn[t] * (norm.x + 0.00005f * (norm.x + norm.y)) + 0.002f;
            }
        }
    }
}

// Any exact score is a valid lower bound for its own column's maximum.
kernel void lwie_pair_seed(device const uchar *high [[buffer(0)]], device const uchar *low [[buffer(1)]],
    device const float *x [[buffer(2)]], device const uint *ids [[buffer(3)]],
    device float *cutoff [[buffer(4)]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const float score = ids[sg] < LWIE_HEAD_ROWS
        ? lwie_vocab_dot(high, low, x + sg * LWIE_PAIR_WIDTH, ids[sg], lane) : -INFINITY;
    if (lane == 0) cutoff[sg] = score;
}

kernel void lwie_pair_exact(device const uchar *high [[buffer(0)]], device const uchar *low [[buffer(1)]],
    device const float *x [[buffer(2)]], device const float *bounds [[buffer(3)]],
    device const float2 *cutoff [[buffer(4)]], device float *y [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * 4 + sg;
    const float2 scores = *cutoff;
    const bool finite = all((as_type<uint2>(scores) & 0x7fffffffu) < 0x7f800000u);
    // Keep ties for the final smallest-ID reduction. Any unsafe column
    // forces the exact dot on both sides of the shared weight read.
    if (finite && bounds[row] < scores.x && bounds[LWIE_HEAD_ROWS + row] < scores.y) {
        if (lane == 0) y[row] = y[LWIE_HEAD_ROWS + row] = -INFINITY;
        return;
    }
    const LwieSpecVocab weights { high, low, row, LWIE_HEAD_BLOCKS };
    const auto sums = lwie_spec_core<2, 1, 0>(weights, x, LWIE_PAIR_PARAMS, lane);
    lwie_spec_store<2, 1>(sums, y, LWIE_PAIR_PARAMS, row, lane);
}

// Each subgroup of four verification columns shares its read of four
// rows. At width eight both subgroups visit the same weights together.
#define LWIE_VERDICT_HIGH device const uchar *high [[buffer(0)]], device const float *x [[buffer(1)]], \
    device float *scores [[buffer(2)]], uint group [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]

template<uint G> kernel void lwie_verdict_high(LWIE_VERDICT_HIGH) {
    constexpr uint slice = 4 / G;
    const uint first = 4 * (group * slice + sg % slice);
    const uint col = 4 * (sg / slice);
    const uint offset = (lane & 3) * 8;
    LwieSpecSums<4, 4> sums;
    for (uint r = 0; r < 4; ++r) for (uint c = 0; c < 4; ++c) sums.v[r][c] = 0;
    for (uint b = lane >> 2; b < LWIE_HEAD_BLOCKS; b += 8) {
        float4 xa[4], xb[4];
        #pragma unroll
        for (uint c = 0; c < 4; ++c) lwie_spec_x(x, LWIE_PAIR_PARAMS, c + col, b, offset, xa[c], xb[c]);
        #pragma unroll
        for (uint r = 0; r < 4; ++r) {
            const uint block = (first + r) * LWIE_HEAD_BLOCKS + b;
            device const ushort *h = (device const ushort *)(high + block * 18);
            const float scale = float(as_type<half>(h[0]));
            const uint i = 1 + offset / 4;
            const uint4 shift(0, 4, 8, 12);
            const float4 qa = float4((uint4(h[i]) >> shift) & 15u) * 16.f - 120.5f;
            const float4 qb = float4((uint4(h[i + 1]) >> shift) & 15u) * 16.f - 120.5f;
            #pragma unroll
            for (uint c = 0; c < 4; ++c) {
                sums.v[r][c] = fma(lwie_spec_dot8(qa, qb, xa[c], xb[c]), scale, sums.v[r][c]);
            }
        }
    }
    lwie_spec_store<4, 4>(sums, scores + col * LWIE_HEAD_ROWS, LWIE_PAIR_PARAMS, first, lane);
}

template [[host_name("lwie_four_high")]] kernel void lwie_verdict_high<1>(LWIE_VERDICT_HIGH);
template [[host_name("lwie_eight_high")]] kernel void lwie_verdict_high<2>(LWIE_VERDICT_HIGH);
#undef LWIE_VERDICT_HIGH

kernel void lwie_verdict_seed(device const uchar *high [[buffer(0)]], device const uchar *low [[buffer(1)]],
    device const float *x [[buffer(2)]], device const uint *ids [[buffer(3)]],
    device float *cutoff [[buffer(4)]], uint c [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const float score = ids[c] < LWIE_HEAD_ROWS
        ? lwie_vocab_dot(high, low, x + c * LWIE_PAIR_WIDTH, ids[c], lane) : -INFINITY;
    if (lane == 0) cutoff[c] = score;
}

// Derive each bound in place. A row is dispensable only when every live
// column loses strictly. Any unsafe column forces dense evaluation.
kernel void lwie_four_exact(device const uchar *high [[buffer(0)]], device const uchar *low [[buffer(1)]],
    device const float *x [[buffer(2)]], device const float2 *norms [[buffer(3)]],
    device const float *summary [[buffer(4)]], device float *scores [[buffer(5)]],
    constant uint &active [[buffer(6)]], uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * 4 + sg;
    bool keep = false;
    if (lane < active) {
        const float2 norm = norms[row];
        const float xn = summary[lane], cutoff = summary[lane + 8];
        const float proxy = scores[row + lane * LWIE_HEAD_ROWS];
        const float bound = proxy + xn * (norm.x + 0.00005f * (norm.x + norm.y)) + 0.002f;
        keep = xn < 0 || (as_type<uint>(cutoff) & 0x7fffffffu) >= 0x7f800000u || !(bound < cutoff);
    }
    if (!simd_any(keep)) {
        if (lane < active) scores[row + lane * LWIE_HEAD_ROWS] = -INFINITY;
        return;
    }
    const LwieSpecVocab weights { high, low, row, LWIE_HEAD_BLOCKS };
    const auto full = lwie_spec_core<4, 1, 0>(weights, x, LWIE_PAIR_PARAMS, lane);
    lwie_spec_store<4, 1>(full, scores, LWIE_PAIR_PARAMS, row, lane);
}

// Each SIMD lane owns a whole vocabulary row. Inspect 32 neighboring
// bounds together. A group with no competitive columns finishes here.
kernel void lwie_eight_exact(device const uchar *high [[buffer(0)]], device const uchar *low [[buffer(1)]],
    device const float *x [[buffer(2)]], device const float2 *norms [[buffer(3)]],
    device const float *summary [[buffer(4)]], device float *scores [[buffer(5)]],
    constant uint &active [[buffer(6)]], uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint W = 8;
    const uint first = group * 128 + sg * 32;
    const uint row = first + lane;
    const float2 norm = norms[row];
    uint cols = 0;
    bool safe = true;
    for (uint c = 0; c < active; ++c) {
        const float xn = summary[c], cutoff = summary[c + 8];
        safe = safe && xn >= 0 && (as_type<uint>(cutoff) & 0x7fffffffu) < 0x7f800000u;
        const float proxy = scores[row + c * LWIE_HEAD_ROWS];
        const float bound = proxy + xn * (norm.x + 0.00005f * (norm.x + norm.y)) + 0.002f;
        if (!(bound < cutoff)) cols |= 1u << c;
    }
    // A suspect input requires every score. Otherwise keep exact ties.
    if (!safe) cols = (1u << active) - 1u;
    for (uint c = 0; c < active; ++c) {
        if (!(cols & (1u << c))) scores[row + c * LWIE_HEAD_ROWS] = -INFINITY;
    }
    uint rows = simd_sum(cols ? (1u << lane) : 0u);
    while (rows != 0) {
        const uint owner = 31u - clz(rows);
        const uint id = first + owner;
        uint live = simd_broadcast(cols, owner);
        const LwieSpecVocab weights { high, low, id, LWIE_HEAD_BLOCKS };
        // Keep every store in the same lane that read this row's proxies.
        if (live == (1u << W) - 1u) {
            const auto full = lwie_spec_core<W, 1, 0>(weights, x, LWIE_PAIR_PARAMS, lane);
            #pragma unroll
            for (uint c = 0; c < W; ++c) {
                const float exact = simd_sum(full.v[0][c]);
                if (lane == owner) scores[id + c * LWIE_HEAD_ROWS] = exact;
            }
        } else {
            while (live != 0) {
                const uint c = 31u - clz(live);
                const auto one = lwie_spec_core<1, 1, 0>(weights, x + c * LWIE_PAIR_WIDTH, LWIE_PAIR_PARAMS, lane);
                const float exact = simd_sum(one.v[0][0]);
                if (lane == owner) scores[id + c * LWIE_HEAD_ROWS] = exact;
                live ^= 1u << c;
            }
        }
        rows ^= 1u << owner;
    }
}

// Appended to spec_q8.metal only when this optional path is configured.
struct LwiePairSampleTopHeader { float cutoff; atomic_uint count; uint pad0; uint pad1; };

inline bool lwie_pair_sample_finite(float value) {
    return (as_type<uint>(value) & 0x7fffffffu) < 0x7f800000u;
}

constant uint LWIE_PAIR_ROWS = 248320;
constant uint LWIE_PAIR_BLOCKS = 128;
constant uint LWIE_PAIR_WIDTH = 4096;
constant ulong FIFTH_BYTES = ulong(LWIE_PAIR_ROWS) * LWIE_PAIR_BLOCKS * 4;
constant LwieSpecParams LWIE_PAIR_PARAMS = { LWIE_PAIR_ROWS, LWIE_PAIR_BLOCKS, LWIE_PAIR_WIDTH, LWIE_PAIR_ROWS };

kernel void lwie_pair_sample_high(
    device const uchar *high [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float2 *original_norms [[buffer(2)]], device float *scores [[buffer(3)]],
    device const float *xn [[buffer(4)]], device const uchar *fifth [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    device float *upper = scores + 2 * LWIE_PAIR_ROWS;
    const uint first = (group * simds + sg) * 2;
    if (xn[0] < 0 || xn[1] < 0) {
        if (lane == 0) for (uint r = 0; r < 2; ++r) {
            const uint row = first + r;
            scores[row] = scores[LWIE_PAIR_ROWS + row] = 0;
            upper[row] = upper[LWIE_PAIR_ROWS + row] = INFINITY;
        }
        return;
    }
    const uint chunk = lane & 3;
    const uint word = 1 + chunk * 2;
    const device uint *sides = (const device uint *)fifth;
    const device float *residual = (const device float *)(fifth + FIFTH_BYTES);
    float2 totals[2] = {0, 0};
    for (uint b = lane >> 2; b < LWIE_PAIR_BLOCKS; b += 8) {
        const uint i = b * 32 + chunk * 8;
        float2 xs[8];
        #pragma unroll
        for (uint k = 0; k < 8; ++k) xs[k] = float2(x[i+k], x[LWIE_PAIR_WIDTH+i+k]);
        #pragma unroll
        for (uint r = 0; r < 2; ++r) {
            const uint block = (first + r) * LWIE_PAIR_BLOCKS + b;
            const device ushort *h = (const device ushort *)(high + ulong(block) * 18);
            const float scale = float(as_type<half>(h[0]));
            const uint bits = uint(h[word]) | (uint(h[word + 1]) << 16);
            const uint mask = sides[block] >> (chunk * 8);
            float2 dot = 0;
            #pragma unroll
            for (uint k = 0; k < 8; ++k) {
                const uint q = (((bits >> (k*4)) & 15u) << 1) | ((mask >> k) & 1u);
                dot = fma(float2(float(int(q)*16 - 249)*0.5f), xs[k], dot);
            }
            totals[r] = fma(dot, float2(scale), totals[r]);
        }
    }
    #pragma unroll
    for (uint r = 0; r < 2; ++r) {
        const float2 score = simd_sum(totals[r]);
        if (lane == 0) {
            const uint row = first + r;
            const float2 norms = original_norms[row];
            const float radius = residual[row];
            // Allow rounding in both FP32 dots and the bound assembly.
            // Each SIMD lane has at most 128 products and 127 additions,
            // plus at most 31 further SIMD additions and the scale factors.
            // The combined dot error is below 3.864e-5*X*(O+max(R4,R5)),
            // where X bounds the query norm and O the original row norm.
            // The absolute padding covers FP32 underflow.
            const float error = 0.00005f * (max(norms.x, radius) + norms.y);
            for (uint t = 0; t < 2; ++t) {
                const uint i = row + LWIE_PAIR_ROWS*t;
                scores[i] = score[t];
                upper[i] = score[t] + xn[t] * (radius + error) + 0.002f;
            }
        }
    }
}

// The selected seed rows use the deployed two-row, two-column exact
// accumulator and the same SIMD reduction for each of the four results.
struct LwiePairSampleSeedRows {
    device const uchar *high;
    device const uchar *low;
    uint row0;
    uint row1;

    float load(uint v, uint b, uint chunk, thread uint2 &bits) const {
        const LwieSpecVocab weights{high,low,v == 0 ? row0 : row1,LWIE_PAIR_BLOCKS};
        return weights.load(0,b,chunk,bits);
    }
};

kernel void lwie_pair_sample_seeds(
    device const uchar *high [[buffer(0)]], device const uchar *low [[buffer(1)]],
    device const float *x [[buffer(2)]], device uchar *left [[buffer(3)]],
    device uchar *right [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint slot = group*4+sg;
    const uint a = ((device const uint *)(left+16))[slot];
    const uint b = ((device const uint *)(right+16))[slot];
    const LwiePairSampleSeedRows rows{high,low,min(a,LWIE_PAIR_ROWS-1),min(b,LWIE_PAIR_ROWS-1)};
    const auto accum = lwie_spec_core<2,2,0>(rows,x,LWIE_PAIR_PARAMS,lane);
    device float *scores[2] = {(device float *)(left+528),(device float *)(right+528)};
    const uint ids[2] = {a,b};
    // Retain both columns and the original row/column reduction shape.
    // The unused upper seed slots hold the cross scores.
    for (uint r = 0; r < 2; ++r) for (uint t = 0; t < 2; ++t) {
        const float score = simd_sum(accum.v[r][t]);
        if (lane == r*2+t) scores[r][slot+(t == r ? 0u : 64u)] = ids[r] < LWIE_PAIR_ROWS ? score : -INFINITY;
    }
}

kernel void lwie_pair_sample_cutoff(
    device uchar *left [[buffer(0)]], device uchar *right [[buffer(1)]],
    device const float2 *row_norm [[buffer(2)]], device const float *lengths [[buffer(3)]],
    device float *floor [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
#pragma METAL fp math_mode(safe)
    device uchar *area = group == 0 ? left : right;
    const device uint *ids = (device const uint *)(area+16);
    const device float *exact = (device const float *)(area+528);
    const float xn = lengths[group];
    const bool active = lane < 20;
    const uint id = active ? ids[lane] : LWIE_PAIR_ROWS;
    const float s = active ? exact[lane] : INFINITY;
    bool ok = lwie_pair_sample_finite(xn) && xn >= 0.0f;
    if (active) {
        ok &= id < LWIE_PAIR_ROWS && lwie_pair_sample_finite(s);
        for (uint j = 0; j < lane; ++j) ok &= id != ids[j];
    }
    float low = INFINITY;
    if (active && ok) {
        const float original = row_norm[id].y;
        // Allow independent FP32 arithmetic of the seed evaluator and
        // authoritative dense scorer, even though both use the same dot.
        const float slack = xn * (0.00005f*original) + 0.002f;
        low = nextafter(s-slack,-INFINITY);
        ok &= lwie_pair_sample_finite(low) && lwie_pair_sample_finite(original) && original >= 0.0f;
    }
    const bool all_ok = simd_all(ok);
    const float lower = simd_min(low);
    if (lane == 0) {
        const float selected = all_ok ? lower : -INFINITY;
        ((device LwiePairSampleTopHeader *)area)->cutoff = selected;
        floor[group] = selected;
    }
}

// A row pair uses the authoritative paired projection's template, input
// layout and store order. Skip only when both rows are strictly below
// both lane floors. Unknown bounds, invalid floors and ties do full work.
kernel void lwie_pair_sample_exact(
    device const uchar *high [[buffer(0)]], device const uchar *low [[buffer(1)]],
    device const float *x [[buffer(2)]], device const float *bounds [[buffer(3)]],
    device const float2 *cutoff [[buffer(4)]], device float *scores [[buffer(5)]],
    constant LwieSpecParams &p [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = (group * 4 + sg) * 2;
    const float2 floor = *cutoff;
    bool omit = lwie_pair_sample_finite(floor.x) && lwie_pair_sample_finite(floor.y);
    #pragma unroll
    for (uint r = 0; r < 2; ++r) {
        const float a = bounds[row + r], b = bounds[row + r + p.y_stride];
        omit &= lwie_pair_sample_finite(a) && lwie_pair_sample_finite(b)
            && a < floor.x && b < floor.y;
    }
    if (omit) {
        if (lane == 0) {
            scores[row] = scores[row + 1] = -INFINITY;
            scores[row + p.y_stride] = scores[row + p.y_stride + 1] = -INFINITY;
        }
        return;
    }
    const LwieSpecVocab weights{high, low, row, p.blocks};
    const auto both = lwie_spec_core<2, 2, 0>(weights, x, p, lane);
    lwie_spec_store<2, 2>(both, scores, p, row, lane);
}

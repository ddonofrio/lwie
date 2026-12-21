#include <metal_stdlib>
using namespace metal;

// Exact multi-position Q8_0 projections: Y = W·X for N positions in one read
// of W. Each column keeps the single-position kernels' arithmetic: one SIMD32
// per row, lane chunk (lane & 3) * 8, blocks strided by 8 per lane, an
// eight-value FMA chain from zero, fma(dot, scale, total), then simd_sum.
// A SIMD group owns V weight rows ("virtual rows": gate/up counts two per
// output row) so that every activation load serves all V of them.
// X holds N columns of `x_stride` floats; Y holds N columns of `y_stride`.
//
// H selects what waits in registers while the block's FMAs run; the
// arithmetic is the same in both modes:
//   0: the block's activations for all N positions; each row's weights in turn;
//   1: the V rows' weights as half (exact for -128..127); each position's
//      activations in turn.
// G splits the positions of a threadgroup: G SIMD groups share each row slot
// and take N positions each, so a weight read by one reaches the others from
// cache while each SIMD group keeps the registers of N positions only.
// LWIE_SPEC_PROBE_NO_X and LWIE_SPEC_PROBE_NO_W replace the activation or
// weight loads with register arithmetic. They exist only to measure what
// bounds the kernel; the engine never defines them.
struct LwieSpecParams { uint rows; uint blocks; uint x_stride; uint y_stride; };

inline float lwie_spec_dot8(float4 wa, float4 wb, float4 xa, float4 xb) {
    float d = fma(wa.x, xa.x, 0.0f);
    d = fma(wa.y, xa.y, d);
    d = fma(wa.z, xa.z, d);
    d = fma(wa.w, xa.w, d);
    d = fma(wb.x, xb.x, d);
    d = fma(wb.y, xb.y, d);
    d = fma(wb.z, xb.z, d);
    return fma(wb.w, xb.w, d);
}

// Q8_0 row blocks of 34 bytes, as GGUF stores them.
struct LwieSpecRowBlocks {
    device const uchar *w;
    uint first;
    uint blocks;
    float load(uint v, uint b, uint chunk, thread uint2 &bits) const {
        device const uchar *block = w + (ulong(first + v) * blocks + b) * 34;
        device const ushort *q = (device const ushort *)(block + 2 + chunk);
        bits = uint2(uint(q[0]) | (uint(q[1]) << 16), uint(q[2]) | (uint(q[3]) << 16));
        return float(as_type<half>(*(device const ushort *)block));
    }
};

// Signed-value plane then scale plane; `tiled` groups four rows per block.
struct LwieSpecPlanes {
    device const uchar *w;
    uint first;
    uint rows;
    uint blocks;
    bool tiled;
    float load(uint v, uint b, uint chunk, thread uint2 &bits) const {
        const uint row = first + v;
        const ulong index = tiled ? (ulong(row >> 2) * blocks + b) * 4 + (row & 3) : ulong(row) * blocks + b;
        bits = *(device const uint2 *)(w + index * 32 + chunk);
        return float(((device const half *)(w + ulong(rows) * blocks * 32))[index]);
    }
};

// split-ffn gate and up planes: virtual row 2r is gate row r, 2r + 1 up row r.
struct LwieSpecGateUp {
    LwieSpecPlanes gate;
    LwieSpecPlanes up;
    float load(uint v, uint b, uint chunk, thread uint2 &bits) const {
        return (v & 1) ? up.load(v >> 1, b, chunk, bits) : gate.load(v >> 1, b, chunk, bits);
    }
};

// vocab-prune planes: 18-byte high blocks (scale, high nibbles), 16-byte low.
struct LwieSpecVocab {
    device const uchar *high;
    device const uchar *low;
    uint first;
    uint blocks;
    float load(uint v, uint b, uint chunk, thread uint2 &bits) const {
        const ulong index = ulong(first + v) * blocks + b;
        device const uchar *h = high + index * 18;
        device const ushort *hv = (device const ushort *)(h + 2 + (chunk >> 1));
        const uint hi = uint(hv[0]) | (uint(hv[1]) << 16);
        const uint lo = *(device const uint *)(low + index * 16 + (chunk >> 1));
        const uchar4 even = as_type<uchar4>((((hi << 4) & 0xF0F0F0F0u) | (lo & 0x0F0F0F0Fu)) ^ 0x80808080u);
        const uchar4 odd = as_type<uchar4>(((hi & 0xF0F0F0F0u) | ((lo >> 4) & 0x0F0F0F0Fu)) ^ 0x80808080u);
        bits = uint2(as_type<uint>(uchar4(even.x, odd.x, even.y, odd.y)),
                     as_type<uint>(uchar4(even.z, odd.z, even.w, odd.w)));
        return float(as_type<half>(*(device const ushort *)h));
    }
};


template<uint V, uint N> struct LwieSpecSums { float v[V][N]; };

template<typename L>
inline float lwie_spec_weights(L layout, uint v, uint b, uint chunk, thread float4 &wa, thread float4 &wb) {
#ifdef LWIE_SPEC_PROBE_NO_W
    const uint2 bits = uint2(b * 0x01030507u + v, b * 0x0b0d1113u + chunk);
    const float s = 0.5f;
#else
    uint2 bits;
    const float s = layout.load(v, b, chunk, bits);
#endif
    wa = float4(as_type<char4>(bits.x));
    wb = float4(as_type<char4>(bits.y));
    return s;
}

inline void lwie_spec_x(device const float *x, constant LwieSpecParams &p, uint n, uint b, uint chunk,
    thread float4 &xa, thread float4 &xb) {
#ifdef LWIE_SPEC_PROBE_NO_X
    xa = float4(float(b + n), float(chunk), 0.25f, -1.5f);
    xb = xa * 0.75f;
#else
    device const float4 *xp = (device const float4 *)(x + ulong(n) * p.x_stride + b * 32 + chunk);
    xa = xp[0];
    xb = xp[1];
#endif
}

// Each lane's unreduced sums of V weight rows for N positions.
template<uint N, uint V, uint H, typename L>
inline LwieSpecSums<V, N> lwie_spec_core(L layout, device const float *x, constant LwieSpecParams &p, uint lane) {
    const uint chunk = (lane & 3) * 8;
    LwieSpecSums<V, N> acc;
    for (uint v = 0; v < V; ++v)
        for (uint n = 0; n < N; ++n) acc.v[v][n] = 0.0f;
    for (uint b = lane >> 2; b < p.blocks; b += 8) {
        if (H == 0) {
            float4 xa[N], xb[N];
            #pragma unroll
            for (uint n = 0; n < N; ++n) lwie_spec_x(x, p, n, b, chunk, xa[n], xb[n]);
            #pragma unroll
            for (uint v = 0; v < V; ++v) {
                float4 wa, wb;
                const float s = lwie_spec_weights(layout, v, b, chunk, wa, wb);
                #pragma unroll
                for (uint n = 0; n < N; ++n) acc.v[v][n] = fma(lwie_spec_dot8(wa, wb, xa[n], xb[n]), s, acc.v[v][n]);
            }
        } else {
            half4 ha[V], hb[V];
            float s[V];
            #pragma unroll
            for (uint v = 0; v < V; ++v) {
                float4 wa, wb;
                s[v] = lwie_spec_weights(layout, v, b, chunk, wa, wb);
                ha[v] = half4(wa);
                hb[v] = half4(wb);
            }
            #pragma unroll
            for (uint n = 0; n < N; ++n) {
                float4 xa, xb;
                lwie_spec_x(x, p, n, b, chunk, xa, xb);
                #pragma unroll
                for (uint v = 0; v < V; ++v)
                    acc.v[v][n] = fma(lwie_spec_dot8(float4(ha[v]), float4(hb[v]), xa, xb), s[v], acc.v[v][n]);
            }
        }
    }
    return acc;
}

template<uint N, uint R>
inline void lwie_spec_store(thread const LwieSpecSums<R, N> &sums, device float *y, constant LwieSpecParams &p,
    uint first, uint lane) {
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        #pragma unroll
        for (uint n = 0; n < N; ++n) {
            const float t = simd_sum(sums.v[r][n]);
            if (lane == ((r * N + n) & 31)) y[ulong(n) * p.y_stride + first + r] = t;
        }
    }
}

#define LWIE_SPEC_TAIL(B) constant LwieSpecParams &p [[buffer(B)]], uint tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]
#define LWIE_SPEC_ONE_ARGS device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], \
    device float *y [[buffer(2)]], LWIE_SPEC_TAIL(3)
#define LWIE_SPEC_TWO_ARGS device const uchar *a [[buffer(0)]], device const uchar *c [[buffer(1)]], \
    device const float *x [[buffer(2)]], device float *y [[buffer(3)]], LWIE_SPEC_TAIL(4)

// SIMD group sg owns R rows of row slot sg % (groups / G) and positions
// (sg / (groups / G)) * N to + N.
#define LWIE_SPEC_PROLOGUE \
    const uint row_simds = groups / G; \
    const uint first = (tg * row_simds + sg % row_simds) * R; \
    if (first >= p.rows) return; /* Never taken: the host covers the rows exactly. */ \
    const uint part = sg / row_simds; \
    x += ulong(part) * N * p.x_stride; \
    y += ulong(part) * N * p.y_stride;

template<uint N, uint R, uint H, uint G> kernel void lwie_spec_rows(LWIE_SPEC_ONE_ARGS) {
    LWIE_SPEC_PROLOGUE
    const auto sums = lwie_spec_core<N, R, H>(LwieSpecRowBlocks{w, first, p.blocks}, x, p, lane);
    lwie_spec_store<N, R>(sums, y, p, first, lane);
}

template<uint N, uint R, uint H, uint G> kernel void lwie_spec_down(LWIE_SPEC_ONE_ARGS) {
    LWIE_SPEC_PROLOGUE
    const auto sums = lwie_spec_core<N, R, H>(LwieSpecPlanes{w, first, p.rows, p.blocks, true}, x, p, lane);
    lwie_spec_store<N, R>(sums, y, p, first, lane);
}

template<uint N, uint R, uint H, uint G> kernel void lwie_spec_vocab(LWIE_SPEC_TWO_ARGS) {
    LWIE_SPEC_PROLOGUE
    const auto sums = lwie_spec_core<N, R, H>(LwieSpecVocab{a, c, first, p.blocks}, x, p, lane);
    lwie_spec_store<N, R>(sums, y, p, first, lane);
}

// Stores SiLU(gate) * up as lwie_ffn_gate_up does. Under fast-math the
// epilogue's bits depend on the code around it: keep the reduction and the
// epilogue in the same shape as lwie_ffn_gate_up's (two simd_sums, then the
// expressions on one lane). The real-weight test checks every column.
template<uint N, uint R, uint H, uint G> kernel void lwie_spec_gate_up(LWIE_SPEC_TWO_ARGS) {
    LWIE_SPEC_PROLOGUE
    const LwieSpecGateUp layout{LwieSpecPlanes{a, first, p.rows, p.blocks, false},
                                LwieSpecPlanes{c, first, p.rows, p.blocks, false}};
    const auto sums = lwie_spec_core<N, 2 * R, H>(layout, x, p, lane);
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        #pragma unroll
        for (uint n = 0; n < N; ++n) {
            const float g_dot = simd_sum(sums.v[2 * r][n]), u_dot = simd_sum(sums.v[2 * r + 1][n]);
            if (lane == ((r * N + n) & 31)) {
                const float t = exp(-abs(g_dot));
                const float silu = (g_dot >= 0.0f ? g_dot : g_dot * t) / (1.0f + t);
                y[ulong(n) * p.y_stride + first + r] = silu * u_dot;
            }
        }
    }
}

// Copy `count` 16-byte words: the speculative step's state snapshot, its
// archive of raw recurrent inputs, and their restore before a replay.
kernel void lwie_spec_copy(device const uint4 *src [[buffer(0)]], device uint4 *dst [[buffer(1)]],
    constant uint &count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < count) dst[i] = src[i];
}

// One SIMD32 owns one row of either rank-32 recurrent gate projection.
// A single grid gives both width-two projections 64 groups to schedule.
kernel void lwie_spec_rank_pair(device const uchar *alpha [[buffer(0)]], device const uchar *beta [[buffer(1)]],
    device const float *x [[buffer(2)]], device float *alpha_out [[buffer(3)]], device float *beta_out [[buffer(4)]],
    constant LwieSpecParams &p [[buffer(5)]], uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group >> 1;
    const bool is_beta = (group & 1) != 0;
    const LwieSpecRowBlocks weights { is_beta ? beta : alpha, row, p.blocks };
    const auto sums = lwie_spec_core<2, 1, 0>(weights, x, p, lane);
    lwie_spec_store<2, 1>(sums, is_beta ? beta_out : alpha_out, p, row, lane);
}

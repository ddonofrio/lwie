#include <metal_stdlib>
using namespace metal;

// The exact top candidates of one score vector, for the sampler. A top area
// holds, in bytes: the cutoff (float) and the count (atomic uint) at 0 and 4,
// the seed IDs at 16 (128 uints), their exact scores at 528 (128 floats) and
// the list of (ID, score bits) pairs at 1040 (LWIE_TOP_CAP entries). Every
// score at or above the cutoff is appended to the list; the count keeps
// growing past the cap, so the host sees an overflow.
constant uint LWIE_TOP_CAP = 1024;
constant uint LWIE_TOP_SEEDS = 972; // Four candidates for each of the 243 tiles of 1,024 rows.

struct LwieTopHeader { float cutoff; atomic_uint count; uint pad0; uint pad1; };

// Whether candidate (a, ia) goes before (b, ib): score descending, NaN
// last, ties and NaNs by ID ascending.
inline bool lwie_top_before(float a, uint ia, float b, uint ib) {
    const bool na = isnan(a), nb = isnan(b);
    if (na != nb) return nb;
    if (!na && a != b) return a > b;
    return ia < ib;
}

// One threadgroup of 1,024 threads. Sort the tile candidates (bitonic, in
// threadgroup memory), write the IDs of the first `k` to the seed IDs, the
// score of rank k - 1 to the cutoff, and clear the count.
kernel void lwie_top_rank(device const float *scores [[buffer(0)]], device const uint *ids [[buffer(1)]],
    device uchar *area [[buffer(2)]], constant uint &k [[buffer(3)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s[1024];
    threadgroup uint a[1024];
    s[tid] = tid < LWIE_TOP_SEEDS ? scores[tid] : -INFINITY;
    a[tid] = tid < LWIE_TOP_SEEDS ? ids[tid] : 0xffffffffu;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint size = 2; size <= 1024; size <<= 1) {
        for (uint stride = size >> 1; stride > 0; stride >>= 1) {
            const uint j = tid ^ stride;
            if (j > tid) {
                const bool forward = (tid & size) == 0;
                const bool swap = forward ? lwie_top_before(s[j], a[j], s[tid], a[tid])
                                          : lwie_top_before(s[tid], a[tid], s[j], a[j]);
                if (swap) {
                    const float t = s[tid]; s[tid] = s[j]; s[j] = t;
                    const uint u = a[tid]; a[tid] = a[j]; a[j] = u;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    device LwieTopHeader *header = (device LwieTopHeader *)area;
    device uint *seeds = (device uint *)(area + 16);
    if (tid == 0) atomic_store_explicit(&header->count, 0u, memory_order_relaxed);
    if (tid < k) seeds[tid] = a[tid];
    if (tid + 1 == k) header->cutoff = isnan(s[tid]) ? -INFINITY : s[tid];
}

// Exact scores of the seed IDs: four rows per threadgroup of 128 threads.
kernel void lwie_top_exact_seed(device const uchar *high [[buffer(0)]], device const uchar *low [[buffer(1)]],
    device const float *input [[buffer(2)]], device uchar *area [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    device const uint *seeds = (device const uint *)(area + 16);
    device float *exact = (device float *)(area + 528);
    const uint i = tg * 4 + sg;
    const uint row = seeds[i];
    const float score = row < LWIE_HEAD_ROWS ? lwie_vocab_dot(high, low, input, row, lane) : -INFINITY;
    if (lane == 0) exact[i] = score;
}

// The pruning cutoff: the smallest exact seed score, or -inf (prune nothing)
// when one is not finite. One threadgroup of 128 threads.
kernel void lwie_top_cutoff(device uchar *area [[buffer(0)]], constant uint &k [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    device const float *exact = (device const float *)(area + 528);
    float low = INFINITY;
    uint bad = 0;
    for (uint i = tid; i < k; i += 128) {
        const float v = exact[i];
        bad |= uint((as_type<uint>(v) & 0x7fffffffu) >= 0x7f800000u);
        low = min(low, v);
    }
    threadgroup float lows[4];
    threadgroup uint bads[4];
    const float l = simd_min(low);
    const uint b = simd_max(bad);
    if (lane == 0) { lows[sg] = l; bads[sg] = b; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        device LwieTopHeader *header = (device LwieTopHeader *)area;
        const bool finite = (bads[0] | bads[1] | bads[2] | bads[3]) == 0;
        header->cutoff = finite ? min(min(lows[0], lows[1]), min(lows[2], lows[3])) : -INFINITY;
    }
}

inline void lwie_top_append(device uchar *area, uint row, float score) {
    device LwieTopHeader *header = (device LwieTopHeader *)area;
    device uint2 *list = (device uint2 *)(area + 1040);
    const uint at = atomic_fetch_add_explicit(&header->count, 1u, memory_order_relaxed);
    if (at < LWIE_TOP_CAP) list[at] = uint2(row, as_type<uint>(score));
}

// lwie_vocab_exact_kept with the cutoff of the top area, appending every
// kept row whose exact score reaches the cutoff.
kernel void lwie_top_exact_kept(device const uchar *high [[buffer(0)]], device const uchar *low [[buffer(1)]],
    device const float *input [[buffer(2)]], device const float *bounds [[buffer(3)]],
    device uchar *area [[buffer(4)]], device float *logits [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tg * 4 + sg;
    const float cutoff = ((device const LwieTopHeader *)area)->cutoff;
    if (bounds[row] < cutoff) {
        if (lane == 0) logits[row] = -INFINITY;
        return;
    }
    const float score = lwie_vocab_dot(high, low, input, row, lane);
    if (lane == 0) {
        logits[row] = score;
        if (score >= cutoff) lwie_top_append(area, row, score);
    }
}

// Append every score of a full vector that reaches the cutoff; one row per thread.
kernel void lwie_top_compact(device const float *logits [[buffer(0)]], device uchar *area [[buffer(1)]],
    uint row [[thread_position_in_grid]]) {
    if (row >= LWIE_HEAD_ROWS) return;
    const float score = logits[row];
    if (score >= ((device const LwieTopHeader *)area)->cutoff) lwie_top_append(area, row, score);
}

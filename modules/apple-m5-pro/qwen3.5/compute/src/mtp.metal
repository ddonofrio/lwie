#include <metal_stdlib>
using namespace metal;

// MTP head helpers. The draft chain embeds tokens that exist only on the GPU
// (the trunk's selected token, the head's previous draft), so the row is
// chosen from a device buffer instead of a host-side binding offset. The
// arithmetic is that of lwie_embedding: 32 threadgroups of four SIMD32, one
// Q8_0 block per SIMD group. An ID outside the vocabulary (u32::MAX means no
// valid score) embeds row 0; the draft is only a proposal.
inline void embed_block(device const uchar *table, ulong row, device float *hidden,
                        uint block, uint lane) {
    const ulong offset = row * 4352ul + ulong(block) * 34ul;
    float scale = 0.0f;
    if (lane == 0) {
        const ushort raw = ushort(ushort(table[offset]) | (ushort(table[offset + 1]) << 8));
        scale = float(as_type<half>(raw));
    }
    scale = simd_broadcast(scale, 0);
    hidden[block * 32 + lane] = float(as_type<char>(table[offset + 2 + lane])) * scale;
}

kernel void lwie_mtp_embed(
    device const uchar *table [[buffer(0)]],
    device const uint *token [[buffer(1)]],
    device float *hidden [[buffer(2)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint id = token[0];
    const ulong row = id < 248320u ? ulong(id) : 0ul;
    embed_block(table, row, hidden, group * 4 + simd_group, lane);
}

// The same from the 32,768 resident rows: `slots` lists the row of each ID,
// u32::MAX for an ID without one, which embeds row 0.
kernel void lwie_mtp_embed_held(
    device const uchar *rows [[buffer(0)]],
    device const uint *token [[buffer(1)]],
    device float *hidden [[buffer(2)]],
    device const uint *slots [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint id = token[0];
    const uint slot = id < 248320u ? slots[id] : 0u;
    embed_block(rows, slot < 32768u ? ulong(slot) : 0ul, hidden, group * 4 + simd_group, lane);
}

// Copy one 4,096-float row: 32 threadgroups of 128 threads.
kernel void lwie_mtp_copy(
    device const float *source [[buffer(0)]],
    device float *destination [[buffer(1)]],
    uint index [[thread_position_in_grid]]
) {
    destination[index] = source[index];
}

// The head's input stage for a block of prompt positions, before eh_proj:
// row r of `concat` (stride `params.stride` floats) gets
// [RMSNorm(embedded[r])·enorm, RMSNorm(h)·hnorm], h being the trunk's final
// normalized hidden state of the position before: hidden[r - 1], or
// `pending` for r = 0. One threadgroup of 256 threads per row and half, with
// the arithmetic of lwie_prefill_rms.
struct LwieMtpInputParams { float epsilon; uint stride; };

kernel void lwie_mtp_prefill_input(
    device const float *embedded [[buffer(0)]],
    device const float *hidden [[buffer(1)]],
    device const float *pending [[buffer(2)]],
    device const float *enorm [[buffer(3)]],
    device const float *hnorm [[buffer(4)]],
    device float *concat [[buffer(5)]],
    constant LwieMtpInputParams &params [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = group / 2;
    const bool second = (group & 1u) != 0;
    device const float *x = second ? (row == 0 ? pending : hidden + (row - 1) * 4096) : embedded + row * 4096;
    device const float *weights = second ? hnorm : enorm;
    device float *out = concat + ulong(row) * params.stride + (second ? 4096 : 0);
    float local[16];
    float sum = 0.0f;
    for (uint part = 0; part < 16; ++part) {
        const float v = x[tid + part * 256];
        local[part] = v;
        sum = fma(v, v, sum);
    }
    threadgroup float partial[8];
    threadgroup float scale;
    const float subtotal = simd_sum(sum);
    if (lane == 0) partial[simd_group] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
        const float total = simd_sum(lane < 8 ? partial[lane] : 0.0f);
        if (lane == 0) scale = rsqrt(total * (1.0f / 4096.0f) + params.epsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint part = 0; part < 16; ++part) {
        const uint col = tid + part * 256;
        out[col] = (local[part] * scale) * weights[col];
    }
}

// A per-request draft vocabulary scores a gathered subset of the output
// rows; the arg-max is a row of the subset. Turn it into its token ID in
// place: `ids[row]`, or u32::MAX for no valid row. One thread.
kernel void lwie_mtp_map(
    device uint *token [[buffer(0)]],
    device const uint *ids [[buffer(1)]],
    constant uint &rows [[buffer(2)]],
    uint index [[thread_position_in_grid]]
) {
    if (index != 0) return;
    const uint row = token[0];
    token[0] = row < rows ? ids[row] : 0xffffffffu;
}

#include <metal_stdlib>
using namespace metal;

struct LwieWinner { float score; uint id; };

inline LwieWinner lwie_best(LwieWinner a, LwieWinner b) {
    return (b.score > a.score || (b.score == a.score && b.id < a.id)) ? b : a;
}

inline LwieWinner lwie_simd_winner(LwieWinner value) {
    const float score = simd_max(value.score);
    const uint id = simd_min(value.score == score ? value.id : 0xffffffffu);
    return {score, id};
}

kernel void lwie_argmax_tiles(
    device const float *logits [[buffer(0)]],
    device LwieWinner *tiles [[buffer(1)]],
    constant uint &length [[buffer(2)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    LwieWinner local = {-INFINITY, 0xffffffffu};
    for (uint part = 0; part < 4; ++part) {
        const uint id = group * 512 + part * 128 + tid;
        if (id < length) {
            const float score = logits[id];
            if ((as_type<uint>(score) & 0x7fffffffu) <= 0x7f800000u) local = lwie_best(local, {score, id});
        }
    }

    threadgroup LwieWinner partial[4];
    const LwieWinner best = lwie_simd_winner(local);
    if (lane == 0) partial[sg] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const LwieWinner tile = lwie_simd_winner(lane < 4 ? partial[lane] : LwieWinner{-INFINITY, 0xffffffffu});
        if (lane == 0) tiles[group] = tile;
    }
}

kernel void lwie_argmax_final(
    device const LwieWinner *tiles [[buffer(0)]],
    device uint *token [[buffer(1)]],
    constant uint &count [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    LwieWinner local = {-INFINITY, 0xffffffffu};
    for (uint index = tid; index < count; index += 128) {
        local = lwie_best(local, tiles[index]);
    }
    threadgroup LwieWinner partial[4];
    const LwieWinner best = lwie_simd_winner(local);
    if (lane == 0) partial[sg] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const LwieWinner chosen = lwie_simd_winner(lane < 4 ? partial[lane] : LwieWinner{-INFINITY, 0xffffffffu});
        if (lane == 0) *token = chosen.id;
    }
}

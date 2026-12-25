#include <metal_stdlib>
using namespace metal;

// Lets a dispatch start on what the one before it has finished, instead of
// waiting for all of it. The host puts this source before that of a kernel that
// takes part, and src/signals.rs keeps the counts.
//
// The kernels before add the columns that they finish to a count for every COUNTED
// of them. A later SIMD group polls the counts that it needs. No barrier stands
// between the two dispatches, so the rows between them are in coherent memory. If
// a count does not come in time, the group marks the pass as lost and goes on with
// wrong rows, and the host runs the pass again.
#define SIGNALS 1

constant constexpr uint COUNTED = 128;

struct Counts {
    atomic_uint lost;
    atomic_uint mixed[16];  // columns of the row that a mix leaves
};

// Counts `columns` finished columns. Every thread of a group calls this.
inline void finish(device atomic_uint &count, uint columns, uint thread_index) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (thread_index == 0) atomic_fetch_add_explicit(&count, columns, memory_order_relaxed);
}

// Waits until a SIMD group may read the columns that its lanes name. Every lane
// calls this. One look takes in all counts, one to a lane, so a group that starts
// late looks once.
inline void await(device Counts &counts, uint column, uint wanted, uint polls, uint lane) {
    const uint needed = simd_or(1u << (column / COUNTED));
    uint seen = 0;
    for (uint i = 0; i < polls && (seen & needed) != needed; ++i) {
        const bool reached = lane < 16 && atomic_load_explicit(&counts.mixed[min(lane, 15u)], memory_order_relaxed) >= wanted;
        const uint lost = lane == 0 ? atomic_load_explicit(&counts.lost, memory_order_relaxed) : 0u;
        seen = simd_or(reached ? 1u << lane : 0u);
        if (simd_or(lost) != 0) break;
    }
    if ((seen & needed) != needed && lane == 0) atomic_store_explicit(&counts.lost, 1u, memory_order_relaxed);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    simdgroup_barrier(mem_flags::mem_device);
}

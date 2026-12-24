#include <metal_stdlib>
using namespace metal;

// Lets a dispatch start on what the one before it has finished, instead of
// waiting for all of it. The host puts this source before that of a kernel that
// takes part, and src/signals.rs keeps the counts.
//
// The kernels before add the columns that they finish to a count for every
// COLUMNS of them. A later threadgroup polls the counts that it needs. No barrier
// stands between the two dispatches, so the rows between them are in coherent
// memory. If a count does not come in time, the threadgroup marks the pass as
// lost and goes on with wrong rows, and the host runs the pass again.
#define SIGNALS 1
#define COHERENT coherent(device)

constant constexpr uint COUNTED = 128;

struct Counts {
    atomic_uint lost;
    atomic_uint tiles;        // threadgroups of an early mix that ended
    atomic_uint gates;        // of the product of `ssm_beta_alpha`
    atomic_uint streams[16];  // columns added into the streams
    atomic_uint inputs[96];   // columns that the recurrent step reads
    atomic_uint mixed[16];    // columns of the row that a mix leaves
    atomic_uint gated[32];    // columns that the output product of a mixer reads
};

// Every thread of a group calls `finish` and `see`, outside any branch that some of
// them skip. Every lane of a SIMD group calls `await` in the same way.

// Counts `columns` finished columns.
inline void finish(device atomic_uint &count, uint columns, uint thread_index) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (thread_index == 0) atomic_fetch_add_explicit(&count, columns, memory_order_relaxed);
}

// Polls until the count has `wanted` columns. For one thread of a group.
inline void poll(device atomic_uint &count, uint wanted, uint polls, device Counts &counts) {
    for (uint i = 0; i < polls; ++i) {
        if (atomic_load_explicit(&count, memory_order_relaxed) >= wanted) return;
        if (atomic_load_explicit(&counts.lost, memory_order_relaxed)) return;
    }
    atomic_store_explicit(&counts.lost, 1u, memory_order_relaxed);
}

// After `poll`, lets the whole group read what the count stands for.
inline void see() {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
}

// Waits until a SIMD group may read the inputs from `column` on, up to the next
// multiple of COUNTED. `seen` has a bit for each count that has reached `wanted`. One
// look takes in all of them, a count to a lane, so a group that starts late looks
// once. `alike` tells that all lanes ask for the same column.
inline void await(thread uint &seen, uint column, bool alike, device atomic_uint *ready, uint inputs, uint wanted, uint polls,
                  device Counts &counts, uint lane) {
    const uint own = 1u << (column / COUNTED), needed = alike ? own : simd_or(own);
    if ((seen & needed) == needed) return;
    for (uint i = 0; i < polls && (seen & needed) != needed; ++i) {
        const bool reached = lane * COUNTED < inputs && atomic_load_explicit(ready + min(lane, (inputs - 1) / COUNTED), memory_order_relaxed) >= wanted;
        const uint lost = lane == 0 ? atomic_load_explicit(&counts.lost, memory_order_relaxed) : 0u;
        seen = simd_or(reached ? 1u << lane : 0u);
        if (simd_or(lost) != 0) break;
    }
    if ((seen & needed) != needed) {
        if (lane == 0) atomic_store_explicit(&counts.lost, 1u, memory_order_relaxed);
        seen = ~0u;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    simdgroup_barrier(mem_flags::mem_device);
}
